"""Compare a frozen alternative epithelium model on the exact accepted spots."""

import argparse
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from scripts.ml import audit_e348_lyon_m2_spot_scores as beetle
from scripts.ml import run_breast_epithelium_field_pilot as hoibo


LOCK_SHA = "642314f52e34e03a582cbd87e157834c628338d5dffffda89d97829bfc8f8433"
REPORT = Path("outputs/mask-error-driven-loop-20261205")
SIZE = 1024
CORE_START = 384


def load_capture(args, name, pins):
    scope = pins["captures"][name]
    prefix = name.lower()
    paths = {
        k: getattr(args, f"{prefix}_{k}")
        for k in ("quality_seal", "geometry", "manifest")
    }
    lineage = {
        "geometry_sha256": scope["geometry"],
        "crop_manifest_sha256": scope["crop_manifest"],
    }
    seal = beetle.private_read(paths["quality_seal"], scope["original_quality_seal"])
    beetle.check(
        not any(
            beetle.quality_gate(
                seal, lineage, experiment=scope["reference_experiment"]
            ).values()
        ),
        "Original blinded H&E release must accept every context",
    )
    geometry = beetle.private_read(paths["geometry"], scope["geometry"])
    manifest = beetle.private_read(paths["manifest"], scope["crop_manifest"])
    protocol = beetle.read(
        REPORT / scope["reference_lock"], scope["reference_lock_sha256"]
    )
    reference = beetle.read(REPORT / scope["reference_file"], scope["reference"])
    geometry_lock = protocol["pins"][
        beetle.E347_LOCK if name == "M2" else "e372_protocol"
    ]
    centers, spots, hypotheses, qualified = beetle.validate_geometry(
        geometry,
        protocol,
        experiment=scope["geometry_experiment"],
        geometry_lock_sha256=geometry_lock,
    )
    beetle.check(
        qualified
        and manifest["geometry_sha256"] == scope["geometry"]
        and manifest["experiment"] == scope["geometry_experiment"]
        and set(manifest["contexts"]) == set(beetle.CONTEXT_IDS)
        and reference["experiment"] == scope["reference_experiment"]
        and reference["status"] == "scored_fixed_nominal_spots"
        and reference["geometry_sha256"] == scope["geometry"]
        and reference["crop_manifest_sha256"] == scope["crop_manifest"],
        "Original spot, registered crop or reference scope changed",
    )
    return (
        geometry,
        paths["manifest"],
        manifest,
        centers,
        spots,
        hypotheses,
        protocol,
        reference,
    )


def area_image(rgb, maximum, center, mpp):
    center_um = center * mpp
    lo, hi = (center_um - SIZE / 2) / mpp, (center_um + SIZE / 2) / mpp
    bounds = beetle.outward(lo, hi)
    x0, y0, x1, y1 = bounds - np.tile(maximum[:2], 2)
    beetle.check(
        0 <= x0 < x1 <= rgb.shape[1] and 0 <= y0 < y1 <= rgb.shape[0],
        "No padding allowed",
    )
    ex, ey = np.linspace(lo - bounds[:2], hi - bounds[:2], SIZE + 1).T
    grid = beetle.resize_area_axis(
        beetle.resize_area_axis(rgb[y0:y1, x0:x1], ex, axis=1), ey, axis=0
    )
    return np.clip(np.floor(grid + 0.5), 0, 255).astype(np.uint8)


def spot_means(posterior, center, radius):
    region, weights = beetle.disk_weights(center, radius)
    ys, xs = (CORE_START + np.arange(s.start, s.stop) // 2 for s in region)
    scope = posterior[ys[:, None], xs[None, :]].astype(float)
    means = (scope * weights[..., None]).sum(axis=(0, 1)) / weights.sum()
    # Collapse the half-micron area accounting onto the original 1 µm model cells.
    source_cells = ys[:, None] * SIZE + xs[None, :]
    cells, repeated = np.unique(source_cells, return_inverse=True)
    original_cell_weights = np.bincount(repeated.ravel(), weights=weights.ravel())
    independent = (
        posterior.reshape(-1, 4)[cells] * original_cell_weights[:, None]
    ).sum(axis=0) / weights.sum()
    beetle.check(
        np.max(np.abs(means - independent)) <= beetle.TOL,
        "Native model-cell area aggregation parity failed",
    )
    result = dict(zip(hoibo.CLASSES, means.tolist(), strict=True))
    result["total_epithelium"] = (
        result["invasive"] + result["benign"] + result["in_situ"]
    )
    return result


def evaluate(capture_data, model):
    (
        geometry,
        manifest_path,
        manifest,
        centers,
        spots,
        hypotheses,
        protocol,
        reference,
    ) = capture_data
    mpp = next(x["mpp_nominal"] for x in hypotheses if x["id"] == "base")
    rules = {
        "nominal_55um": protocol["primary_diameter_um"] / 2,
        "author_native_px_disk": mpp * protocol["secondary_diameter_native_px"] / 2,
    }
    observed = {rule: {} for rule in rules}
    session, input_name, output_name = model
    for role, center in centers.items():
        maximum = np.asarray(geometry["contexts"][role]["maximum_bounds_xyxy"])
        rgb = beetle.local_rgb(
            manifest_path.parent, manifest["contexts"][role], maximum
        )
        image = area_image(rgb, maximum, center, mpp)
        (raw,) = session.run(
            [output_name],
            {input_name: image[np.newaxis].astype(np.float32) * np.float32(1 / 255.0)},
        )
        posterior = raw[0]
        beetle.check(
            posterior.shape == (SIZE, SIZE, len(hoibo.CLASSES))
            and np.isfinite(posterior).all()
            and posterior.min() >= 0
            and posterior.max() <= 1
            and np.allclose(posterior.sum(axis=-1), 1, atol=1e-5, rtol=0),
            "Invalid exact institutional probabilities",
        )
        for spot, name in beetle.SPOT_CONTEXT.items():
            if name == role:
                # Scoring support stays in the centered 256 µm subregion used for BEETLE.
                location = beetle.GRID_HALF_UM + spots[spot] * mpp
                for rule, radius in rules.items():
                    observed[rule][spot] = spot_means(posterior, location, radius)
    return {
        "nominal_mpp": mpp,
        "hoibo_forwards": len(centers),
        "disk_rules": {
            rule: {
                "hoibo_spot_means": values,
                "hoibo_tumor_minus_fibrous": {
                    pair: {
                        channel: values[t][channel] - values[f][channel]
                        for channel in values[t]
                    }
                    for pair, (t, f) in beetle.PAIRS.items()
                },
                "beetle_pinned_base_total": reference["per_scale"]["base"][rule],
            }
            for rule, values in observed.items()
        },
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "model",
        "output",
        *(
            f"{case}-{piece}"
            for case in ("m2", "p13")
            for piece in ("quality-seal", "geometry", "manifest")
        ),
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    lock = beetle.read(args.lock, LOCK_SHA)
    for key, worker in (
        ("coordinate_and_disk_worker", beetle),
        ("hoibo_session_worker", hoibo),
    ):
        beetle.check(
            beetle.file_digest(Path(worker.__file__)) == lock["pins"][key],
            "Pinned workers changed",
        )
    captures = {name: load_capture(args, name, lock) for name in ("M2", "P13")}
    beetle.check(
        ort.__version__ == "1.23.2"
        and lock["pins"]["hoibo_model"] == hoibo.MODEL_SHA256,
        "Model contract changed",
    )
    model = hoibo._session(ort, args.model, 4)
    beetle.write(
        args.output,
        {
            "experiment": "E380",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": beetle.file_digest(Path(__file__)),
            "provider": "CPUExecutionProvider",
            "threads": 4,
            "onnx_runtime": ort.__version__,
            "hoibo_model_sha256": hoibo.MODEL_SHA256,
            "captures": {
                name: evaluate(data, model) for name, data in captures.items()
            },
        },
    )


if __name__ == "__main__":
    main()
