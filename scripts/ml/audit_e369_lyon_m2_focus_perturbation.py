"""Measure digital Gaussian sensitivity on the original gate-qualified M2 spots."""

import argparse
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

from scripts.ml import audit_e348_lyon_m2_spot_scores as prior


LOCK = prior.REPORT / "e369-lyon-m2-focus-perturbation-lock.json"
LOCK_SHA = "44aae4e2e92e80df10ea1c9f6434f45bce54fce2a83ec0dcad286b5721e62495"
RULES = ("nominal_55um", "author_native_px_disk")
DOSES = (("unperturbed", 0.0), ("sigma_0_5_um", 0.5), ("sigma_1_0_um", 1.0))


def spatial_gaussian(rgb, dose):
    if dose == 0:
        return rgb
    result = np.empty_like(rgb)
    for channel in range(3):
        blurred = ndimage.gaussian_filter(
            rgb[:, :, channel],
            sigma=dose / prior.GRID_PITCH,
            output=np.float64,
            mode="reflect",
            truncate=4.0,
        )
        np.rint(blurred, out=blurred)
        np.clip(blurred, 0, 255, out=blurred)
        result[:, :, channel] = blurred
    return result


def sobel_energy(rgb):
    first = (rgb.shape[0] - prior.GRID_SIDE) // 2
    last = first + prior.GRID_SIDE
    core = rgb[first:last, first:last]
    luma = np.einsum("...i,i->...", core, [0.299, 0.587, 0.114], dtype=np.float64) / 255
    gradients = [
        ndimage.sobel(luma, axis=axis)[1:-1, 1:-1] / (8 * prior.GRID_PITCH)
        for axis in (0, 1)
    ]
    return float(np.mean(gradients[0] ** 2 + gradients[1] ** 2))


def check_gaussian():
    rng = np.random.default_rng(36920261206)
    rgb = rng.integers(0, 256, size=(9, 11, 3), dtype=np.uint8)
    rgb[:, :, 2] = 87
    prior.check(
        spatial_gaussian(rgb, 0) is rgb, "Dose zero must preserve the identical array"
    )
    for _, dose in DOSES[1:]:
        sigma = dose / prior.GRID_PITCH
        radius = int(4 * sigma)
        weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
        weights /= math.fsum(weights)
        kernel = np.outer(weights, weights)
        padded = np.pad(
            rgb, ((radius, radius), (radius, radius), (0, 0)), mode="symmetric"
        )
        spans = np.lib.stride_tricks.sliding_window_view(
            padded, kernel.shape, axis=(0, 1)
        )
        explicit = np.rint(np.einsum("ijcab,ab->ijc", spans, kernel)).astype(np.uint8)
        actual = spatial_gaussian(rgb, dose)
        prior.check(
            np.array_equal(explicit, actual) and np.all(actual[:, :, 2] == 87),
            "Independent Gaussian kernel or channel isolation check failed",
        )


def exact_inputs(args, lock, e348, receipt):
    geometry_pin = e348["e347_exact_geometry_sha256"]
    crops_pin = e348["e347_exact_crop_manifest_sha256"]
    quality_pin = lock["pins"]["e348_quality_seal"]
    lineage = {"geometry_sha256": geometry_pin, "crop_manifest_sha256": crops_pin}
    prior.check(
        receipt["experiment"] == "E348"
        and receipt["status"] == "scored_fixed_nominal_spots"
        and all(receipt[key] == value for key, value in lineage.items())
        and receipt["independent_blinded_gate_sha256"] == quality_pin
        and receipt["model_pin"] == e348["model"],
        "Original E348 scoring record does not bind this geometry, gate and model",
    )
    seal = prior.private_read(args.quality_seal, quality_pin)
    failures = prior.quality_gate(seal, lineage)
    prior.check(
        not any(failures.values()), "M2 original blinded quality decisions failed"
    )
    geometry = prior.private_read(args.geometry, geometry_pin)
    centers, spots, hypotheses, author_qualified = prior.validate_geometry(
        geometry, e348
    )
    baseline = receipt["per_scale"]["base"]
    mpp = hypotheses[1]["mpp_nominal"]
    prior.check(
        hypotheses[1]["id"] == "base"
        and author_qualified
        and mpp == baseline["mpp_nominal"],
        "Nominal base or original disk eligibility changed",
    )
    crops = prior.private_read(args.crop_manifest, crops_pin)
    prior.check(
        crops["experiment"] == "E347"
        and crops["geometry_sha256"] == geometry_pin
        and prior.HEX64.fullmatch(crops["transport_receipt_sha256"])
        and set(crops["contexts"]) == set(prior.CONTEXT_IDS)
        and len({row["native_context_png"] for row in crops["contexts"].values()}) == 3,
        "Expected exactly the three frozen M2 native contexts",
    )
    grid = {}
    for name in prior.CONTEXT_IDS:
        maximum = np.asarray(
            geometry["contexts"][name]["maximum_bounds_xyxy"], dtype=int
        )
        native = prior.local_rgb(
            args.crop_manifest.parent, crops["contexts"][name], maximum
        )
        grid[name] = prior.resampled_context(native, maximum, centers[name], mpp)
    return grid, spots, mpp, lineage


def score_dose(model, grids, spots, mpp, radii, dose):
    by_rule = {rule: {} for rule in RULES}
    energy = {}
    for name in prior.CONTEXT_IDS:
        grid = spatial_gaussian(grids[name], dose)
        if dose:
            prior.check(
                not np.array_equal(grid, grids[name]),
                "Blur failed to perturb original model input",
            )
        energy[name] = sobel_energy(grid)
        posterior = model(grid)[prior.CHANNEL]
        prior.check(
            posterior.shape == (prior.GRID_SIDE, prior.GRID_SIDE)
            and posterior.dtype == np.float32
            and np.all(np.isfinite(posterior) & (posterior >= 0) & (posterior <= 1)),
            "Frozen BEETLE posterior geometry or numeric values changed",
        )
        for spot, origin in prior.SPOT_CONTEXT.items():
            if origin == name:
                center = prior.GRID_HALF_UM + mpp * spots[spot]
                for rule, radius in radii.items():
                    by_rule[rule][spot] = prior.disk_mean(posterior, center, radius)
    return {rule: prior.compared(means) for rule, means in by_rule.items()}, energy


def direction(value):
    return "positive" if value > 0 else "negative" if value < 0 else "tie"


def paired_results(dose, entry, base):
    return {
        "sigma_nominal_um": dose,
        "disk_rules": {
            rule: {
                **row,
                "spot_mean_change_from_exact_base": {
                    key: value - base[rule]["spot_means"][key]
                    for key, value in row["spot_means"].items()
                },
                "contrasts": {
                    key: {
                        "change_from_exact_base": value
                        - base[rule]["tumor_minus_fibrous"][key],
                        "direction": direction(value),
                        "strict_rank_flip_from_base": value
                        * base[rule]["tumor_minus_fibrous"][key]
                        < 0,
                    }
                    for key, value in row["tumor_minus_fibrous"].items()
                },
            }
            for rule, row in entry.items()
        },
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "crop-manifest", "quality-seal", "assets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    lock = prior.read(LOCK, LOCK_SHA)
    pins = lock["pins"]
    prior.check(
        prior.file_digest(Path(prior.__file__)) == pins["e348_worker"]
        and pins["e348_protocol"] == prior.LOCK_SHA
        and prior.file_digest(prior.ROOT / "scripts/ml/run_e115_public_focus_stress.py")
        == pins["e115_worker"]
        and [dose for _, dose in DOSES] == lock["blur"]["sigma_nominal_um"],
        "Scoring, blur and dose protocol changed",
    )
    e348 = prior.load_lock()
    receipt = prior.read(
        prior.REPORT / "e348-lyon-m2-spot-scorer-results.json", pins["e348_result"]
    )
    check_gaussian()
    grids, spots, mpp, lineage = exact_inputs(args, lock, e348, receipt)
    radii = dict(
        zip(
            RULES,
            (
                e348["primary_diameter_um"] / 2,
                mpp * e348["secondary_diameter_native_px"] / 2,
            ),
            strict=True,
        )
    )
    model_pin = prior.loaded_model_pin("beetle")
    prior.check(model_pin == e348["model"], "Fixed model pin changed")
    model = prior.predictor(
        SimpleNamespace(arm="beetle", assets=args.assets, threads=4)
    )
    base, energy = score_dose(model, grids, spots, mpp, radii, 0.0)
    prior.check(
        base == {rule: receipt["per_scale"]["base"][rule] for rule in RULES},
        "Exact original E348 baseline did not reproduce; stopping before blur scoring",
    )
    results = {
        DOSES[0][0]: paired_results(0.0, base, base)
        | {"central_sobel_energy_inverse_nominal_um2": energy}
    }
    for name, dose in DOSES[1:]:
        perturbed, current = score_dose(model, grids, spots, mpp, radii, dose)
        prior.check(
            all(0 <= current[key] < energy[key] for key in current),
            "Expected lower paired digital bandwidth at increased dose",
        )
        results[name] = paired_results(dose, perturbed, base) | {
            "central_sobel_energy_inverse_nominal_um2": current
        }
        energy = current
    prior.write(
        args.output,
        {
            "experiment": "E369",
            "protocol_sha256": LOCK_SHA,
            "worker_sha256": prior.file_digest(Path(__file__)),
            **lineage,
            "original_E348_baseline_receipt_sha256": pins["e348_result"],
            "original_E348_blinded_quality_seal_sha256": pins["e348_quality_seal"],
            "exact_original_baseline_means_and_contrasts_reproduced": True,
            "physical_scanner_calibration_verified": False,
            "mpp_nominal": mpp,
            "analysis_grid_nominal_um": prior.GRID_PITCH,
            "contexts": len(prior.CONTEXT_IDS),
            "spots": len(prior.SPOT_CONTEXT),
            "posterior_context_dose_calls": len(prior.CONTEXT_IDS) * len(DOSES),
            "threads": 4,
            "model_pin": model_pin,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
