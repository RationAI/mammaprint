"""Verify the frozen P22 numerical scope using geometry and generated arrays."""

import argparse
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.ml import audit_e348_lyon_m2_spot_scores as beetle
from scripts.ml.audit_e341_lyon_m2_native_structure import hash_file, read, write


LOCK_NAME = "e393-p22-scorer-preflight-lock.json"
LOCK_SHA = "1653426ee8a883ca8be9b9dda2175f94488132189879f4cc42c34f4fab0b3de0"
FILES = {
    "e388_plan": beetle.REPORT / "e388-p22-full-context-plan.json",
    "e388_lock": beetle.REPORT / "e388-p22-full-context-plan-lock.json",
    "e348_worker": Path(beetle.__file__),
    "e375_channels_worker": beetle.ROOT
    / "scripts/ml/audit_e375_p13_focus_and_epithelial_channels.py",
    "e380_worker": beetle.ROOT / "scripts/ml/audit_e380_hoibo_m2_p13_spot_comparison.py",
    "e380_reference": beetle.REPORT / "e380-hoibo-m2-p13-spot-comparison.json",
}


def independent_weights(center, radius, pitch, region):
    """Integrate clipped vertical chords with x = radius * sin(theta)."""
    row, col = region
    y = np.arange(row.start, row.stop + 1) * pitch - center[1]
    x = np.arange(col.start, col.stop + 1) * pitch - center[0]
    shape = (len(y) - 1, len(x) - 1)
    left = np.broadcast_to(np.arcsin(np.clip(x[:-1] / radius, -1, 1)), shape)
    right = np.broadcast_to(np.arcsin(np.clip(x[1:] / radius, -1, 1)), shape)
    levels = (y[:-1, None], y[1:, None])
    crossings = [
        sign * np.arccos(np.clip(np.abs(level) / radius, 0, 1))
        for level in levels
        for sign in (-1, 1)
    ]
    cuts = np.sort(
        np.stack([left, right, *(np.clip(v, left, right) for v in crossings)]),
        axis=0,
    )
    mids = (cuts[1:] + cuts[:-1]) / 2
    widths = (cuts[1:] - cuts[:-1]) / 2
    nodes, weights = np.polynomial.legendre.leggauss(12)
    height = radius * np.cos(mids[..., None] + widths[..., None] * nodes)
    chord = np.maximum(
        0,
        np.minimum(height, levels[1][..., None])
        - np.maximum(-height, levels[0][..., None]),
    )
    return (widths * ((chord * height) @ weights)).sum(axis=0)


def error_summary(reference, independent, radius):
    expected_area = math.pi * radius**2
    max_error = float(np.max(np.abs(reference - independent)))
    area_error = float(abs(independent.sum() - expected_area))
    mean_bound = float(
        0.5
        * np.abs(reference / reference.sum() - independent / independent.sum()).sum()
    )
    beetle.check(
        mean_bound < 1e-10 and area_error < 1e-8,
        "Independent quadrature disagrees with the frozen cell areas",
    )
    return max_error, area_error, mean_bound


def check_disks(lock, geometry):
    _, offsets, hypotheses, display = beetle.validate_geometry(
        geometry,
        lock,
        experiment="E388",
        geometry_lock_sha256=lock["pins"]["e388_lock"],
    )
    beetle.check(display, "The original P22 display disk failed its support check")
    outputs = {"beetle": [], "hoibo": []}
    for scale in hypotheses:
        mpp = scale["mpp_nominal"]
        for offset in offsets.values():
            center = beetle.GRID_HALF_UM + mpp * offset
            for radius in (
                lock["primary_diameter_um"] / 2,
                lock["secondary_diameter_native_px"] * mpp / 2,
            ):
                region, weights = beetle.disk_weights(center, radius)
                independent = independent_weights(
                    center, radius, beetle.GRID_PITCH, region
                )
                outputs["beetle"].append(error_summary(weights, independent, radius))
                if scale["id"] != "base":
                    continue
                y, x = [np.arange(s.start, s.stop) // 2 for s in region]
                one_um = (slice(y[0], y[-1] + 1), slice(x[0], x[-1] + 1))
                combined = np.zeros((y[-1] - y[0] + 1, x[-1] - x[0] + 1))
                np.add.at(combined, (y[:, None] - y[0], x[None, :] - x[0]), weights)
                independent_hoibo = independent_weights(center, radius, 1, one_um)
                outputs["hoibo"].append(
                    error_summary(combined, independent_hoibo, radius)
                )
    return {
        model: {
            "disks_checked": len(errors),
            "maximum_per_cell_difference_nominal_um2": max(row[0] for row in errors),
            "maximum_disk_area_error_nominal_um2": max(row[1] for row in errors),
            "maximum_posterior_mean_difference_bound": max(row[2] for row in errors),
        }
        for model, errors in outputs.items()
    }


def verify_decline(directory, lock):
    """Exercise the real scorer gate with intentionally missing RGB and model paths."""
    lineage = {
        "geometry_sha256": lock["pins"]["e388_plan"],
        "crop_manifest_sha256": "c" * 64,
    }
    absent = directory / "unused-input"
    beetle.check(not absent.exists(), "Use a fresh private preflight directory")
    seal = directory / "synthetic-quality-seal.json"
    write(
        seal,
        {
            **lineage,
            "schema_version": 1,
            "experiment": "E393",
            "independent_he_review_sha256": "a" * 64,
            "independent_review_closed": True,
            "masked_roles": True,
            "masked_model_scores": True,
            "operator_release": True,
            "contexts": {
                name: {"he_quality_pass": idx != 0, "native_registration_pass": True}
                for idx, name in enumerate(beetle.CONTEXT_IDS)
            },
        },
    )
    args = SimpleNamespace(
        **lineage,
        quality_seal=seal,
        quality_seal_sha256=hash_file(seal),
        geometry=absent,
        crop_manifest=absent,
        assets=absent,
    )
    result = beetle.score_frozen(
        args,
        lock,
        experiment="E393",
        geometry_experiment="E388",
        protocol_sha256=LOCK_SHA,
        geometry_lock_sha256=lock["pins"]["e388_lock"],
        exact_geometry_sha256=lineage["geometry_sha256"],
        exact_crop_manifest_sha256=lineage["crop_manifest_sha256"],
    )
    beetle.check(
        result["status"] == "abstained_before_rgb_or_model_access"
        and result["failed_gate_counts"]
        == {"he_quality_pass": 1, "native_registration_pass": 0},
        "The original whole-capture abstention did not fire",
    )
    return True


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock = read(beetle.REPORT / LOCK_NAME, LOCK_SHA)
    for name, path in FILES.items():
        beetle.check(
            hash_file(path) == lock["pins"][name], f"Pinned source drift: {name}"
        )
    geometry = read(FILES["e388_plan"], lock["pins"]["e388_plan"])
    args.private_scratch.mkdir(mode=0o700, exist_ok=False)
    write(
        args.output,
        {
            "experiment": "E393",
            "stage": "metadata_and_synthetic_preflight",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": hash_file(Path(__file__)),
            "e388_geometry_sha256": lock["pins"]["e388_plan"],
            "disk_checks": check_disks(lock, geometry),
            "single_decline_abstains_before_inputs": verify_decline(
                args.private_scratch, lock
            ),
            "real_contexts_opened": 0,
            "model_forwards": 0,
        },
    )


if __name__ == "__main__":
    main()
