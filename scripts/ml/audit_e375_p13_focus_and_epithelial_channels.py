"""Replay the exact P13 spot scope across fixed digital blur doses and classes."""

import argparse
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.ml import audit_e348_lyon_m2_spot_scores as scoring
from scripts.ml import audit_e369_lyon_m2_focus_perturbation as blur
from scripts.ml import audit_e374_p13_spot_scores as p13


LOCK = scoring.REPORT / "e375-p13-focus-and-epithelial-channels-lock.json"
LOCK_SHA = "dcd26a0c5b349682a027a3644bcf36ba5d8cd0569c79edb5d08fbc41792f61cd"
CHANNELS = ("total_epithelium", "invasive_epithelium", "non_invasive_epithelium")
THREADS = 4


class RecordedBackend:
    """Keep the original E94 adapter while recording the one authentic forward."""

    def __init__(self, backend):
        self.backend = backend
        self.probabilities = None

    def predict_center(self, rgb, center_pixels):
        prediction = self.backend.predict_center(rgb, center_pixels=center_pixels)
        self.probabilities = prediction.probabilities
        return prediction


def authentic_predictor(assets):
    from scripts.ml import beetle_roi_inference as backend

    runtime = backend.RUNTIME_LABELS
    invasive_idx = runtime["invasive epithelium"]
    non_invasive_idx = runtime["non-invasive epithelium"]
    scoring.check(
        (invasive_idx, non_invasive_idx) == (3, 2),
        "Original frozen BEETLE channels changed",
    )
    backend_capture = RecordedBackend(backend.BeetleROI(assets, THREADS))
    with patch.object(backend, "BeetleROI", return_value=backend_capture):
        original = scoring.predictor(
            SimpleNamespace(arm="beetle", assets=assets, threads=THREADS)
        )

    def predict(rgb):
        backend_capture.probabilities = None
        old = original(rgb)
        probabilities = backend_capture.probabilities
        scoring.check(
            probabilities is not None
            and probabilities.shape
            == (len(runtime), scoring.GRID_SIDE, scoring.GRID_SIDE)
            and probabilities.dtype == np.float32
            and np.all(
                np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)
            ),
            "Frozen classes have changed shape, precision or range",
        )
        total, invasive, non_invasive = (
            old[scoring.CHANNEL],
            probabilities[invasive_idx],
            probabilities[non_invasive_idx],
        )
        scoring.check(
            np.array_equal(old["beetle_invasive"], invasive)
            and np.array_equal(total, invasive + non_invasive),
            "Original exact pixel total or invasive map differs from authentic output",
        )
        return dict(zip(CHANNELS, (total, invasive, non_invasive), strict=True))

    return predict


def exact_inputs(args, lock, reference):
    pins = lock["pins"]
    old_pins = reference["pins"]
    assembly = scoring.private_read(args.assembly, pins["e374_assembly"])
    release = scoring.private_read(args.quality_seal, pins["e374_gate"])
    crops_pin = assembly["crop_manifest_sha256"]
    lineage = {
        "geometry_sha256": old_pins["e372_exact_geometry"],
        "crop_manifest_sha256": crops_pin,
    }
    scoring.check(
        assembly["experiment"] == "E374"
        and assembly["stage"] == p13.ASSEMBLY_STAGE
        and assembly["worker_sha256"] == pins["e374_worker"]
        and assembly["protocol_sha256"] == pins["e374_protocol"]
        and release["e374_assembly_scope_sha256"] == pins["e374_assembly"]
        and release["e373_blind_review_manifest_sha256"]
        == assembly["blind_view_manifest_sha256"]
        and all(assembly[key] == value for key, value in lineage.items()),
        "Original P13 assembly or the independently closed release differs",
    )
    failures = scoring.quality_gate(release, lineage, experiment="E374")
    scoring.check(not any(failures.values()), "Original P13 blinded release declined")
    original = scoring.read(
        scoring.REPORT / "e374-p13-spot-scoring.json", pins["e374_result"]
    )
    scoring.check(
        original["experiment"] == "E374"
        and original["status"] == "scored_fixed_nominal_spots"
        and original["model_pin"] == reference["model"]
        and original["independent_blinded_gate_sha256"] == pins["e374_gate"]
        and original["e374_assembly_scope_sha256"] == pins["e374_assembly"]
        and all(original[key] == value for key, value in lineage.items()),
        "The original P13 result is outside this exact release",
    )
    geometry = p13.exact_plan(args.geometry, reference)
    centers, spots, hypotheses, display = scoring.validate_geometry(
        geometry,
        reference,
        experiment="E372",
        geometry_lock_sha256=old_pins["e372_protocol"],
    )
    mpp = hypotheses[1]["mpp_nominal"]
    scoring.check(
        hypotheses[1]["id"] == "base"
        and display
        and mpp == original["per_scale"]["base"]["mpp_nominal"]
        and mpp == reference["nominal_mpp"][1],
        "Original P13 nominal base geometry differs",
    )
    crops = scoring.private_read(args.crop_manifest, crops_pin)
    scoring.check(
        crops["experiment"] == "E372"
        and crops["assembly_experiment"] == "E373"
        and crops["independent_stitch_matches_every_context_pixel"] is True
        and crops["transport_receipt_sha256"] == assembly["transport_receipt_sha256"]
        and crops["geometry_sha256"] == lineage["geometry_sha256"]
        and set(crops["contexts"]) == set(scoring.CONTEXT_IDS),
        "Original admitted RGB assembly differs",
    )
    grids = {}
    for role in scoring.CONTEXT_IDS:
        maximum = np.asarray(geometry["contexts"][role]["maximum_bounds_xyxy"])
        native = scoring.local_rgb(
            args.crop_manifest.parent, crops["contexts"][role], maximum
        )
        grids[role] = scoring.resampled_context(native, maximum, centers[role], mpp)
    return lineage, grids, spots, mpp, original["per_scale"]["base"]


def score_dose(model, grids, spots, mpp, radii, dose):
    means = {channel: {rule: {} for rule in blur.RULES} for channel in CHANNELS}
    energy = {}
    checksum = hashlib.sha256()
    for role in scoring.CONTEXT_IDS:
        grid = blur.spatial_gaussian(grids[role], dose)
        scoring.check(
            dose == 0 or not np.array_equal(grid, grids[role]),
            "Expected nonzero digital perturbation",
        )
        energy[role] = blur.sobel_energy(grid)
        posterior = model(grid)
        checksum.update(posterior[CHANNELS[0]].tobytes())
        for spot, origin in scoring.SPOT_CONTEXT.items():
            if origin != role:
                continue
            center = scoring.GRID_HALF_UM + mpp * spots[spot]
            for rule, radius in radii.items():
                for channel, values in posterior.items():
                    means[channel][rule][spot] = scoring.disk_mean(
                        values, center, radius
                    )
    compared = {
        channel: {
            rule: scoring.compared(spot_means) for rule, spot_means in rows.items()
        }
        for channel, rows in means.items()
    }
    max_mean_error = max(
        abs(
            means[CHANNELS[0]][rule][spot]
            - means[CHANNELS[1]][rule][spot]
            - means[CHANNELS[2]][rule][spot]
        )
        for rule in radii
        for spot in scoring.SPOT_CONTEXT
    )
    scoring.check(max_mean_error <= 6e-8, "Analytic means do not conserve class sums")
    return compared, energy, checksum.hexdigest(), max_mean_error


def audit(args):
    lock = scoring.read(LOCK, LOCK_SHA)
    pins = lock["pins"]
    for path, key in (
        (Path(scoring.__file__), "e348_worker"),
        (Path(blur.__file__), "e369_worker"),
        (Path(p13.__file__), "e374_worker"),
        (
            scoring.ROOT / "scripts/ml/run_e94_mask_inference.py",
            "e94_inference_adapter",
        ),
    ):
        scoring.check(scoring.file_digest(path) == pins[key], f"{key} changed")
    scoring.check(
        lock["experiment"] == "E375"
        and [dose for _, dose in blur.DOSES] == lock["blur"]["sigma_nominal_um"]
        and pins["e374_protocol"] == p13.LOCK_SHA,
        "The exact P13 blur experiment scope changed",
    )
    reference = p13.load_lock()
    blur.check_gaussian()
    lineage, grids, spots, mpp, prior_total = exact_inputs(args, lock, reference)
    model_pin = scoring.loaded_model_pin("beetle")
    scoring.check(model_pin == reference["model"], "Frozen model pin changed")
    model = authentic_predictor(args.assets)
    radii = dict(
        zip(
            blur.RULES,
            (
                reference["primary_diameter_um"] / 2,
                mpp * reference["secondary_diameter_native_px"] / 2,
            ),
            strict=True,
        )
    )
    results = {}
    base = None
    previous_energy = None
    for label, dose in blur.DOSES:
        rates, energy, pixel_sha, max_error = score_dose(
            model, grids, spots, mpp, radii, dose
        )
        if dose == 0:
            scoring.check(
                rates[CHANNELS[0]] == {rule: prior_total[rule] for rule in blur.RULES},
                "Original exact E374 nominal-base results did not reproduce",
            )
            base = rates
        else:
            scoring.check(
                all(0 <= energy[key] < previous_energy[key] for key in energy),
                "Expected lower within-context digital bandwidth under stronger blur",
            )
        results[label] = {
            "sigma_nominal_um": dose,
            "channels": {
                channel: blur.paired_results(dose, rates[channel], base[channel])[
                    "disk_rules"
                ]
                for channel in CHANNELS
            },
            "central_sobel_energy_inverse_nominal_um2": energy,
            "exact_original_total_posterior_pixels_sha256": pixel_sha,
            "max_spot_class_mean_conservation_error": max_error,
        }
        previous_energy = energy
    return {
        "experiment": "E375",
        "protocol_sha256": LOCK_SHA,
        "worker_sha256": scoring.file_digest(Path(__file__)),
        **lineage,
        "e374_original_scored_receipt_sha256": pins["e374_result"],
        "e374_blinded_gate_sha256": pins["e374_gate"],
        "e374_assembly_scope_sha256": pins["e374_assembly"],
        "exact_original_baseline_means_and_contrasts_reproduced": True,
        "physical_scanner_calibration_verified": False,
        "threads": THREADS,
        "mpp_nominal": mpp,
        "posterior_context_dose_calls": len(scoring.CONTEXT_IDS) * len(blur.DOSES),
        "exact_pixel_total_parity_every_forward": True,
        "model_pin": model_pin,
        "results": results,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "geometry",
        "crop-manifest",
        "quality-seal",
        "assembly",
        "assets",
        "output",
    ):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    scoring.write(args.output, audit(args))


if __name__ == "__main__":
    main()
