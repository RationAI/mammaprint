"""Decompose the frozen E369 M2 scores into authentic BEETLE channels."""

import argparse
import os
from pathlib import Path

import numpy as np

from scripts.ml import audit_e348_lyon_m2_spot_scores as exact
from scripts.ml import audit_e369_lyon_m2_focus_perturbation as blur


LOCK = exact.REPORT / "e376-lyon-m2-epithelial-channel-lock.json"
LOCK_SHA = "698c59c034a1f957106b5291f592ff26f53b434c4a887100f4a9a0f0fc3f342b"
NAMES = {"invasive": "invasive epithelium", "noninvasive": "non-invasive epithelium"}
INDICES = {"invasive": 3, "noninvasive": 2}
CHANNELS = (*NAMES, "total")
ADD_ATOL = 2**-24


def max_absolute(values):
    return float(np.max(np.abs(values)))


def score_dose(model, grids, spots, mpp, radii, dose):
    means = {rule: {channel: {} for channel in CHANNELS} for rule in radii}
    energy = {}
    simplex_errors, addition_errors = [], []
    for context in exact.CONTEXT_IDS:
        grid = blur.spatial_gaussian(grids[context], dose)
        energy[context] = blur.sobel_energy(grid)
        posterior = model.predict_center(
            grid, center_pixels=exact.GRID_SIDE
        ).probabilities
        exact.check(
            posterior.shape == (5, exact.GRID_SIDE, exact.GRID_SIDE)
            and posterior.dtype == np.float32
            and np.all(np.isfinite(posterior) & (posterior >= 0) & (posterior <= 1)),
            "Expected five finite native float32 BEETLE probability channels",
        )
        simplex_errors.append(max_absolute(posterior.sum(axis=0, dtype=np.float64) - 1))
        channels = {name: posterior[index] for name, index in INDICES.items()}
        channels["total"] = channels["invasive"] + channels["noninvasive"]
        addition_errors.append(
            max_absolute(
                channels["total"].astype(np.float64)
                - channels["invasive"].astype(np.float64)
                - channels["noninvasive"].astype(np.float64)
            )
        )
        exact.check(
            channels["total"].dtype == np.float32 and np.all(channels["total"] <= 1),
            "Expected same float32 sum and bounds as the pinned E94 adapter",
        )
        for spot, origin in exact.SPOT_CONTEXT.items():
            if origin == context:
                center = exact.GRID_HALF_UM + mpp * spots[spot]
                for rule, radius in radii.items():
                    for channel, pixels in channels.items():
                        means[rule][channel][spot] = exact.disk_mean(
                            pixels, center, radius
                        )
    exact.check(
        max(simplex_errors) <= 1e-6 and max(addition_errors) <= ADD_ATOL,
        "Backend probabilities do not satisfy the five-class or float32 addition bounds",
    )
    return {
        "by_channel": {
            channel: {rule: exact.compared(means[rule][channel]) for rule in radii}
            for channel in CHANNELS
        },
        "central_sobel_energy_inverse_nominal_um2": energy,
        "maximum_simplex_absolute_error": max(simplex_errors),
        "maximum_float32_total_addition_error": max(addition_errors),
    }


def input_scope(args, pins):
    worker = exact.ROOT / "scripts/ml/run_e94_mask_inference.py"
    exact.check(
        exact.file_digest(worker) == pins["e94_adapter"]
        and exact.file_digest(Path(blur.__file__)) == pins["e369_worker"]
        and exact.file_digest(Path(exact.__file__)) == pins["e348_worker"]
        and pins["e348_protocol"] == exact.LOCK_SHA
        and pins["e369_protocol"] == blur.LOCK_SHA,
        "Original channel adapter, registration or blur method changed",
    )
    original_lock = exact.load_lock()
    blur_lock = exact.read(blur.LOCK, pins["e369_protocol"])
    original = exact.read(
        exact.REPORT / "e348-lyon-m2-spot-scorer-results.json", pins["e348_result"]
    )
    reference = exact.read(
        exact.REPORT / "e369-lyon-m2-focus-perturbation.json", pins["e369_result"]
    )
    grids, spots, mpp, lineage = blur.exact_inputs(
        args, blur_lock, original_lock, original
    )
    exact.check(
        reference["experiment"] == "E369"
        and reference["model_pin"] == original_lock["model"]
        and exact.loaded_model_pin("beetle") == original_lock["model"]
        and reference["original_E348_baseline_receipt_sha256"] == pins["e348_result"]
        and reference["original_E348_blinded_quality_seal_sha256"]
        == blur_lock["pins"]["e348_quality_seal"]
        and reference["mpp_nominal"] == mpp
        and all(reference[key] == value for key, value in lineage.items()),
        "E369 exact same-context reference scope changed",
    )
    radii = dict(
        zip(
            blur.RULES,
            (
                original_lock["primary_diameter_um"] / 2,
                mpp * original_lock["secondary_diameter_native_px"] / 2,
            ),
            strict=True,
        )
    )
    return grids, spots, mpp, radii, lineage, original, reference


def check_parity(scored, expected):
    by_channel = scored["by_channel"]
    for rule in blur.RULES:
        total, invasive, noninvasive = (
            by_channel[channel][rule]
            for channel in ("total", "invasive", "noninvasive")
        )
        old = expected["disk_rules"][rule]
        for metric, tolerance in (
            ("spot_means", ADD_ATOL),
            ("tumor_minus_fibrous", 2 * ADD_ATOL),
        ):
            exact.check(
                total[metric] == old[metric], f"Exact E369 total {metric} changed"
            )
            exact.check(
                all(
                    abs(value - invasive[metric][label] - noninvasive[metric][label])
                    <= tolerance
                    for label, value in total[metric].items()
                ),
                f"The two authentic BEETLE components fail sum closure for {metric}",
            )
    exact.check(
        scored["central_sobel_energy_inverse_nominal_um2"]
        == expected["central_sobel_energy_inverse_nominal_um2"],
        "The original E369 blurred RGB energy changed",
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("geometry", "crop-manifest", "quality-seal", "assets", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    lock = exact.read(LOCK, LOCK_SHA)
    pins = lock["pins"]
    exact.check(
        [dose for _, dose in blur.DOSES] == lock["sigma_nominal_um"],
        "Blur doses changed",
    )
    grids, spots, mpp, radii, lineage, original, reference = input_scope(args, pins)
    blur.check_gaussian()

    from scripts.ml.beetle_roi_inference import RUNTIME_LABELS, BeetleROI

    exact.check(
        {key: RUNTIME_LABELS[label] for key, label in NAMES.items()} == INDICES,
        "Released BEETLE runtime label indices changed",
    )
    model = BeetleROI(args.assets, 4)
    raw = {}
    for label, dose in blur.DOSES:
        at_dose = score_dose(model, grids, spots, mpp, radii, dose)
        check_parity(at_dose, reference["results"][label])
        if dose == 0:
            exact.check(
                at_dose["by_channel"]["total"]
                == {rule: original["per_scale"]["base"][rule] for rule in blur.RULES},
                "Exact original E348 baseline did not reproduce",
            )
        raw[label] = at_dose
    base = raw["unperturbed"]["by_channel"]
    results = {}
    for label, dose in blur.DOSES:
        entry = raw[label]
        results[label] = {
            **entry,
            "sigma_nominal_um": dose,
            "by_channel": {
                channel: blur.paired_results(
                    dose, entry["by_channel"][channel], base[channel]
                )["disk_rules"]
                for channel in CHANNELS
            },
        }
    exact.write(
        args.output,
        {
            "experiment": "E376",
            "protocol_sha256": LOCK_SHA,
            "worker_sha256": exact.file_digest(Path(__file__)),
            "e369_total_reference_sha256": pins["e369_result"],
            "exact_e369_total_means_contrasts_and_blur_energies": True,
            "verified_runtime_softmax_indices": INDICES,
            "model_pin": reference["model_pin"],
            "mpp_nominal": mpp,
            "physical_scanner_calibration_verified": False,
            "threads": 4,
            "contexts": len(exact.CONTEXT_IDS),
            "spots": len(exact.SPOT_CONTEXT),
            "posterior_context_dose_calls": len(exact.CONTEXT_IDS) * len(blur.DOSES),
            **lineage,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
