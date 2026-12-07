"""Fit E515 from the protected E492 inputs and a sealed tissue recount packet."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import assemble_e492_train_inputs as binding
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml.e147_cluster_feature_contract import canonical_sha, sealed
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    answer_summary,
    fixed_coverage_mask,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.prepare_e515_control_panel import PANEL_RULE
from scripts.ml.run_e512_protected_density import directional_misses
from scripts.ml.run_e514_h1_cap_density import (
    FULL_BASE,
    FULL_DENSITY,
    read_reference,
    verify_predictions,
)


TISSUE = "h1_3000_tissue_density"
RAW_WITH_AREA = "h1_3000_density_retained_fraction"
TISSUE_WITH_AREA = "h1_3000_tissue_density_retained_fraction"
MATCHES = (
    (TISSUE, FULL_BASE),
    (TISSUE, FULL_DENSITY),
    (TISSUE_WITH_AREA, RAW_WITH_AREA),
)
MEASUREMENTS = ("original_count", "original_area", "tissue_count", "tissue_area")


def load_measurements(path, digest, training, source_lock):
    with np.load(sealed(path, digest), allow_pickle=False) as archive:
        if set(archive.files) != {"ids", *MEASUREMENTS} or not np.array_equal(
            archive["ids"], training.ids
        ):
            raise ValueError(
                "The sealed measurements differ from the original training row order"
            )
        original_count, original_area, tissue_count, tissue_area = (
            archive[name] for name in MEASUREMENTS
        )
    if (
        any(
            values.shape != training.ids.shape or not np.isfinite(values).all()
            for values in (original_count, original_area, tissue_count, tissue_area)
        )
        or original_count.dtype.kind not in "iu"
        or tissue_count.dtype.kind not in "iu"
        or np.any(
            (original_count < 0) | (tissue_count < 0) | (tissue_count > original_count)
        )
        or np.any(
            (original_area <= 0) | (tissue_area < 0) | (tissue_area > original_area)
        )
        or np.any((tissue_area == 0) & (tissue_count > 0))
    ):
        raise ValueError("Invalid count or area in the sealed measurements")
    witness = np.empty(len(training.ids), dtype=binding.DETECTOR_DTYPE)
    witness["density"] = original_count / original_area
    witness["count"] = original_count
    witness["sample_area"] = original_area
    if binding.array_digest(witness) != source_lock[
        "detector_training_numeric_witness_sha256"
    ] or not np.array_equal(witness["density"], training.density):
        raise ValueError(
            "The original detector count, area and density did not reproduce"
        )
    return (
        np.divide(
            tissue_count,
            tissue_area,
            out=training.density.copy(),
            where=tissue_area > 0,
        ),
        tissue_area / original_area,
    )


def fit(training, tissue_density, retained_fraction, reference):
    features = training.features["l1_optimus_1"].astype(float)
    gram = features @ features.T
    y = training.target
    original = np.log1p(training.density)
    tissue = np.log1p(tissue_density)
    reference_features = {FULL_BASE: (), FULL_DENSITY: (original,)}
    coverage_features = {
        RAW_WITH_AREA: (original, retained_fraction),
        TISSUE_WITH_AREA: (tissue, retained_fraction),
    }
    scores = {
        arm: np.full(len(y), np.nan)
        for arm in (*reference_features, TISSUE, *coverage_features)
    }
    designs = []

    def base(fit_rows, held_rows):
        return e492.base_scores("l1_optimus_1", features, gram, y, fit_rows, held_rows)

    for fold, fit_rows, held in e492.cross_validation(
        np.arange(len(y)), training.folds, training.families, y
    ):
        inner = e492.cross_validation(fit_rows, training.folds, training.families, y)
        if not np.array_equal(
            np.sort(np.concatenate([h for _, _, h in inner])), fit_rows
        ):
            raise ValueError("Inner assessments do not cover the original outer fit")
        inner_scores = np.full(len(y), np.nan)
        for _, inner_fit, inner_held in inner:
            inner_scores[inner_held] = base(inner_fit, inner_held)
        format_levels, year_levels = (
            np.unique(training.formats[fit_rows]),
            np.unique(training.years[fit_rows]),
        )
        fitting, assessment = (
            e492.stacker_inputs(
                score,
                training.formats[rows],
                training.years[rows],
                format_levels,
                year_levels,
            )
            for rows, score in (
                (fit_rows, inner_scores[fit_rows]),
                (held, base(fit_rows, held)),
            )
        )
        designs.append((fold, fit_rows, held, fitting, assessment))

    def fit_stackers(variants, *, optional=False):
        nonestimable = set()
        for fold, fit_rows, held, fitting, assessment in designs:
            for arm, extras in variants.items():
                train_x = np.column_stack(
                    (fitting, *(values[fit_rows] for values in extras))
                )
                held_x = np.column_stack(
                    (assessment, *(values[held] for values in extras))
                )
                weights, _, rank, _ = np.linalg.lstsq(train_x, y[fit_rows], rcond=None)
                if rank != train_x.shape[1]:
                    if optional:
                        nonestimable.add(int(fold))
                        continue
                    raise ValueError(
                        f"Rank deficient stacker in original outer fold {fold}"
                    )
                scores[arm][held] = held_x @ weights
        return sorted(nonestimable)

    fit_stackers(reference_features)
    parity = verify_predictions(scores, reference)
    for arm, name in (
        (FULL_BASE, e492.OPTIMUS),
        (FULL_DENSITY, e492.OPTIMUS + "_mitosis"),
    ):
        if not np.array_equal(
            fixed_coverage_mask(scores[arm], training.ids),
            fixed_coverage_mask(reference[name], training.ids),
        ):
            raise ValueError("The E492 replay changes matched-coverage membership")
    fit_stackers({TISSUE: (tissue,)})
    nonestimable = fit_stackers(coverage_features, optional=True)
    if nonestimable:
        for arm in coverage_features:
            del scores[arm]
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Each arm must score every original held row")
    return scores, parity, nonestimable


def transitions(target, score, keep, name):
    if name == "strong_high_risk":
        eligible, wrong = target <= -0.30, score >= 0
    else:
        eligible, wrong = target >= 0.30, score < 0
    return np.select(
        (~keep[eligible], wrong[eligible]), ("deferred", "wrong"), default="correct"
    )


def compare(training, scores):
    y = training.target
    draws = stratified_record_draws(y >= 0, training.families, e492.DRAWS, e492.SEED)
    points = {arm: point_estimates(y, score) for arm, score in scores.items()}
    boot = {arm: bootstrap_metrics(y, score, draws) for arm, score in scores.items()}
    keep = {
        arm: fixed_coverage_mask(score, training.ids) for arm, score in scores.items()
    }
    answers = {
        arm: answer_summary(y, score, keep[arm]) for arm, score in scores.items()
    }
    if any(entry["answered"] != 662 for entry in answers.values()):
        raise ValueError("Expected exactly 662 answered cases per arm")
    comparisons = {}
    for candidate, baseline in MATCHES:
        if candidate not in scores:
            continue
        matched = {}
        for name in ("strong_high_risk", "strong_low_risk"):
            before, after = (
                transitions(y, scores[arm], keep[arm], name)
                for arm in (baseline, candidate)
            )
            states = ("correct", "wrong", "deferred")
            matched[name] = {
                "transitions": {
                    a: {
                        b: int(np.count_nonzero((before == a) & (after == b)))
                        for b in states
                    }
                    for a in states
                },
                "introduced": int(
                    np.count_nonzero((before != "wrong") & (after == "wrong"))
                ),
                "corrected": int(
                    np.count_nonzero((before == "wrong") & (after == "correct"))
                ),
                "deferred_prior_miss": int(
                    np.count_nonzero((before == "wrong") & (after == "deferred"))
                ),
            }
        comparisons[f"{candidate}_vs_{baseline}"] = e492.contrast_row(
            "coverage_control" if candidate == TISSUE_WITH_AREA else "prespecified",
            "difference",
            candidate,
            baseline,
            {candidate: 1, baseline: -1},
            points,
            boot,
            None,
        ) | {
            "zero": directional_misses(y, scores[baseline], scores[candidate], draws),
            "at_662": matched
            | {
                "common_answered": int(
                    np.count_nonzero(keep[candidate] & keep[baseline])
                )
            },
        }
    increment = comparisons[f"{TISSUE}_vs_{FULL_BASE}"]
    retention = comparisons[f"{TISSUE}_vs_{FULL_DENSITY}"]
    gates = {
        "gain_vs_base": increment["delta_auroc"] >= 0.005
        and increment["delta_auroc_ci_low"] > 0
        and increment["delta_index_mae"] < 0,
        "retention_vs_density": retention["delta_auroc_ci_low"] > -0.003
        and retention["delta_index_mae_ci_high"] < 0.001,
        "improvement_vs_density_at_zero": retention["zero"]["strong_high_risk"][
            "corrected"
        ]
        > 0,
    }
    candidate_answers = answers[TISSUE]
    for arm, contrast in ((FULL_BASE, increment), (FULL_DENSITY, retention)):
        baseline_answers = answers[arm]
        before_misses = baseline_answers["missed_strong_high_risk"]
        after_misses = candidate_answers["missed_strong_high_risk"]
        gates[f"no_introduced_miss_at_zero_vs_{arm}"] = (
            contrast["zero"]["strong_high_risk"]["introduced"] == 0
        )
        gates[f"direction_and_agreement_at_662_vs_{arm}"] = (
            after_misses <= before_misses
            and candidate_answers["answered_strong_high_risk"] - after_misses
            >= baseline_answers["answered_strong_high_risk"] - before_misses
            and candidate_answers["agreement"] >= baseline_answers["agreement"]
        )
    return {
        "arm_metrics": points,
        "at_662": answers,
        "comparisons": comparisons,
        "gates": gates,
        "passes_promotion": all(gates.values()),
    }


def run(args):
    lock = binding.load_lock(args.e492_source_lock)
    packet_receipt = json.loads(
        sealed(
            args.measurement_packet / "receipt.json", args.measurement_receipt_sha256
        ).read_bytes()
    )
    if (
        packet_receipt["experiment"] != "E515"
        or packet_receipt["scope"] != "original_training_without_outcomes"
        or packet_receipt["training_rows"] != e492.TRAIN_ROWS
        or packet_receipt["source_lock_sha256"] != binding.LOCK_SHA
        or packet_receipt["control_panel_rule"] != PANEL_RULE
        or packet_receipt["qualified_controls"] != 6
        or packet_receipt["verified_original_l2_tissue_overlaps"] <= 0
        or packet_receipt["baseline_detector_numeric_witness_sha256"]
        != lock["detector_training_numeric_witness_sha256"]
    ):
        raise ValueError(
            "Measurements require the confirmed outcome-blind source receipt"
        )
    measurement = sealed(
        args.measurement_packet / "measurements.npz",
        packet_receipt["measurements_sha256"],
    )
    receipt, reference, provenance = read_reference(args.e492_fit, binding.LOCK_SHA)
    train_config = {
        "inputs": {
            "path": str(args.e492_inputs),
            "sha256": receipt["inputs_npz_sha256"],
        },
        "inputs_manifest": {
            "path": str(args.e492_fit / "training-input-receipt.json"),
            "sha256": provenance["e492_training_receipt_sha256"],
        },
    }
    data, lock_sha = e492.load_inputs(train_config)
    if (
        lock_sha != binding.LOCK_SHA
        or not np.array_equal(data.ids, reference["ids"])
        or not np.array_equal(data.folds, reference["folds"])
        or canonical_sha(data.families.tolist())
        != lock["canonical_family_order_sha256"]
    ):
        raise ValueError(
            "The training inputs differ from the original E492 folds or families"
        )
    density, retained = load_measurements(
        measurement, packet_receipt["measurements_sha256"], data, lock
    )
    with threadpool_limits(limits=4, user_api="blas"):
        scores, parity, nonestimable = fit(data, density, retained, reference)
    report = {
        "experiment": "E515",
        "scope": "original_training_grouped_oof",
        "training_rows": len(data.ids),
        "archive_inputs": [],
        "test_inputs": [],
        "baseline_parity": parity,
        "nonestimable_coverage_folds": nonestimable,
        "input_provenance": provenance
        | {
            "measurement_sha256": packet_receipt["measurements_sha256"],
            "measurement_receipt_sha256": args.measurement_receipt_sha256,
            "control_panel_sha256": packet_receipt["control_panel_sha256"],
            "registration_qualification_sha256": packet_receipt[
                "registration_qualification_sha256"
            ],
            "source_inventory_sha256": packet_receipt["inventory_sha256"],
        },
        "zero_tissue_fallback_rows": int(np.count_nonzero(retained == 0)),
    } | compare(data, scores)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "e492-source-lock",
        "e492-fit",
        "e492-inputs",
        "measurement-packet",
        "output",
    ):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--measurement-receipt-sha256", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
