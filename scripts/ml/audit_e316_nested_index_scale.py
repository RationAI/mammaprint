"""Audit one positive zero-intercept numeric scale on family-purged training OOF scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml import audit_e157_nested_index_probability as nested
from scripts.ml import fit_e147_cluster_conditional_ridge as ridge
from scripts.ml.backfill_e311_tier_magnitude_intervals import TIERS, tiers
from scripts.ml.fit_magnification_mask_screen import auc_draws, stratified_record_draws


LOCK_SHA = "4ae101f487ef4ee2148849124c4e4874536616d5bb99dea7be5f9f933e9cf0fe"


def mae_scale(score, target):
    keep = score != 0
    if not keep.any() or not (np.isfinite(score).all() and np.isfinite(target).all()):
        raise ValueError(
            "The scale requires finite data and at least one nonzero score"
        )
    ratio = target[keep] / score[keep]
    weight = np.abs(score[keep])
    order = np.argsort(ratio, kind="stable")
    half = weight.sum() / 2
    median = float(ratio[order[np.searchsorted(np.cumsum(weight[order]), half)]])
    if not np.isfinite(median) or median <= 0:
        raise ValueError("The exact MAE minimizer must preserve the prediction sign")
    # Each strict side of a weighted median can carry at most half the mass.
    tolerance = 1e-12 * weight.sum()
    if (
        weight[ratio < median].sum() > half + tolerance
        or weight[ratio > median].sum() > half + tolerance
    ):
        raise ValueError("The LAD optimum condition did not replay")
    return median


def fit_oof(data, target, gram, parts, baseline):
    calibrated = np.full(len(target), np.nan)
    bank = {
        name: nested.score_part(gram, target, part)
        for name, part in parts.items()
        if len(part.held_folds) == 2
    }
    details = {}
    for outer in ridge.FOLDS:
        part = parts[f"o{outer}"]
        inner, ledger = nested.inner_scores(data, gram, parts, target, outer, bank)
        fit_target = target[part.fit]
        scale = mae_scale(inner, fit_target)
        held = baseline[part.held]
        calibrated[part.held] = scale * held

        held_families = np.isin(data.families, data.families[part.held])
        perturbed = target.copy()
        perturbed[held_families] = 3 - 10 * target[held_families]
        checked_inner, checked_ledger = nested.inner_scores(
            data, gram, parts, perturbed, outer
        )
        np.testing.assert_array_equal(checked_inner, inner)
        np.testing.assert_array_equal(nested.score_part(gram, perturbed, part), held)
        checked_scale = mae_scale(checked_inner, perturbed[part.fit])
        if scale != checked_scale or checked_ledger != ledger:
            raise ValueError(
                "Held family label changes affected the factor or fit eligibility"
            )
        if not np.array_equal(
            np.argsort(held, kind="stable"),
            np.argsort(calibrated[part.held], kind="stable"),
        ):
            raise ValueError("A positive factor changed the within-fold ordering")
        within_fold_auroc = float(roc_auc_score(target[part.held] >= 0, held))
        if within_fold_auroc != roc_auc_score(
            target[part.held] >= 0, calibrated[part.held]
        ):
            raise ValueError("A positive factor changed within-fold AUROC")
        inner_baseline = float(np.mean(np.abs(fit_target - inner)))
        inner_scaled = float(np.mean(np.abs(fit_target - scale * inner)))
        if inner_scaled > inner_baseline + 1e-12:
            raise ValueError("The fitted inner MAE exceeds the unscaled feasible value")
        details[outer] = {
            "scale": scale,
            "inner_rows": len(inner),
            "zero_inner_scores": int(np.count_nonzero(inner == 0)),
            "inner_partitions": ledger,
            "inner_mae_baseline": inner_baseline,
            "inner_mae_scaled": inner_scaled,
            "held_rows": len(held),
            "within_fold_auroc_both_arms": within_fold_auroc,
            "held_mae_baseline": float(np.mean(np.abs(target[part.held] - held))),
            "held_mae_scaled": float(np.mean(np.abs(target[part.held] - scale * held))),
            "outer_held_family_labels_perturbed": int(held_families.sum()),
            "held_family_label_perturbation_preserved_inner_scores_scale_and_held_baseline": True,
        }
    if not np.isfinite(calibrated).all():
        raise ValueError("Missing or nonfinite grouped OOF scaled score")
    np.testing.assert_array_equal(calibrated >= 0, baseline >= 0)
    return calibrated, details


def score_summary(target, prediction, families):
    ref = tiers(target)
    pred = tiers(prediction)
    table = np.bincount(4 * ref + pred, minlength=16).reshape(4, 4)
    exact = int(np.trace(table))
    tail = int(table[[0, 3]].sum())
    tail_exact = int(table[0, 0] + table[3, 3])
    adjacent = int(table[0, 1] + table[3, 2])
    return {
        "index_mae": float(np.mean(np.abs(target - prediction))),
        "auroc": float(roc_auc_score(target >= 0, prediction)),
        "sign_correct": int(np.count_nonzero((target >= 0) == (prediction >= 0))),
        "outside_index_range": int(np.count_nonzero(np.abs(prediction) > 1)),
        "exact_tier_correct": exact,
        "exact_tier_accuracy": exact / len(target),
        "tier_confusion": table.tolist(),
        "by_reference_tier": {
            name: {
                "n": int(table[i].sum()),
                "families": len(set(families[ref == i])),
                "exact": int(table[i, i]),
            }
            for i, name in enumerate(TIERS)
        },
        "extreme_tiers": {
            "n": tail,
            "families": len(set(families[np.isin(ref, [0, 3])])),
            "exact": tail_exact,
            "same_sign_adjacent": adjacent,
            "wrong_sign": tail - tail_exact - adjacent,
        },
    }


def comparisons(target, baseline, scaled, families, bootstrap):
    original = score_summary(target, baseline, families)
    candidate = score_summary(target, scaled, families)
    draws = stratified_record_draws(
        target >= 0, families, bootstrap["replicates"], bootstrap["seed"]
    )
    rank_change = auc_draws(target >= 0, scaled, draws) - auc_draws(
        target >= 0, baseline, draws
    )
    error_change = np.abs(target - scaled) - np.abs(target - baseline)
    ref = tiers(target)
    extreme = np.isin(ref, (0, 3))
    exact_change = (tiers(scaled) == ref).astype(int) - (tiers(baseline) == ref)
    tail_draw = [ix[extreme[ix]] for ix in draws]
    measures = {
        "index_mae": (error_change.mean(), [error_change[ix].mean() for ix in draws]),
        "auroc": (candidate["auroc"] - original["auroc"], rank_change),
        "exact_tier_accuracy": (
            exact_change.mean(),
            [exact_change[ix].mean() for ix in draws],
        ),
        "extreme_tier_exact_accuracy": (
            exact_change[extreme].mean(),
            [exact_change[ix].mean() for ix in tail_draw],
        ),
    }
    return (
        original,
        candidate,
        {
            name: {
                "scaled_minus_baseline": float(point),
                "paired_family_percentile_95": np.quantile(
                    values, [0.025, 0.975]
                ).tolist(),
            }
            for name, (point, values) in measures.items()
        },
    )


def run(args):
    lock = json.loads(ridge.sealed(args.lock, LOCK_SHA).read_bytes())
    pins = lock["inputs"]
    e157 = json.loads(ridge.sealed(args.e157, pins["e157_report_sha256"]).read_bytes())
    if file_digest(Path(nested.__file__)) != pins["e157_worker_sha256"]:
        raise ValueError("E157 score builder changed")
    data, _ = ridge.read_training(args.roster, args.pool)
    target = ridge.read_training_target_slice(
        args.training_targets, pins["training_target_slice_sha256"], data
    )
    parts = ridge.compile_partitions(data)
    plan = ridge.lock_contents(data, parts)
    if ridge.canonical_sha(plan) != pins["e157_partition_plan_sha256"] or any(
        len(parts[f"o{k}"].fit) != e157["folds"][str(k)]["eligible_calibration_rows"]
        for k in ridge.FOLDS
    ):
        raise ValueError("E157 family-purged partitions did not replay")
    with threadpool_limits(2, user_api="blas"):
        mean = data.mean.astype(np.float64)
        gram = mean @ mean.T
        baseline = ridge.fixed_baseline(gram, parts, target)
        parity = ridge.verify_attestation(args.e153_attestation, plan, baseline)
        scaled, folds = fit_oof(data, target, gram, parts, baseline)
    original, candidate, paired = comparisons(
        target, baseline, scaled, data.families, lock["bootstrap"]
    )
    e144 = json.loads(ridge.sealed(args.e144, pins["e144_report_sha256"]).read_bytes())
    reference = e144["cohorts"]["record_grouped_oof_v1"]["slide_level"]
    if (
        original["tier_confusion"] != reference["tier_confusion"]
        or abs(original["index_mae"] - reference["mae"]) > 1e-10
        or abs(original["auroc"] - reference["auroc"]) > 1e-10
    ):
        raise ValueError("E144 grouped training reference scores changed")
    mae_improved = paired["index_mae"]["paired_family_percentile_95"][1] < 0
    no_tier_decline = candidate["exact_tier_correct"] >= original[
        "exact_tier_correct"
    ] and all(
        candidate["by_reference_tier"][name]["exact"]
        >= original["by_reference_tier"][name]["exact"]
        for name in ("high_2", "ultralow")
    )
    ridge.write_json(
        args.output,
        {
            "experiment": "E316",
            "scope": lock["scope"],
            "source_sha256": pins,
            "lock_sha256": LOCK_SHA,
            "worker_sha256": file_digest(Path(__file__)),
            "training_slides": len(target),
            "normalized_families": len(set(data.families)),
            "baseline_parity": parity,
            "bootstrap": lock["bootstrap"],
            "folds": folds,
            "baseline": original,
            "scaled": candidate,
            "paired": paired,
            "predeclared_replacement_gate_passed": bool(
                mae_improved and no_tier_decline
            ),
            "changed_signs": 0,
            "archive_or_test_evaluated": False,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "roster",
        "pool",
        "training-targets",
        "e153-attestation",
        "e157",
        "e144",
        "output",
    ):
        cli.add_argument(f"--{name}", type=Path, required=True)
    run(cli.parse_args())
