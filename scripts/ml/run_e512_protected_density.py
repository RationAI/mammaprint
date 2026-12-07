"""Replay a fixed sign-preserving density rule on sealed training OOF scores."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.ml.e147_cluster_feature_contract import canonical_sha, sealed
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    DENSITY,
    INCUMBENT,
    OPTIMUS,
    answer_summary,
    fixed_coverage_mask,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.run_e492_nested_optimus_mitosis import ARMS as E492_ARMS
from scripts.ml.run_e492_nested_optimus_mitosis import DRAWS, SEED, TRAIN_ROWS


E492_FIT_SHA = "69d01ad0e2eaee5adce89f0586f08262a7e0ac3a2c1a954ecbddf671b80a4db8"
E508_LOCK_SHA = "2a37e9abba75c59a791addc60dd5d9689ade364ea21bd800f8eb6ff5182aecd3"
TRAIN_FAMILIES = 1413
CAPPED = "density_half_margin_cap"
REVERT = "density_hard_revert"
MIN_AUROC_GAIN = 0.005


def corrected_scores(base, density):
    return {
        CAPPED: np.minimum(density, base + 0.5 * np.abs(base)),
        REVERT: np.where((base < 0) & (density >= 0), base, density),
    }


def load_inputs(e492_dir, e508_dir):
    fit = json.loads(sealed(e492_dir / "manifest.json", E492_FIT_SHA).read_bytes())
    if (
        fit["experiment"] != "E492"
        or fit["scope"] != "train_oof"
        or fit["train_rows"] != TRAIN_ROWS
        or fit["folds"] != 5
        or fit["archive_inputs"] != []
        or fit["test_inputs"] != []
    ):
        raise ValueError("Expected the original E492 training-only fit")
    receipt = json.loads(
        sealed(
            e492_dir / "training-input-receipt.json", fit["inputs_manifest_sha256"]
        ).read_bytes()
    )
    train_lock = json.loads(
        sealed(e508_dir / "fit-lock.json", E508_LOCK_SHA).read_bytes()
    )
    attestation_sha = train_lock["training_attestation_sha256"]
    with np.load(
        sealed(e508_dir / "e503-training.npz", attestation_sha), allow_pickle=False
    ) as training:
        if sorted(training.files) != ["families", "folds", "ids", "scores", "target"]:
            raise ValueError("Expected the sealed training-only attestation")
        ids, families, folds, target = (
            training[k] for k in ("ids", "families", "folds", "target")
        )
    if (
        any(x.shape != (TRAIN_ROWS,) for x in (ids, families, folds, target))
        or ids.dtype.kind != "U"
        or families.dtype.kind != "U"
        or not all(ids)
        or not all(families)
        or len(set(ids)) != TRAIN_ROWS
        or len(set(families)) != TRAIN_FAMILIES
        or set(folds) != {1, 2, 3, 4, 5}
        or not np.isfinite(target).all()
        or set(target >= 0) != {False, True}
        or receipt["scope"] != "train_only"
        or canonical_sha(ids.tolist()) != receipt["canonical_training_order_sha256"]
    ):
        raise ValueError("Training rows differ from the original E492 roster")
    for name, array, dtype in (("folds", folds, "<i8"), ("target", target, "<f8")):
        witness = hashlib.sha256(array.astype(dtype, copy=False).tobytes()).hexdigest()
        if witness != receipt["arrays"][name]["sha256"]:
            raise ValueError(f"Training {name} differs from the original E492 inputs")
    predictions_name = "predictions.private.npz"
    predictions_sha = fit["artifacts"][predictions_name]
    with np.load(
        sealed(e492_dir / predictions_name, predictions_sha), allow_pickle=False
    ) as predictions:
        if (
            sorted(predictions.files) != sorted(("ids", "folds", *E492_ARMS))
            or not np.array_equal(predictions["ids"], ids)
            or not np.array_equal(predictions["folds"], folds)
        ):
            raise ValueError("E492 scores disagree with the exact training order")
        scores = {arm: predictions[arm] for arm in (INCUMBENT, OPTIMUS, DENSITY)}
    if any(
        s.shape != target.shape or not np.isfinite(s).all() for s in scores.values()
    ):
        raise ValueError(
            "Expected a finite E492 score for every original training slide"
        )
    provenance = {
        "e492_fit_sha256": E492_FIT_SHA,
        "e492_training_receipt_sha256": fit["inputs_manifest_sha256"],
        "e492_predictions_sha256": predictions_sha,
        "e508_training_lock_sha256": E508_LOCK_SHA,
        "e508_training_attestation_sha256": attestation_sha,
    }
    return ids, families, target, scores, provenance


def directional_misses(target, baseline, candidate, draws):
    result = {}
    for label, eligible, miss in (
        ("strong_high_risk", target <= -0.30, np.greater_equal),
        ("strong_low_risk", target >= 0.30, np.less),
    ):
        before = eligible & miss(baseline, 0)
        after = eligible & miss(candidate, 0)
        introduced, corrected = after & ~before, before & ~after
        difference = introduced.astype(int) - corrected
        samples = [
            difference[draw].sum() / eligible[draw].sum()
            for draw in draws
            if eligible[draw].any()
        ]
        result[label] = {
            "slides": int(eligible.sum()),
            "baseline_misses": int(before.sum()),
            "candidate_misses": int(after.sum()),
            "introduced": int(introduced.sum()),
            "corrected": int(corrected.sum()),
            "delta_miss_rate_ci": np.quantile(samples, (0.025, 0.975)).tolist()
            if samples
            else None,
        }
    return result


def evaluate(ids, families, target, original, *, draws_count=DRAWS):
    scores = original | corrected_scores(original[OPTIMUS], original[DENSITY])
    draws = stratified_record_draws(target >= 0, families, draws_count, SEED)
    stats = {arm: point_estimates(target, s) for arm, s in scores.items()}
    boot = {arm: bootstrap_metrics(target, s, draws) for arm, s in scores.items()}
    matched = {
        arm: answer_summary(target, s, fixed_coverage_mask(s, ids))
        for arm, s in scores.items()
    }
    contrasts = {}
    for candidate, baseline in (
        (CAPPED, OPTIMUS),
        (CAPPED, DENSITY),
        (CAPPED, INCUMBENT),
        (DENSITY, OPTIMUS),
        (REVERT, OPTIMUS),
    ):
        delta = {}
        for idx, metric in enumerate(("auroc", "index_mae")):
            delta[f"delta_{metric}"] = (
                stats[candidate][metric] - stats[baseline][metric]
            )
            samples = boot[candidate][idx] - boot[baseline][idx]
            delta[f"delta_{metric}_ci"] = np.quantile(samples, (0.025, 0.975)).tolist()
        contrasts[f"{candidate}_vs_{baseline}"] = delta | directional_misses(
            target, scores[baseline], scores[candidate], draws
        )
    primary = contrasts[f"{CAPPED}_vs_{OPTIMUS}"]
    changed_base_calls = int(((scores[OPTIMUS] < 0) & (scores[CAPPED] >= 0)).sum())
    gates = {
        "auroc_gain_and_positive_ci": primary["delta_auroc"] >= MIN_AUROC_GAIN
        and primary["delta_auroc_ci"][0] > 0,
        "lower_mae": primary["delta_index_mae"] < 0,
        "no_lost_base_high_risk_calls": changed_base_calls == 0,
        "no_introduced_strong_high_risk_misses": primary["strong_high_risk"][
            "introduced"
        ]
        == 0,
        "matched_coverage_agreement_no_lower": matched[CAPPED]["agreement"]
        >= matched[OPTIMUS]["agreement"],
        "matched_coverage_strong_high_risk_misses_no_higher": matched[CAPPED][
            "missed_strong_high_risk"
        ]
        <= matched[OPTIMUS]["missed_strong_high_risk"],
    }
    return {
        "experiment": "E512",
        "scope": "original_training_grouped_oof",
        "training_slides": len(target),
        "normalized_families": len(set(families)),
        "archive_inputs": [],
        "test_inputs": [],
        "paired_family_bootstrap_draws": draws_count,
        "paired_family_bootstrap_seed": SEED,
        "base_high_risk_calls_lost": changed_base_calls,
        "arm_metrics": stats,
        "contrasts": contrasts,
        "matched_coverage": matched,
        "promotion_gates": gates,
        "passes_promotion": all(gates.values()),
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("e492-fit", "e508-inputs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if os.path.lexists(args.output) or not args.output.parent.is_dir():
        parser.error("Use a new aggregate file under an existing output directory")
    ids, families, target, original, provenance = load_inputs(
        args.e492_fit, args.e508_inputs
    )
    report = evaluate(ids, families, target, original) | {
        "input_provenance": provenance
    }
    encoded = json.dumps(report, allow_nan=False, sort_keys=True)
    with TemporaryDirectory(prefix=".e512-", dir=args.output.parent) as temp:
        staged = Path(temp) / "aggregate.json"
        staged.write_text(encoded + "\n", encoding="utf-8")
        os.link(staged, args.output)
    print(encoded)


if __name__ == "__main__":
    main()
