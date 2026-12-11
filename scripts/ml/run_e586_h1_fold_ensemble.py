"""Score H1 residual90 with the five grouped-fold ridge heads instead of the refit (E586).

The heads use the frozen E563 recipe unchanged: slide mean pooling, fit-only
centered-feature-energy normalization, ridge alpha 1 and an unpenalized intercept.
Only the way the fitted heads are combined changes.

Order of work:

1. Custody. The E563 manifest must match its pinned SHA-256, and every E563 artifact
   read here must match the digest in that manifest. The pooled slide order must be
   the sorted development roster.
2. Replay gate. E563 grouped OOF and validation scores are refitted from the pooled
   H1 residual90 means. The AUROC and index MAE witnesses must match to 1e-10 and
   so must the saved per-slide predictions. Nothing new is scored before this passes.
3. Primary, grouped training OOF (1,428 slides). Each held-out outer fold is scored
   by the mean of four inner heads, each fitted on three of the four outer-training
   folds (``cross_validation`` inside the outer fit partition). The baseline is the
   E563 single refit on all four outer-training folds.
4. Descriptive, reused validation (304 slides). The five original fold heads, each
   with the families that overlap validation dropped from its fit (``purged_indices``),
   are averaged. The baseline is the E563 refit on training minus those families.

Paired contrasts use the E563 sign-stratified family bootstrap draws (2,000, seed
20261205), checked against the recorded draw digests. The test split is never
opened: only E563 development artifacts, the roster and the mapping are read. The
aggregate printed to stdout holds no slide identifiers.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, load_membership
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import (
    ALPHA,
    COHORTS,
    DRAWS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRONG,
    TOL,
    WIDTHS,
    arm_metrics,
    draw_digest,
    paired_contrast,
    score_cohorts,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E586"
ARM = "h1_residual90"
ENSEMBLE, REFIT = "fold_ensemble", "refit"
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
MANIFEST = "manifest.json"
POOLED = f"pooled-{ARM}.private.npz"
PREDICTIONS = "predictions.private.npz"
AGGREGATE = "aggregate.json"
ARTIFACTS = (POOLED, PREDICTIONS, AGGREGATE)
OUTER_FOLDS = 5
MIN_DELTA_AUROC = 0.005
THREADS = 4


# ------------------------------------------------------------------ inputs


def load_e563(spec, mapping_sha256):
    """Verify the E563 manifest and each artifact digest before anything is parsed."""
    root = Path(spec["directory"])
    if file_digest(root / MANIFEST) != spec["manifest_sha256"]:
        raise ValueError("The E563 manifest differs from the pinned digest")
    manifest = json.loads((root / MANIFEST).read_bytes())
    if (
        manifest.get("experiment") != "E563"
        or manifest.get("roster_sha256") != ROSTER_SHA256
        or manifest.get("mapping_sha256") != mapping_sha256
        or manifest.get("head_sha256") != spec["head_sha256"]
    ):
        raise ValueError("The E563 manifest does not describe the pinned baseline")
    receipts = {MANIFEST: spec["manifest_sha256"]}
    for name in ARTIFACTS:
        expected = manifest.get("artifacts", {}).get(name)
        if not isinstance(expected, str) or file_digest(root / name) != expected:
            raise ValueError(f"E563 artifact digest mismatch: {name}")
        receipts[name] = expected
    with np.load(root / POOLED, allow_pickle=False) as data:
        pooled = {key: data[key] for key in ("slide_ids", "counts", "features")}
    keys = (
        "train_ids",
        "val_ids",
        *(f"{ARM}__{cohort}" for cohort in COHORTS),
    )
    with np.load(root / PREDICTIONS, allow_pickle=False) as data:
        predictions = {key: data[key] for key in keys}
    aggregate = json.loads((root / AGGREGATE).read_bytes())
    return pooled, predictions, aggregate, receipts


def check_witnesses(aggregate, witnesses, head_sha256):
    """The saved E563 aggregate must agree with the committed evidence witnesses."""
    if aggregate.get("experiment") != "E563" or aggregate.get("head_sha256") != head_sha256:
        raise ValueError("The saved E563 aggregate is not the pinned baseline")
    for cohort in COHORTS:
        saved = aggregate["cohorts"][cohort]
        metrics = saved["arm_metrics"][ARM]
        expected = witnesses[cohort]
        if (
            metrics["auroc"] != expected["auroc"]
            or metrics["index_mae"] != expected["index_mae"]
            or saved["bootstrap_draw_sha256"] != expected["bootstrap_draw_sha256"]
        ):
            raise ValueError(f"The saved E563 aggregate differs from the {cohort} witness")


def development(config):
    """Roster order, targets, folds and families exactly as E563 built them."""
    if (
        config["reference_roster"]["sha256"] != ROSTER_SHA256
        or config["data_mapping"]["sha256"] != MAPPING_SHA256
    ):
        raise ValueError("Expected the pinned development roster and mapping")
    roster = load_reference_roster(config)
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = np.array([roster[s]["record_num"] for s in ids])
    folds = np.array([roster[s]["fold"] for s in ids])
    families = np.array([canonical_family(r) for r in records])
    if any(
        s not in mapping
        or mapping[s].split != sp
        or mapping[s].record_num != r
        or mapping[s].target is None
        for s, sp, r in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    if (len(train), len(val)) != tuple(SPLIT_COUNTS.values()) or not np.isfinite(
        target
    ).all():
        raise ValueError("Unexpected development coverage")
    return ids, target, folds, families, train, val


def check_alignment(ids, train, val, pooled, predictions):
    features = pooled["features"]
    if (
        not np.array_equal(pooled["slide_ids"], ids)
        or not np.array_equal(predictions["train_ids"], ids[train])
        or not np.array_equal(predictions["val_ids"], ids[val])
    ):
        raise ValueError("E563 artifacts are not in the development roster order")
    if (
        features.shape != (len(ids), WIDTHS["h_optimus_1"])
        or not np.isfinite(features).all()
        or (pooled["counts"] <= 0).any()
    ):
        raise ValueError("Unexpected pooled H1 residual90 features")


def replay(features, target, families, folds, train, val, predictions, witnesses):
    """Refit E563 from the pooled means and require its witnesses to 1e-10."""
    scores = score_cohorts(features, target, families, folds, train, val)
    result = {}
    for cohort, rows in zip(COHORTS, (train, val), strict=True):
        metrics = arm_metrics(target[rows], scores[cohort])
        expected = witnesses[cohort]
        metric_delta = max(
            abs(metrics["auroc"] - expected["auroc"]),
            abs(metrics["index_mae"] - expected["index_mae"]),
        )
        score_delta = float(
            np.max(np.abs(scores[cohort] - predictions[f"{ARM}__{cohort}"]))
        )
        if metric_delta > TOL or score_delta > TOL:
            raise ValueError(f"The E563 {cohort} replay failed: {metric_delta}, {score_delta}")
        result[cohort] = {
            "expected_auroc_index_mae": [expected["auroc"], expected["index_mae"]],
            "metric_max_abs_difference": metric_delta,
            "score_max_abs_difference": score_delta,
        }
    return scores, result


# ------------------------------------------------------------------ scoring


def head_scores(gram, target, fit, held):
    scores, *_ = dual_predictions(gram, target, fit, held, ALPHA)
    return scores[:, 0]


def fold_heads(gram, target, families, folds, eligible, held):
    """One head per original fold inside ``eligible``, each purged of ``held`` families."""
    heads, fit_slides, dropped = [], [], []
    for _, fit, _ in cross_validation(eligible, folds, families, target):
        kept = purged_indices(families, fit, held)
        if len(set(target[kept] >= 0)) != 2:
            raise ValueError("A fold head lost a sign class after the family purge")
        heads.append(head_scores(gram, target, kept, held))
        fit_slides.append(len(kept))
        dropped.append(len(fit) - len(kept))
    return np.stack(heads), fit_slides, dropped


def spread(target, heads):
    """Mean and sample SD (ddof 1) of AUROC and index MAE across single heads."""
    values = {
        key: np.array([arm_metrics(target, h)[key] for h in heads])
        for key in ("auroc", "index_mae")
    }
    return {
        "heads": len(heads),
        **{f"{key}_mean": float(v.mean()) for key, v in values.items()},
        **{f"{key}_sd": float(v.std(ddof=1)) for key, v in values.items()},
    }


def nested_oof(gram, target, families, folds, train):
    """Refit and four-head inner ensemble for each original outer fold."""
    refit = np.full(len(target), np.nan)
    ensemble = np.full(len(target), np.nan)
    per_fold, singles = [], []
    plan = cross_validation(train, folds, families, target)
    if len(plan) != OUTER_FOLDS:
        raise ValueError("Expected the five original outer folds")
    for fold, fit, held in plan:
        if set(families[fit]) & set(families[held]):
            raise ValueError("An outer fit partition shares a family with its fold")
        heads, sizes, _ = fold_heads(gram, target, families, folds, fit, held)
        if len(heads) != OUTER_FOLDS - 1 or any(size >= len(fit) for size in sizes):
            raise ValueError("Each outer fold needs four strictly smaller inner heads")
        refit[held] = head_scores(gram, target, fit, held)
        ensemble[held] = heads.mean(axis=0)
        singles.extend((target[held], h) for h in heads)
        y = target[held]
        per_fold.append(
            {
                "fold": fold,
                "slides": len(held),
                "outer_fit_slides": len(fit),
                "inner_fit_slides": sizes,
                "refit": {
                    key: arm_metrics(y, refit[held])[key]
                    for key in ("auroc", "index_mae")
                },
                ENSEMBLE: {
                    key: arm_metrics(y, ensemble[held])[key]
                    for key in ("auroc", "index_mae")
                },
                "inner_heads": spread(y, heads),
            }
        )
    if not (np.isfinite(refit[train]).all() and np.isfinite(ensemble[train]).all()):
        raise ValueError("Outer folds must cover every training slide")
    pooled_auroc = np.array([arm_metrics(y, h)["auroc"] for y, h in singles])
    pooled_mae = np.array([arm_metrics(y, h)["index_mae"] for y, h in singles])
    across = {
        "heads": len(singles),
        "auroc_mean": float(pooled_auroc.mean()),
        "auroc_sd": float(pooled_auroc.std(ddof=1)),
        "index_mae_mean": float(pooled_mae.mean()),
        "index_mae_sd": float(pooled_mae.std(ddof=1)),
    }
    return refit[train], ensemble[train], per_fold, across


# ------------------------------------------------------------------ metrics


def miss_transitions(target, candidate, baseline):
    high = target <= -STRONG
    c_miss, b_miss = high & (candidate >= 0), high & (baseline >= 0)
    return {
        "strong_high_risk_misses_corrected": int((b_miss & ~c_miss).sum()),
        "strong_high_risk_misses_introduced": int((c_miss & ~b_miss).sum()),
        "sign_disagreements": int(((candidate >= 0) != (baseline >= 0)).sum()),
    }


def agreement(candidate, baseline):
    ranks = [np.argsort(np.argsort(v, kind="stable"), kind="stable") for v in (candidate, baseline)]
    return {
        "pearson": float(np.corrcoef(candidate, baseline)[0, 1]),
        "spearman": float(np.corrcoef(*ranks)[0, 1]),
        "max_abs_difference": float(np.max(np.abs(candidate - baseline))),
        "mean_abs_difference": float(np.mean(np.abs(candidate - baseline))),
    }


def decision(contrast):
    """Preregistered go rule on the primary grouped OOF contrast."""
    gain = (
        contrast["delta_auroc"] >= MIN_DELTA_AUROC and contrast["delta_auroc_ci"][0] > 0
    )
    mae_not_worse = contrast["delta_index_mae_ci"][1] <= 0
    flag = contrast["delta_strong_high_risk_misses"] > 0
    return {
        "min_delta_auroc": MIN_DELTA_AUROC,
        "auroc_gain_with_ci_above_zero": bool(gain),
        "index_mae_upper_bound_not_above_zero": bool(mae_not_worse),
        "strong_high_risk_net_increase_flag": bool(flag),
        "adopt_fold_ensemble": bool(gain and mae_not_worse and not flag),
    }


def compare(cohort, target, families, scores, expected_draws):
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    if draw_digest(draws) != expected_draws:
        raise ValueError(f"The {cohort} bootstrap draws differ from E563")
    contrast = paired_contrast(target, scores[ENSEMBLE], scores[REFIT], draws)
    return {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "bootstrap_draw_sha256": expected_draws,
        "arm_metrics": {arm: arm_metrics(target, s) for arm, s in scores.items()},
        f"{ENSEMBLE}_minus_{REFIT}": contrast
        | miss_transitions(target, scores[ENSEMBLE], scores[REFIT]),
        "score_agreement": agreement(scores[ENSEMBLE], scores[REFIT]),
    }


# ------------------------------------------------------------------ run


def run(config):
    started = perf_counter()
    ids, target, folds, families, train, val = development(config)
    pooled, predictions, saved, receipts = load_e563(
        config["e563"], config["data_mapping"]["sha256"]
    )
    witnesses = config["witnesses"]
    check_witnesses(saved, witnesses, config["e563"]["head_sha256"])
    check_alignment(ids, train, val, pooled, predictions)
    features = pooled["features"]
    with threadpool_limits(limits=THREADS, user_api="blas"):
        baseline, replayed = replay(
            features, target, families, folds, train, val, predictions, witnesses
        )
        print("The E563 replay matched the recorded witnesses.", flush=True)
        x = features.astype(np.float64)
        gram = x @ x.T
        refit, ensemble, per_fold, inner = nested_oof(
            gram, target, families, folds, train
        )
        if np.max(np.abs(refit - baseline[COHORTS[0]])) > TOL:
            raise ValueError("The nested outer refit differs from the E563 OOF scores")
        heads, sizes, dropped = fold_heads(gram, target, families, folds, train, val)
        if len(heads) != OUTER_FOLDS:
            raise ValueError("Expected five original fold heads for validation")
    primary = compare(
        COHORTS[0],
        target[train],
        families[train],
        {ENSEMBLE: ensemble, REFIT: baseline[COHORTS[0]]},
        witnesses[COHORTS[0]]["bootstrap_draw_sha256"],
    )
    primary["per_outer_fold"] = per_fold
    primary["inner_heads_across_folds"] = inner
    primary["decision"] = decision(primary[f"{ENSEMBLE}_minus_{REFIT}"])
    descriptive = compare(
        COHORTS[1],
        target[val],
        families[val],
        {ENSEMBLE: heads.mean(axis=0), REFIT: baseline[COHORTS[1]]},
        witnesses[COHORTS[1]]["bootstrap_draw_sha256"],
    )
    descriptive["single_fold_heads"] = spread(target[val], heads)
    descriptive["fold_head_fit_slides"] = sizes
    descriptive["fold_head_overlap_slides_dropped"] = dropped
    descriptive["refit_fit_slides"] = len(purged_indices(families, train, val))
    return {
        "experiment": EXPERIMENT,
        "recipe": "mean pooling, fit-only centered-feature-energy normalization, ridge alpha 1",
        "baseline": "E563 h1_residual90 refit",
        "candidate": "mean predicted index of the grouped fold heads",
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "e563_inputs": receipts,
        "test_inputs": [],
        "e563_replay": replayed,
        "primary_cohort": COHORTS[0],
        "cohorts": {COHORTS[0]: primary, COHORTS[1]: descriptive},
        "elapsed_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(json.loads(args.config.read_bytes()))
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
