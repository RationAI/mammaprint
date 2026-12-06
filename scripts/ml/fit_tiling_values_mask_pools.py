"""Fit fixed grouped ridge comparisons for registered tiling-values mask pools."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, load_membership, write_json
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    reference_training_folds,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import check_file, load_l2
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family
from scripts.ml.run_l2_cm5_soft_sign import base_heads, purged_indices


ALPHA = 100.0
DRAWS = 1000
SEED = 42


def grouped_design(target, family, train, val, fold_ids):
    plan = reference_training_folds(target[train], fold_ids, 5)
    assessments = [
        (purged_indices(family, train[fit], train[assess]), assess)
        for fit, assess in plan
    ]
    full_train = purged_indices(family, train, val)
    if any(len(np.unique(target[fit] >= 0)) != 2 for fit, _ in assessments) or (
        len(np.unique(target[full_train] >= 0)) != 2
    ):
        raise ValueError(
            "A training partition lacks two sign classes after family purging"
        )
    return assessments, full_train


def grouped_scores(x, target, train, val, design):
    assessments, full_train = design
    lookup = np.full(len(target), -1, dtype=int)
    lookup[train] = np.arange(len(train))
    features = x[train]
    yt = target[train]
    gram = features @ features.T
    result = np.empty(len(train), dtype=np.float64)
    for fit, assess in assessments:
        weights, intercept = base_heads(features, gram, yt[:, None], lookup[fit])
        result[assess] = (features[assess] @ weights + intercept)[:, 0]
    weights, intercept = base_heads(features, gram, yt[:, None], lookup[full_train])
    return (
        result,
        (x[val] @ weights + intercept)[:, 0],
        weights[:, 0],
        float(intercept[0]),
    )


def load_pool(config, roster):
    pooled = check_file(config["pool"])
    receipt = json.loads(check_file(config["pool_manifest"]).read_bytes())
    if (
        receipt["pooled_sha256"] != config["pool"]["sha256"]
        or receipt["roster_sha256"] != config["reference_roster"]["sha256"]
    ):
        raise ValueError("Pool receipt does not bind the bundle and frozen roster")
    arms = receipt["arms"]
    with np.load(pooled, allow_pickle=False) as arrays:
        ids = arrays["slide_ids"].astype(str)
        splits = arrays["splits"].astype(str)
        records = arrays["records"].astype(str)
        folds = arrays["folds"]
        names = arrays["arm_ids"].astype(str)
        counts = arrays["counts"]
        means = arrays["means"]
    axes = [ids, splits, records, folds]
    if (
        any(arr.shape != ids.shape or arr.ndim != 1 for arr in axes)
        or len(set(ids)) != len(ids)
        or set(ids) != set(roster)
        or means.ndim != 3
        or means.shape[:2] != (len(names), len(ids))
        or counts.shape != means.shape[:2]
        or not np.issubdtype(counts.dtype, np.integer)
        or (counts < 0).any()
        or not np.array_equal(np.isfinite(means).all(axis=2), counts > 0)
        or not np.isnan(means[counts == 0]).all()
        or [a["arm_id"] for a in arms] != names.tolist()
        or len(set(names)) != len(names)
    ):
        raise ValueError("Malformed registered-mask bundle or roster")
    for slide, split, record, fold in zip(*axes, strict=True):
        expected = roster[slide]
        if (split, record, fold) != (
            expected["split"],
            expected["record_num"],
            expected["fold"],
        ):
            raise ValueError("Pool fold or membership differs from the original ledger")
    return ids, splits, records, folds, counts, means, arms


def point_estimates(target, score):
    correct = (target >= 0) == (score >= 0)
    strong = np.abs(target) >= 0.30
    return {
        **{
            key.removeprefix("val_"): value
            for key, value in validation_metrics(target, score).items()
        },
        "wrong_signs": int((~correct).sum()),
        "strong_wrong_signs": int((~correct & strong).sum()),
        "strong_false_lows": int((~correct & strong & (target > 0)).sum()),
        "strong_false_highs": int((~correct & strong & (target < 0)).sum()),
    }


def bootstrap_metrics(target, score, draws):
    errors = np.abs(target - score)
    return auc_draws(target >= 0, score, draws), np.array(
        [errors[draw].mean() for draw in draws]
    )


def paired_metrics(target, observed, controls, stat, boot, reference):
    candidate_auc, candidate_mae = boot
    control_auc = np.mean([control[0] for control in controls], axis=0)
    control_mae = np.mean([control[1] for control in controls], axis=0)
    delta_auc = candidate_auc - control_auc
    delta_mae = candidate_mae - control_mae
    row = {
        "delta_auroc": observed["auroc"] - np.mean([s["auroc"] for s in stat]),
        "delta_auroc_ci_low": float(np.quantile(delta_auc, 0.025)),
        "delta_auroc_ci_high": float(np.quantile(delta_auc, 0.975)),
        "delta_index_mae": observed["index_mae"]
        - np.mean([s["index_mae"] for s in stat]),
        "delta_index_mae_ci_low": float(np.quantile(delta_mae, 0.025)),
        "delta_index_mae_ci_high": float(np.quantile(delta_mae, 0.975)),
        "delta_strong_false_lows": observed["strong_false_lows"]
        - np.mean([s["strong_false_lows"] for s in stat]),
    }
    if reference is not None:
        new, old = ((score >= 0) == (target >= 0) for score in reference)
        row.update(
            corrected=int((new & ~old).sum()), introduced=int((old & ~new).sum())
        )
    else:
        row.update(corrected=None, introduced=None)
    return row


def run(config_path, output):
    if output.exists():
        raise FileExistsError(output)
    started = perf_counter()
    config = json.loads(config_path.read_bytes())
    roster = load_reference_roster(config)
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids, splits, records, folds, counts, means, arms = load_pool(config, roster)
    if any(
        mapping[slide].split != split
        or mapping[slide].record_num != record
        or mapping[slide].target is None
        for slide, split, record in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development target mapping differs from the original split")
    target = np.array([mapping[slide].target for slide in ids])
    family = np.array([canonical_family(record) for record in records])
    lookup = {row["arm_id"]: i for i, row in enumerate(arms)}
    pool = dict(zip(lookup, means, strict=True))
    reference = config.get("l2_reference")
    if reference is not None:
        pool["archived_l2_cm5"], _ = load_l2(
            reference, ids, records, target, splits, means.shape[-1]
        )

    metrics, comparisons, coverage = [], [], []
    protected_scores = {}
    heads = []
    for child in (a for a in arms if a["role"] == "child"):
        name = child["arm_id"]
        parent = child["parent_arm_id"]
        shuffles = [
            a["arm_id"]
            for a in arms
            if a["role"] == "random"
            and a["matched_child_arm_id"] == name
            and a["parent_arm_id"] == parent
        ]
        if len(shuffles) != 5 or any(
            not np.array_equal(counts[lookup[arm]], counts[lookup[name]])
            for arm in shuffles
        ):
            raise ValueError("A child lacks five equal-size same-parent controls")
        available = (counts[lookup[name]] > 0) & (counts[lookup[parent]] > 0)
        train = np.flatnonzero(available & (splits == "train"))
        val = np.flatnonzero(available & (splits == "val"))
        design = grouped_design(target, family, train, val, folds[train])
        assessments, full_train = design
        coverage.append(
            {
                "child": name,
                "parent": parent,
                "train_usable": len(train),
                "val_usable": len(val),
                "validation_training_rows_after_family_purge": len(full_train),
                "min_oof_training_rows_after_family_purge": min(
                    len(fit) for fit, _ in assessments
                ),
                "train_missing": int((~available & (splits == "train")).sum()),
                "val_missing": int((~available & (splits == "val")).sum()),
                "median_retained_fraction": float(
                    np.median(
                        counts[lookup[name], available]
                        / counts[lookup[parent], available]
                    )
                ),
            }
        )
        if len(np.unique(target[val] >= 0)) != 2:
            raise ValueError(f"{name} lacks two validation classes on covered bags")
        selected = [name, parent, *shuffles]
        if reference is not None and parent != "archived_l2_cm5":
            selected.append("archived_l2_cm5")
        with threadpool_limits(limits=4, user_api="blas"):
            fitted = {
                arm: grouped_scores(pool[arm].astype(float), target, train, val, design)
                for arm in selected
            }
        heads.extend(
            (name, arm, values[2], values[3]) for arm, values in fitted.items()
        )
        for scope, score_index, selection in (("train_oof", 0, train), ("val", 1, val)):
            yt = target[selection]
            draws = stratified_record_draws(yt >= 0, family[selection], DRAWS, SEED)
            scores = {arm: values[score_index] for arm, values in fitted.items()}
            stats = {arm: point_estimates(yt, scores[arm]) for arm in selected}
            boot = {arm: bootstrap_metrics(yt, scores[arm], draws) for arm in selected}
            metrics.extend(
                {"child_comparison": name, "scope": scope, "arm": arm, **stat}
                for arm, stat in stats.items()
            )
            pairs = [(parent, [parent]), ("mean_of_five_count_controls", shuffles)]
            if "archived_l2_cm5" in scores:
                pairs.append(("archived_l2_cm5", ["archived_l2_cm5"]))
            for label, comparators in pairs:
                ref_scores = (
                    [scores[name], scores[label]] if len(comparators) == 1 else None
                )
                comparisons.append(
                    {
                        "child": name,
                        "scope": scope,
                        "reference": label,
                        **paired_metrics(
                            yt,
                            stats[name],
                            [boot[a] for a in comparators],
                            [stats[a] for a in comparators],
                            boot[name],
                            ref_scores,
                        ),
                    }
                )
            protected_scores[(name, scope)] = (selection, scores)
        print(
            f"Completed matched fits on {len(train)} train and {len(val)} archived validation slides.",
            flush=True,
        )

    with TemporaryDirectory(prefix=".mask-pool-fit-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write_rows(stage / "metrics.csv", metrics)
        write_rows(stage / "contrasts.csv", comparisons)
        write_rows(stage / "coverage.csv", coverage)
        prediction_rows = [
            {
                "comparison": child,
                "scope": scope,
                "arm": arm,
                "slide_id": ids[i],
                "record_num": records[i],
                "prediction": float(score),
                "recorded_index": float(target[i]),
            }
            for (child, scope), (selection, scores) in protected_scores.items()
            for arm, predictions in scores.items()
            for i, score in zip(selection, predictions, strict=True)
        ]
        write_rows(stage / "predictions.private.csv", prediction_rows)
        comparison_ids, arm_ids, weights, intercepts = zip(*heads, strict=True)
        np.savez_compressed(
            stage / "ridge-heads.npz",
            comparison_ids=comparison_ids,
            arm_ids=arm_ids,
            weights=np.stack(weights),
            intercepts=intercepts,
        )
        write_json(
            stage / "manifest.json",
            {
                "alpha": ALPHA,
                "paired_bootstrap_draws": DRAWS,
                "config_sha256": file_digest(config_path),
                "input_pool_sha256": config["pool"]["sha256"],
                "elapsed_seconds": perf_counter() - started,
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output)
