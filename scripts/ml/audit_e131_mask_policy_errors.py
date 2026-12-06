"""Measure retrospective error complementarity among fixed archived L2 mask pools."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.magnification_mask_policies import policies
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family


LOCK_SHA = "48a2c403aef2bc31df75b8551dd1b8865085c2c1e277047626a7ad93e0c1f4f2"
NEAR = 0.10
STRONG = 0.30
FAMILY_ALPHA = 100.0
TOL = 1e-10
COMPARISONS = ("historical_groups", "fixed_alpha_family_safe")
E08_ARMS = (
    "L2 CM5",
    "L1 OR",
    "L2 + pooled L1 OR",
    "E01 soft support refit",
    "E03 shape",
    "E05 DV200",
    "E06 Huber .20",
)


def checked(path, expected):
    if path.is_symlink() or file_digest(path) != expected:
        raise ValueError(f"Pinned E131 input differs: {path.name}")
    return path


def json_lock(path, digest):
    return json.loads(checked(path, digest).read_bytes())


def csv_rows(path, digest):
    with checked(path, digest).open(newline="") as handle:
        return list(csv.DictReader(handle))


def unique(rows, key):
    rows = list(rows)
    result = {key(row): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Pinned roster or metrics contain a duplicated key")
    return result


def load_cohort(args, plan, config, manifest):
    pins = plan["input_sha256"]
    fit = args.fit
    roster = unique(
        csv_rows(fit / "roster.csv", pins["roster"]), lambda r: r["slide_id"]
    )
    pool = checked(args.pooled, pins["l2_pool"])
    with np.load(pool, allow_pickle=False) as data:
        in_pool = data["slide_ids"].astype(str)
        splits = data["splits"].astype(str)
        if Counter(splits) != {
            "train": plan["cohort"]["train"],
            "val": plan["cohort"]["archived_val"],
        }:
            raise ValueError("Only the full frozen development roster is allowed")
        if len(set(in_pool)) != len(in_pool) or set(in_pool) != set(roster):
            raise ValueError(
                "Frozen registry and row-pool manifest do not cover the same slides"
            )
        order = np.argsort(in_pool)
        slides = in_pool[order]
        records = data["records"].astype(str)[order]
        splits = splits[order]
        labels = data["indices"].astype(float)[order]
        if not np.isfinite(labels).all() or not np.array_equal(
            data["labels"][order], labels >= 0
        ):
            raise ValueError(
                "Reference index sign matches neither frozen labels nor valid targets"
            )
        ids = data["policy_ids"].astype(str)
        features, counts = data["features"], data["counts"]
    expected_ids = [p["id"] for p in policies(config["levels"]["2"].get("searches"))]
    if (
        ids.tolist() != expected_ids
        or features.shape != (14, len(slides), config["embedding_width"])
        or features.dtype != np.float32
        or not np.isfinite(features).all()
        or counts.shape != features.shape[:2]
        or counts.dtype.kind not in "ui"
        or (counts < 0).any()
        or (counts[:2] <= 0).any()
        or (counts[2:] > counts[0]).any()
        or any(
            not np.array_equal(features[i, counts[i] == 0], features[0, counts[i] == 0])
            for i in range(2, len(ids))
        )
    ):
        raise ValueError(
            "The historical L2 pool or empty-mask fallback contract differs"
        )
    folds = np.array([int(roster[slide]["fold"]) for slide in slides])
    for slide, rec, split in zip(slides, records, splits, strict=True):
        row = roster[slide]
        if row["split"] != split or row["record_num"] != rec:
            raise ValueError("Index records and fixed assessment groups did not align")
    if set(folds[splits == "train"]) != {1, 2, 3, 4, 5} or not np.all(
        folds[splits == "val"] == 0
    ):
        raise ValueError("Assessment folds are outside the historical development plan")
    if len(set(zip(records, folds, strict=True))) != len(set(records)):
        raise ValueError(
            "An original record spans folds or model-fitting/assessment boundaries"
        )
    if (
        manifest["inputs"]["l2"]["available"] != len(slides)
        or manifest["inputs"]["l2"]["excluded_for_common_roster"] != 0
    ):
        raise ValueError("Archived fitter did not use this full pool")
    return slides, records, splits, labels, folds, ids, order, features, counts


def contexts(splits, folds, families):
    grouped, purged, removed = {}, {}, {}
    train = np.flatnonzero(splits == "train")
    for fold in (1, 2, 3, 4, 5, 0):
        hold = np.flatnonzero(folds == fold)
        fit = train[folds[train] != fold]
        allowed = fit[~np.isin(families[fit], families[hold])]
        if (
            len(allowed) == 0
            or np.intersect1d(fit, hold).size
            or np.isin(families[allowed], families[hold]).any()
        ):
            raise ValueError(
                "A predicted row or its family leaked into a fitting context"
            )
        grouped[fold], purged[fold] = (fit, hold), (allowed, hold)
        removed["archived_val" if fold == 0 else f"train_fold_{fold}"] = len(fit) - len(
            allowed
        )
    return grouped, purged, removed


def ridge_predictions(gram, labels, fit, hold, alpha):
    # Center using fitting rows before solving the dual form of the original unscaled ridge.
    train = gram[np.ix_(fit, fit)]
    cross = gram[np.ix_(hold, fit)]
    mean = train.mean(axis=0)
    grand = mean.mean()
    train -= mean + mean[:, None] - grand
    cross -= mean + cross.mean(axis=1, keepdims=True) - grand
    train.flat[:: len(train) + 1] += alpha
    y = labels[fit]
    intercept = y.mean()
    dual = cho_solve(
        cho_factor(train, lower=True, check_finite=False),
        y - intercept,
        check_finite=False,
    )
    return cross @ dual + intercept


def choose_alpha(locked_training, ranking, policy, alphas):
    means = {
        alpha: float(
            np.mean(
                [
                    float(locked_training[(policy, fold, alpha)]["auroc"])
                    for fold in (1, 2, 3, 4, 5)
                ]
            )
        )
        for alpha in alphas
    }
    expected = max(alphas, key=lambda alpha: (means[alpha], alpha))
    if (
        float(ranking[policy]["alpha"]) != expected
        or abs(float(ranking[policy]["train_cv_auroc"]) - means[expected]) > TOL
    ):
        raise ValueError("Published alpha is not the historical training-only choice")
    return expected


def reproduce_e08(args, plan, slides, records, labels, baseline, val):
    pins = plan["input_sha256"]
    old = unique(
        csv_rows(args.persistent_private, pins["prior_persistent_private"]),
        lambda r: r["slide_id"],
    )
    published = json_lock(args.persistent_public, pins["prior_persistent_public"])
    if set(old) != set(slides[val]) or published["source_model_count"] != len(E08_ARMS):
        raise ValueError("Prior error recurrence is not on the same archived cohort")
    rows = [old[slide] for slide in slides[val]]
    if any(
        row["record_num"] != record
        for row, record in zip(rows, records[val], strict=True)
    ):
        raise ValueError("Prior error records do not match the fixed roster")
    prior_y = np.array([float(row["target"]) for row in rows])
    scores = np.array([[float(row[head]) for head in E08_ARMS] for row in rows])
    e08_baseline_diff = float(np.abs(scores[:, 0] - baseline[val]).max())
    misses = (scores >= 0) != (prior_y >= 0)[:, None]
    if (
        not np.allclose(prior_y, labels[val], atol=TOL, rtol=0)
        or e08_baseline_diff > TOL
    ):
        raise ValueError("The historical CM5 reference does not match the E08 prior")
    recorded_wrong = np.array([int(row["wrong_model_count"]) for row in rows])
    if not np.array_equal(misses.sum(axis=1), recorded_wrong):
        raise ValueError("Prior error recurrence was not independently recovered")
    persistent = misses.all(axis=1)
    named = {
        "all": np.ones(len(val), dtype=bool),
        "strong_A": prior_y >= STRONG,
        "strong_B": prior_y <= -STRONG,
        "near_zero": np.abs(prior_y) < NEAR,
    }
    for name, mask in named.items():
        if (
            published[name]["all_7_wrong"] != int((mask & persistent).sum())
            or published[name]["reference_wrong"] != int((mask & misses[:, 0]).sum())
            or published[name]["total"] != int(mask.sum())
        ):
            raise ValueError("Public E08 cohort and error counts do not reproduce")
    return persistent, e08_baseline_diff


def group_report(y, predictions, arms):
    if len(y) == 0:
        return {"rows": 0}
    wrong = (predictions >= 0) != (y >= 0)[:, None]
    base = wrong[:, 0]
    any_rescue = base & (~wrong[:, 1:]).any(axis=1)
    residuals = np.abs(predictions - y[:, None])
    branch = {}
    for index, name in enumerate(arms):
        errors = wrong[:, index]
        branch[name] = {
            "wrong": int(errors.sum()),
            "corrected_vs_cm5": int((base & ~errors).sum()),
            "introduced_vs_cm5": int((~base & errors).sum()),
            "index_mae": float(residuals[:, index].mean()),
        }
        if np.unique(y >= 0).size == 2:
            branch[name]["auroc"] = float(roc_auc_score(y >= 0, predictions[:, index]))
    return {
        "rows": len(y),
        "cm5_wrong": int(base.sum()),
        "oracle_rescued_cm5_misses": int(any_rescue.sum()),
        "wrong_on_every_policy": int(wrong.all(axis=1).sum()),
        "minimum_fixed_arm_wrong": int(wrong.sum(axis=0).min()),
        "best_per_row_outcome_informed_index_mae": float(residuals.min(axis=1).mean()),
        "oracle_rescues_shared_by_multiple_alternatives": int(
            (base & ((~wrong[:, 1:]).sum(axis=1) >= 2)).sum()
        ),
        "arms": branch,
    }


def stability(subset, labels, prediction, families):
    reports = []
    for family in set(families[subset]):
        use = subset & (families != family)
        if use.any():
            wrong = (prediction[use] >= 0) != (labels[use] >= 0)[:, None]
            recover = wrong[:, 0] & (~wrong[:, 1:]).any(axis=1)
            reports.append((int(recover.sum()), int(use.sum())))
    return {
        "leave_one_family_out_replicates": len(reports),
        "rescued_count_min_max": [
            min(i for i, _ in reports),
            max(i for i, _ in reports),
        ]
        if reports
        else None,
        "rescued_fraction_min_max": [
            min(i / n for i, n in reports),
            max(i / n for i, n in reports),
        ]
        if reports
        else None,
    }


def run(args):
    plan = json_lock(args.lock, LOCK_SHA)
    pins = plan["input_sha256"]
    arms = plan["policy_ids"]
    if len(set(arms)) != len(arms) or arms[0] != "cm5":
        raise ValueError("The CM5 and deterministic policy universe changed")
    config = json_lock(args.original_config, pins["source_config"])
    manifest = json_lock(args.fit / "manifest.json", pins["source_fit_manifest"])
    if (
        manifest["inputs"]["l2"]["pooled_sha256"] != pins["l2_pool"]
        or manifest["config_sha256"] != pins["source_config"]
        or any(
            manifest["artifacts"][name] != pins[key]
            for name, key in (
                ("roster.csv", "roster"),
                ("ranking.csv", "original_ranking"),
                ("training_cv.csv", "training_cv"),
                ("validation_predictions.csv", "archived_predictions"),
            )
        )
    ):
        raise ValueError(
            "Original fit manifest does not bind the exact current replay assets"
        )
    slides, records, splits, labels, folds, ids, order, means, counts = load_cohort(
        args, plan, config, manifest
    )
    families = np.array([canonical_family(value) for value in records])
    historical, family_safe, purges = contexts(splits, folds, families)
    val = historical[0][1]
    historical_cv = unique(
        (
            r
            for r in csv_rows(args.fit / "training_cv.csv", pins["training_cv"])
            if r["level"] == "2" and r["policy"] in arms
        ),
        lambda r: (r["policy"], int(r["fold"]), float(r["alpha"])),
    )
    ranking = unique(
        (
            r
            for r in csv_rows(args.fit / "ranking.csv", pins["original_ranking"])
            if r["level"] == "2" and r["policy"] in arms
        ),
        lambda r: r["policy"],
    )
    archive = unique(
        (
            r
            for r in csv_rows(
                args.fit / "validation_predictions.csv", pins["archived_predictions"]
            )
            if r["level"] == "2" and r["policy"] in arms
        ),
        lambda r: (r["policy"], r["slide_id"]),
    )
    alphas = config["fit"]["alphas"]
    if len(archive) != len(val) * len(arms) or len(historical_cv) != 5 * len(
        arms
    ) * len(alphas):
        raise ValueError(
            "Archived publication lacks one or more exact paired assessment rows"
        )
    panels = {name: np.full((len(slides), len(arms)), np.nan) for name in COMPARISONS}
    active = np.empty((len(slides), len(arms)), dtype=bool)
    parity = {}
    for j, arm in enumerate(arms):
        col = np.flatnonzero(ids == arm).item()
        x = means[col, order].astype(float)
        n = counts[col, order]
        active[:, j] = n > 0
        gram = x @ x.T
        alpha = choose_alpha(historical_cv, ranking, arm, alphas)
        parity[arm] = {
            "historical_training_selected_alpha": alpha,
            "maximum_fold_auc_abs_error": 0.0,
            "maximum_fold_mae_abs_error": 0.0,
        }
        for fold, (fit, hold) in historical.items():
            pred = ridge_predictions(gram, labels, fit, hold, alpha)
            panels["historical_groups"][hold, j] = pred
            if fold:
                reference = historical_cv[(arm, fold, alpha)]
                auc_error = abs(
                    float(roc_auc_score(labels[hold] >= 0, pred))
                    - float(reference["auroc"])
                )
                mae_error = abs(
                    float(np.abs(labels[hold] - pred).mean())
                    - float(reference["index_mae"])
                )
                parity[arm]["maximum_fold_auc_abs_error"] = max(
                    parity[arm]["maximum_fold_auc_abs_error"], auc_error
                )
                parity[arm]["maximum_fold_mae_abs_error"] = max(
                    parity[arm]["maximum_fold_mae_abs_error"], mae_error
                )
                if max(auc_error, mae_error) > TOL:
                    raise ValueError(
                        "Original grouped training score does not reproduce"
                    )
        for fold, (fit, hold) in family_safe.items():
            old_fit, _ = historical[fold]
            panels["fixed_alpha_family_safe"][hold, j] = (
                panels["historical_groups"][hold, j]
                if alpha == FAMILY_ALPHA and np.array_equal(fit, old_fit)
                else ridge_predictions(gram, labels, fit, hold, FAMILY_ALPHA)
            )
        reference = [archive[(arm, slides[row])] for row in val]
        if any(
            rec["record_num"] != records[row]
            or float(rec["target"]) != labels[row]
            or int(rec["selected_tiles"]) != n[row]
            for row, rec in zip(val, reference, strict=True)
        ):
            raise ValueError(
                "Historical archive targets, grouped IDs or tile counts differ"
            )
        original = np.array([float(row["predicted_index"]) for row in reference])
        delta = float(np.abs(original - panels["historical_groups"][val, j]).max())
        if delta > TOL:
            raise ValueError("Exact archived predictions did not reproduce")
        # Preserve archival score bytes after proving parity, including a potential exact zero sign.
        panels["historical_groups"][val, j] = original
        parity[arm]["maximum_archived_prediction_abs_error"] = delta
    if any(not np.isfinite(scores).all() for scores in panels.values()):
        raise ValueError("A fitted policy failed to cover the common fixed rows")

    prior, e08_diff = reproduce_e08(
        args, plan, slides, records, labels, panels["historical_groups"][:, 0], val
    )
    source_flags = np.zeros(len(slides), dtype=bool)
    source_flags[val] = prior
    comparisons = {}
    base_set = {
        "all": np.ones(len(slides), dtype=bool),
        "strong_positive": labels >= STRONG,
        "strong_negative": labels <= -STRONG,
        "near_zero": np.abs(labels) < NEAR,
        "all_selected_masks_nonempty": active.all(axis=1),
    }
    e08_set = {
        "e08_persistent_all": source_flags,
        "e08_persistent_strong_positive": source_flags & base_set["strong_positive"],
        "e08_persistent_strong_negative": source_flags & base_set["strong_negative"],
    }
    for name, predictions in panels.items():
        comparisons[name] = {}
        for split, scopes in (("train", base_set), ("val", base_set | e08_set)):
            same = splits == split
            comparisons[name][split] = {
                label: group_report(
                    labels[same & subset], predictions[same & subset], arms
                )
                for label, subset in scopes.items()
            }
            comparisons[name][split]["empty_mask_fallback_rows"] = {
                arm: int((same & ~active[:, i]).sum()) for i, arm in enumerate(arms)
            }
        comparisons[name]["training_folds"] = {
            int(fold): group_report(
                labels[folds == fold], predictions[folds == fold], arms
            )
            for fold in (1, 2, 3, 4, 5)
        }
        comparisons[name]["prior_persistent_family_stability"] = {
            label: stability(e08_set[label], labels, predictions, families)
            for label in (
                "e08_persistent_strong_positive",
                "e08_persistent_strong_negative",
            )
        }
    result = {
        "experiment": "E131",
        "lock_sha256": LOCK_SHA,
        "fixed_arm_order": arms,
        "historical_input_parity": parity,
        "e08_prior_baseline_max_abs_error": e08_diff,
        "fixed_alpha_family_side_purges": purges,
        "train_rows": int((splits == "train").sum()),
        "archived_rows": len(val),
        "test_rows_opened": 0,
        "comparisons": comparisons,
    }
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")
    np.savez(
        args.private_result.open("xb"),
        slide_ids=slides[val],
        records=records[val],
        labels=labels[val],
        policy_ids=np.asarray(arms),
        prior_persistent=prior,
        historical_groups=panels["historical_groups"][val],
        fixed_alpha_family_safe=panels["fixed_alpha_family_safe"][val],
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "fit",
        "pooled",
        "original-config",
        "persistent-private",
        "persistent-public",
        "output",
        "private-result",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.private_result.parent.stat().st_mode & 0o077
        or args.output.exists()
        or args.private_result.exists()
    ):
        parser.error(
            "Require new output paths and an owner-only private result directory"
        )
    with threadpool_limits(limits=2):
        run(args)


if __name__ == "__main__":
    main()
