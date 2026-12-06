"""Fit the fixed magnitude-weighted numeric index ridge on development rows."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_magnification_mask_screen import (
    directional_signs,
    reference_training_folds,
    stratified_record_draws,
    validation_bootstrap,
    validation_metrics,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import load_l2
from scripts.ml.run_l2_cm5_assay_weighting import ALPHA, fit_weighted
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


LOCK_SHA = "efd59875e00006e979a1b3e4091333fd3452720ac11708495db62beea8a4e524"
ARMS = ("raw_ridge", "magnitude_weighted", "family_sign_sham")
TOL = 1e-10
STRONG = 0.30


def locked(path, digest):
    if file_digest(path) != digest:
        raise ValueError(f"Sealed input digest mismatch: {path.name}")
    return path


def load_inputs(args, lock):
    sha = lock["source_sha256"]
    manifest = json.loads(
        locked(args.e09 / "manifest.json", sha["e09_manifest"]).read_bytes()
    )
    prediction = args.e09 / "predictions.private.csv"
    if manifest["artifacts"][prediction.name] != sha["e09_development_predictions"]:
        raise ValueError(
            "The original E09 capsule points to a different prediction ledger"
        )
    roster = load_reference_roster(
        {
            "reference_roster": {
                "path": str(args.roster),
                "sha256": sha["development_roster"],
            }
        }
    )
    with locked(prediction, sha["e09_development_predictions"]).open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        rows = list(csv.DictReader(stream))
    slides = np.array([row["slide_id"] for row in rows])
    if len(rows) != len(roster) or set(slides) != set(roster):
        raise ValueError("Exact development slide membership changed")
    labels = np.array([float(row["target"]) for row in rows])
    records = np.array([row["record_num"] for row in rows])
    splits = np.array(
        [{"train_oof": "train", "archived_val": "val"}[row["scope"]] for row in rows]
    )
    folds = np.array([int(row["fold"]) for row in rows])
    family = np.array([canonical_family(record) for record in records])
    if not np.isfinite(labels).all():
        raise ValueError("The development-only target ledger has nonfinite values")
    for slide, split, record, fold in zip(slides, splits, records, folds, strict=True):
        entry = roster[slide]
        if (split, record, fold) != (
            entry["split"],
            entry["record_num"],
            entry["fold"],
        ):
            raise ValueError(
                "Original fold, accession or development partition changed"
            )
    with np.load(
        locked(args.e130_scores, sha["e130_purged_score_capsule"]), allow_pickle=False
    ) as capsule:
        for column, expected in (
            ("labels", labels),
            ("families", family),
            ("folds", folds),
        ):
            if not np.array_equal(capsule[column], expected):
                raise ValueError(
                    f"The E130 baseline capsule row order differs on {column}"
                )
        reference = capsule["scores"][:, 0]
    x, counts = load_l2(
        {"path": str(args.pool), "sha256": sha["l2_development_pool"]},
        slides,
        records,
        labels,
        splits,
        2560,
    )
    train, archive = (np.flatnonzero(splits == name) for name in ("train", "val"))
    if (
        len(train),
        len(archive),
        len(set(family[train])),
        len(set(family[archive])),
    ) != (1428, 304, 1413, 302):
        raise ValueError(
            "Original purged training/archived validation denominators changed"
        )
    return x, labels, family, folds, train, archive, reference, int(counts.min())


def magnitude_weights(target):
    weights = 1 + np.square(np.minimum(np.abs(target) / STRONG, 1))
    return weights / weights.mean()


def sham_weights(target, family, weights, seed):
    """Permute fitted family vectors within identical reference sign counts."""
    signs = target >= 0
    strata = defaultdict(list)
    for label in np.unique(family):
        rows = np.flatnonzero(family == label)
        ordered = rows[np.argsort(signs[rows], kind="stable")]
        strata[(len(rows), int(signs[rows].sum()))].append(ordered)
    shuffled = weights.copy()
    rng = np.random.default_rng(seed)
    for vectors in strata.values():
        for index, source in enumerate(rng.permutation(len(vectors))):
            shuffled[vectors[index]] = weights[vectors[source]]
    for subset in (signs, ~signs):
        if not np.array_equal(np.sort(weights[subset]), np.sort(shuffled[subset])):
            raise ValueError(
                "The fixed family sham changed the sign-specific weight distribution"
            )
    return shuffled


def weighted_primal(x, target, weights):
    mean = weights @ x / weights.sum()
    mean_target = float(weights @ target / weights.sum())
    centered = x - mean
    weighted_transpose = centered.T * weights
    system = weighted_transpose @ centered
    system.flat[:: len(system) + 1] += ALPHA
    coefficient = solve(
        system,
        weighted_transpose @ (target - mean_target),
        assume_a="pos",
        check_finite=False,
    )
    return coefficient, mean_target - mean @ coefficient


def fit_partition(x, target, family, gram, fit, held, seed):
    x_fit, y_fit = x[fit], target[fit]
    weights = magnitude_weights(y_fit)
    shuffled = sham_weights(y_fit, family[fit], weights, seed)
    fit_gram = gram[np.ix_(fit, fit)]
    heads = [
        fit_weighted(x_fit, fit_gram, y_fit, w)
        for w in (np.ones(len(fit)), weights, shuffled)
    ]
    other = weighted_primal(x_fit, y_fit, weights)
    delta = max(
        float(np.max(np.abs(a - b))) for a, b in zip(heads[1], other, strict=True)
    )
    if delta > TOL or abs(weights.mean() - 1) > TOL:
        raise ValueError(
            "Primal and dual weighted ridge or normalized penalty scale disagree"
        )

    # Prove that held edits leave both weight construction and the fitted head fixed.
    edit_x, edit_y = x.copy(), target.copy()
    edit_x[held] = -3 * edit_x[held] + 1
    edit_y[held] = -5 * edit_y[held] + 2
    replay_x, replay_y = edit_x[fit], edit_y[fit]
    alt = fit_weighted(replay_x, fit_gram, replay_y, magnitude_weights(replay_y))
    if not all(np.array_equal(a, b) for a, b in zip(heads[1], alt, strict=True)):
        raise ValueError(
            "Held outcome or embedding edit changed the weighted training head"
        )
    scores = np.column_stack([x[held] @ coef + offset for coef, offset in heads])
    return scores, {
        "fit_rows": len(fit),
        "assessed_rows": len(held),
        "primal_dual_max_abs": delta,
        "held_edit_exact_parity": True,
        "candidate_sham_changed_weight_rows": int(
            np.count_nonzero(weights != shuffled)
        ),
    }


def paired_results(target, families, scores, lock):
    signals = dict(zip(ARMS, scores.T, strict=True))
    draws = stratified_record_draws(
        target >= 0, families, 2000, lock["assessment"]["bootstrap_seed"]
    )
    multiplicities = np.array(
        [np.bincount(draw, minlength=len(target)) for draw in draws]
    )
    metrics, bootstrap = {}, {}
    strata = {
        "wrong_sign_rate": np.ones(len(target), dtype=bool),
        "strong_high_wrong_sign_rate": target >= STRONG,
        "strong_low_wrong_sign_rate": target <= -STRONG,
    }
    for arm, pred in signals.items():
        metrics[arm] = {
            k.removeprefix("val_"): v
            for k, v in validation_metrics(target, pred).items()
        }
        bootstrap[arm] = validation_bootstrap(target, pred, multiplicities, draws)
        misses = (target >= 0) != (pred >= 0)
        metrics[arm]["accuracy"] = float((~misses).mean())
        for name, mask in strata.items():
            counts = multiplicities[:, mask]
            bootstrap[arm][name] = (counts @ misses[mask]) / counts.sum(axis=1)
            metrics[arm][name] = float(misses[mask].mean())
        draw = draws[0]
        exact = validation_metrics(target[draw], pred[draw])
        for name in ("auroc", "balanced_accuracy", "index_mae"):
            if not np.isclose(
                exact[f"val_{name}"], bootstrap[arm][name][0], rtol=0, atol=TOL
            ):
                raise ValueError("Independent first paired draw did not reproduce")
    comparisons = {}
    for arm, baseline in (
        ("magnitude_weighted", "raw_ridge"),
        ("family_sign_sham", "raw_ridge"),
        ("magnitude_weighted", "family_sign_sham"),
    ):
        key = f"{arm}__vs__{baseline}"
        comparisons[key] = {
            "deltas": {
                name: {
                    "estimate": metrics[arm][name] - metrics[baseline][name],
                    "percentile_95": np.quantile(
                        bootstrap[arm][name] - bootstrap[baseline][name], (0.025, 0.975)
                    ).tolist(),
                }
                for name in ("auroc", "index_mae", "balanced_accuracy", *strata)
            },
            "signs": directional_signs(target, signals[baseline], signals[arm]),
        }
    return {
        "slides": len(target),
        "normalized_families": len(set(families)),
        "metrics": metrics,
        "comparisons": comparisons,
    }


def run(args, lock):
    if lock["alpha"] != ALPHA:
        raise ValueError("Original ridge penalty changed")
    x, y, family, fold_id, train, archive, reference, minimum_tiles = load_inputs(
        args, lock
    )
    folds = reference_training_folds(y[train], fold_id[train], 5)
    partitions = [(train[f], train[h]) for f, h in folds] + [(train, archive)]
    scores = np.full((len(y), len(ARMS)), np.nan)
    audit = []
    with threadpool_limits(limits=2, user_api="blas"):
        gram = x @ x.T
        for index, (original, held) in enumerate(partitions):
            fit = purged_indices(family, original, held)
            purged = len(original) - len(fit)
            if purged != lock["splits"]["purged_training_rows_by_fit"][index] or set(
                family[fit]
            ) & set(family[held]):
                raise ValueError(
                    "Existing grouped fit/assessment allocation did not reproduce"
                )
            seed = lock["descriptive_control"]["seed"]
            scores[held], details = fit_partition(x, y, family, gram, fit, held, seed)
            audit.append(
                {
                    "scope": f"fold_{index + 1}" if index < 5 else "archive",
                    "purged": purged,
                }
                | details
            )
        parity = {
            scope: float(np.max(np.abs(scores[rows, 0] - reference[rows])))
            for scope, rows in (("train_oof", train), ("archived_validation", archive))
        }
        if not np.isfinite(scores).all() or max(parity.values()) > TOL:
            raise ValueError(
                "The unweighted head did not reproduce the sealed E130 row scores"
            )
        summaries = {
            scope: paired_results(y[rows], family[rows], scores[rows], lock)
            for scope, rows in (("train_oof", train), ("archived_validation", archive))
        }
    return {
        "experiment": "E410",
        "protocol_sha256": LOCK_SHA,
        "worker_sha256": file_digest(Path(__file__)),
        "source_sha256": lock["source_sha256"],
        "minimum_original_cm5_tiles_per_slide": minimum_tiles,
        "original_unweighted_e130_score_replay_max_abs": parity,
        "partitions": audit,
        "results": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "e09", "roster", "pool", "e130-scores", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    lock = json.loads(locked(args.protocol, LOCK_SHA).read_bytes())
    if args.output.exists():
        raise FileExistsError(args.output)
    result = run(args, lock)
    with args.output.open("x") as stream:
        stream.write(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
