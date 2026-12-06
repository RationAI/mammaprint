"""Compare cached tile variation with a matched nonlinear slide-mean branch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, file_digest
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import load_l2
from scripts.ml.run_l1_or_validation import load_cohorts
from scripts.ml.run_l2_cm5_assay_weighting import ALPHA, fit_weighted
from scripts.ml.run_l2_cm5_kernel_probe import evaluate
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family
from scripts.ml.run_l2_cm5_score_shape import verify_baseline


RAW, SQUARE, DISPERSION = ARMS = ("l2_cm5", "mean_and_mean_squares", "mean_and_tile_sd")
BRANCH_RATIO = 0.5


def load_dispersion(spec, slides, means, counts, width):
    path = Path(spec["path"])
    if file_digest(path) != spec["sha256"]:
        raise ValueError("The slide-statistics cache differs from its lock")
    table = pq.read_table(
        path, columns=["slide_id", "tile_count", "mean_raw", "std_raw"]
    )
    ids = table["slide_id"].to_pylist()
    if len(set(ids)) != len(ids) or set(ids) != set(slides):
        raise ValueError("The slide statistics and core rosters differ")
    by_id = dict(zip(ids, range(len(ids)), strict=True))
    table = table.take([by_id[s] for s in slides])
    cached = _matrix(table["mean_raw"].combine_chunks(), width)
    count = table["tile_count"].combine_chunks().to_numpy()
    error = np.abs(cached - means)
    if (
        not np.array_equal(count, counts)
        or not np.isfinite(cached).all()
        or (error > np.abs(np.spacing(cached))).any()
    ):
        raise ValueError(
            "Slide statistics do not reproduce the archived mean and count"
        )
    variation = _matrix(table["std_raw"].combine_chunks(), width).astype(np.float64)
    if not np.isfinite(variation).all() or (variation < 0).any():
        raise ValueError("Invalid tile variation in the slide-statistics cache")
    return variation, {
        "mean_rounding_entries": int(np.count_nonzero(error)),
        "max_mean_rounding_error": float(error.max()),
    }


def ridge(x, target, fit):
    fit_x = x[fit]
    return fit_weighted(fit_x, fit_x @ fit_x.T, target[fit], np.ones(len(fit)))


def fit_part(mean, variation, target, family, fit, assess):
    keep = ~np.isin(family[fit], family[assess])
    purged = int((~keep).sum())
    fit = fit[keep]
    center = mean[fit].mean(axis=0)
    energy = float(np.var(mean[fit], axis=0).sum())
    if energy <= 0 or len(set(target[fit] >= 0)) != 2:
        raise ValueError("Purged training partition has degenerate features or labels")
    extra = {SQUARE: (mean - center) ** 2, DISPERSION: variation}
    scales, scores, heads = {}, {}, {}
    for arm in ARMS:
        features = mean
        if arm in extra:
            data = extra[arm]
            data_energy = float(np.var(data[fit], axis=0).sum())
            if data_energy <= 0:
                raise ValueError(f"Degenerate branch {arm}")
            scales[arm] = BRANCH_RATIO * np.sqrt(energy / data_energy)
            features = np.column_stack((mean, scales[arm] * data))
        weight, intercept = ridge(features, target, fit)
        scores[arm] = features[assess] @ weight + intercept
        heads.update({arm + "_weight": weight, arm + "_intercept": intercept})
    heads.update({arm + "_scale": scale for arm, scale in scales.items()})
    heads["square_center"] = center
    return scores, heads, {"training_rows": len(fit), "purged_rows": purged, **scales}


def run(config_path, workers):
    start = perf_counter()
    cfg = json.loads(config_path.read_bytes())
    output = Path(cfg["output_root"])
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("Expected at least one worker")
    roster = load_reference_roster(cfg)
    if roster is None:
        raise ValueError("Expected the locked development roster")
    cohorts = load_cohorts(cfg, roster)
    fit, val = cohorts["train"], cohorts["val"]
    counts = [len(fit.slides), len(val.slides)]
    if counts != cfg["counts"]:
        raise ValueError("Unexpected split coverage")
    slides = np.asarray(fit.slides + val.slides)
    target, records = (
        np.concatenate((fit.target, val.target)),
        np.concatenate((fit.records, val.records)),
    )
    family = np.array([canonical_family(record) for record in records])
    splits = np.repeat(("train", "val"), counts)
    train, assess = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    fold_ids = np.array([roster[s]["fold"] for s in slides])
    folds = reference_training_folds(target[train], fold_ids[train], 5)
    width = cfg["embedding_width"]
    mean, count = load_l2(cfg["l2_cm5_cache"], slides, records, target, splits, width)
    variation, cache_parity = load_dispersion(
        cfg["slide_statistics"], slides, mean, count, width
    )
    scopes, purges = [], []
    oof = {arm: np.empty(len(train)) for arm in ARMS}
    with threadpool_limits(limits=workers, user_api="blas"):
        _, error = verify_baseline(
            cfg, {(): ridge(mean, target, train)}, mean, assess, val
        )
        for fold, (keep, out) in enumerate(folds, start=1):
            scores, _, purge = fit_part(
                mean, variation, target, family, train[keep], train[out]
            )
            for arm, values in scores.items():
                oof[arm][out] = values
            scopes.append(
                (f"train_fold_{fold}", target[train[out]], family[train[out]], scores)
            )
            purges.append({"scope": f"train_fold_{fold}", **purge})
        scores, heads, purge = fit_part(mean, variation, target, family, train, assess)
        purges.append({"scope": "archived_val", **purge})
    scopes.extend(
        (
            ("train_oof", target[train], family[train], oof),
            ("archived_val", target[assess], family[assess], scores),
        )
    )
    metrics, comparisons = evaluate(scopes, ARMS)
    predictions = [
        {
            "split": splits[j],
            "slide_id": slides[j],
            "record_num": records[j],
            "target": target[j],
            "fold": fold_ids[j],
            **{arm: values[i] for arm, values in pred.items()},
        }
        for rows, pred in ((train, oof), (assess, scores))
        for i, j in enumerate(rows)
    ]
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".l2-cm5-dispersion-", dir=output.parent) as stage:
        temp = Path(stage) / "result"
        temp.mkdir(mode=0o700)
        write_rows(temp / "metrics.csv", metrics)
        write_rows(temp / "comparisons.csv", comparisons)
        write_rows(temp / "folds.csv", purges)
        write_rows(temp / "predictions.private.csv", predictions)
        np.savez(temp / "heads.npz", **heads)
        manifest = {
            "scope": "accession_grouped_training_and_retrospective_validation",
            "config_sha256": file_digest(config_path),
            "train_slides": counts[0],
            "validation_slides": counts[1],
            "folds": len(folds),
            "cpu_threads": workers,
            "alpha": ALPHA,
            "branch_rms_ratio": BRANCH_RATIO,
            "unpurged_archived_validation_max_abs_error": error,
            "cache_parity": cache_parity,
            "elapsed_seconds": perf_counter() - start,
            "artifacts": {p.name: file_digest(p) for p in sorted(temp.iterdir())},
        }
        (temp / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        temp.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--workers", default=2, type=int)
    args = parser.parse_args()
    run(args.config, args.workers)


if __name__ == "__main__":
    main()
