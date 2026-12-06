"""Test whether existing L2 mask scores identify tile evidence beyond their coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import _matrix, digest, file_digest
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates, load_scores
from scripts.ml.run_l1_mask_pool_ridge import load_l2
from scripts.ml.run_l1_or_validation import load_cohorts, validation_bootstrap
from scripts.ml.run_l2_cm5_score_shape import fit_base_heads, verify_baseline


FOLDS = 5
BASE_ALPHA = 100.0
META_ALPHA = 10.0
SEEDS = (20261205, 20261206, 20261207)
BOOTSTRAP_REPLICATES = 2000
RAW = "l2_cm5"
CALIBRATED = "calibrated_mean"
COVERAGE = "mean_and_mask_scores"
EPITHELIAL = "epithelial_interaction"
CANCER = "cancer_interaction"
EPITHELIAL_SHUFFLES = tuple(f"shuffled_epithelial_{seed}" for seed in SEEDS)
CANCER_SHUFFLES = tuple(f"shuffled_cancer_{seed}" for seed in SEEDS)
INTERACTIONS = (EPITHELIAL, CANCER, *EPITHELIAL_SHUFFLES, *CANCER_SHUFFLES)


def moments(slide_id, xy, vectors, scores):
    mask_means = scores.mean(axis=0)
    centered = scores - mask_means
    canonical = np.lexsort((xy[:, 1], xy[:, 0]))
    shuffles = []
    for seed in SEEDS:
        value = hashlib.sha256(f"{slide_id}:{seed}".encode()).digest()[:16]
        rng = np.random.default_rng(int.from_bytes(value, "big"))
        shuffled = np.empty_like(centered)
        shuffled[canonical] = centered[rng.permutation(canonical)]
        shuffles.append(shuffled)
    weights = np.column_stack(
        (
            centered,
            *(shuffle[:, 0] for shuffle in shuffles),
            *(shuffle[:, 1] for shuffle in shuffles),
        )
    )
    covariances = weights.T @ vectors.astype(np.float64) / len(vectors)
    full_mean = vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
    return full_mean, mask_means, covariances.astype(np.float32)


def pool_slide(archive, scan, scratch, width, slide_id):
    table = archive.table(slide_id, scratch, ["x", "y", "embedding"])
    xy = coordinates(table, 112, slide_id)
    scores, problem = scan.align(slide_id, xy)
    if (
        len(xy) == 0
        or problem is not None
        or scores is None
        or not np.isfinite(scores).all()
        or ((scores < 0) | (scores > 1)).any()
    ):
        raise ValueError("An archived CM5 bag lacks exact mask-score alignment")
    vectors = _matrix(table["embedding"].combine_chunks(), width)
    full_mean, mask_means, covariances = moments(slide_id, xy, vectors, scores)
    return full_mean, mask_means, covariances, len(xy)


def pool_split(spec, cohort, scan, scratch, width, workers):
    archive = Archive.open(spec["uri"])
    if (
        digest(archive.files) != spec["inventory_sha256"]
        or set(cohort.slides) - archive.files.keys()
    ):
        raise ValueError("Archived CM5 inventory mismatch")
    pool_one = partial(pool_slide, archive, scan, scratch, width)
    result = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, pooled in enumerate(pool.map(pool_one, cohort.slides), start=1):
            result.append(pooled)
            if i % 100 == 0 or i == len(cohort.slides):
                print(f"Pooled {i}/{len(cohort.slides)} CM5 masks", flush=True)
    return result


def fold_key(fold_id, outer):
    if fold_id == 0:
        if outer:
            raise ValueError("Archived validation cannot enter outer-fold fitting")
        return ()
    if outer in (0, fold_id):
        return (fold_id,)
    return tuple(sorted((fold_id, outer)))


def project(features, mask_means, covariance, heads, fold_ids, indices, outer):
    projected = np.empty((len(indices), 1 + len(INTERACTIONS)))
    for j, i in enumerate(indices):
        weight, intercept = heads[fold_key(fold_ids[i], outer)]
        projected[j, 0] = features[i] @ weight + intercept
        projected[j, 1:] = covariance[i] @ weight
    return np.column_stack((projected[:, 0], mask_means[indices], projected[:, 1:]))


def fit_stage_two(
    features, mask_means, covariance, heads, target, fold_ids, fit, score, outer
):
    train = project(features, mask_means, covariance, heads, fold_ids, fit, outer)
    assess = project(features, mask_means, covariance, heads, fold_ids, score, outer)
    result = {RAW: assess[:, 0]}
    models = {}
    arms = {
        CALIBRATED: [0],
        COVERAGE: [0, 1, 2],
        **{name: [0, 1, 2, i] for i, name in enumerate(INTERACTIONS, start=3)},
    }
    for name, columns in arms.items():
        x = train[:, columns]
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale == 0] = 1
        weight, intercept = ridge_path((x - center) / scale, target[fit], (META_ALPHA,))
        result[name] = (assess[:, columns] - center) / scale @ weight[:, 0] + intercept[
            0
        ]
        models.update(
            {
                f"{name}_columns": columns,
                f"{name}_center": center,
                f"{name}_scale": scale,
                f"{name}_weights": weight[:, 0],
                f"{name}_intercept": intercept[0],
            }
        )
    return result, models


def evaluate(scopes):
    pairs = [
        (CALIBRATED, RAW),
        (COVERAGE, CALIBRATED),
        *[(arm, COVERAGE) for arm in INTERACTIONS],
        *[(EPITHELIAL, name) for name in (RAW, CANCER, *EPITHELIAL_SHUFFLES)],
        *[(CANCER, name) for name in (RAW, *CANCER_SHUFFLES)],
    ]
    metrics, comparisons = [], []
    for scope, target, records, scores in scopes:
        labels = target >= 0
        full = scope in {"train_oof", "archived_val"}
        if full:
            draws = stratified_record_draws(
                labels, records, BOOTSTRAP_REPLICATES, SEEDS[0]
            )
            weights = np.array(
                [np.bincount(draw, minlength=len(labels)) for draw in draws]
            )
            bootstrap = {
                arm: validation_bootstrap(target, values, weights, draws)
                for arm, values in scores.items()
            }
        by_arm = {
            arm: validation_metrics(target, values) for arm, values in scores.items()
        }
        metrics.extend(
            {"scope": scope, "arm": arm, **row} for arm, row in by_arm.items()
        )
        for candidate, reference in pairs:
            newer = (scores[candidate] >= 0) == labels
            older = (scores[reference] >= 0) == labels
            row = {
                "scope": scope,
                "candidate": candidate,
                "reference": reference,
                "corrected": int((newer & ~older).sum()),
                "introduced": int((~newer & older).sum()),
            }
            for name in ("auroc", "index_mae", "balanced_accuracy"):
                key = f"val_{name}"
                row[f"delta_{name}"] = by_arm[candidate][key] - by_arm[reference][key]
                interval = (
                    np.quantile(
                        bootstrap[candidate][name] - bootstrap[reference][name],
                        (0.025, 0.975),
                    )
                    if full
                    else (None, None)
                )
                row[f"delta_{name}_ci_low"], row[f"delta_{name}_ci_high"] = interval
            comparisons.append(row)
    return metrics, comparisons


def run(config_path: Path, scratch: Path, workers: int):
    started = perf_counter()
    config = json.loads(config_path.read_bytes())
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("At least one CPU worker is required")
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("Expected the locked development roster")
    cohorts = load_cohorts(config, roster)
    fit, val = cohorts["train"], cohorts["val"]
    counts = [len(fit.slides), len(val.slides)]
    if counts != config["counts"]:
        raise ValueError("Unexpected split coverage")
    width = config["embedding_width"]
    slides = np.asarray(fit.slides + val.slides)
    records = np.concatenate((fit.records, val.records))
    target = np.concatenate((fit.target, val.target))
    splits = np.repeat(("train", "val"), counts)
    train, assess = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    fold_ids = np.array([roster[s]["fold"] for s in slides])
    folds = reference_training_folds(target[train], fold_ids[train], FOLDS)
    features, tile_counts = load_l2(
        config["l2_cm5_cache"], slides, records, target, splits, width
    )
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    with threadpool_limits(limits=workers, user_api="blas"):
        heads = fit_base_heads(features, target, fold_ids)
        archived, archive_error = verify_baseline(config, heads, features, assess, val)
    scan = load_scores(config["scores"], set(slides), 2, 112, scratch)
    pooled = []
    with threadpool_limits(limits=1, user_api="blas"):
        for split, cohort in (("train", fit), ("val", val)):
            pooled.extend(
                pool_split(
                    config["l2_cm5"][split], cohort, scan, scratch, width, workers
                )
            )
    del scan
    observed, means, covariance, observed_count = (
        np.stack(group) for group in zip(*pooled, strict=True)
    )
    if not np.array_equal(observed, features) or not np.array_equal(
        observed_count, tile_counts
    ):
        raise ValueError(
            "Streamed CM5 inputs do not reproduce the archived mean and count"
        )
    del observed, observed_count, pooled
    scopes = []
    pooled_oof = {
        arm: np.empty(len(train)) for arm in (RAW, CALIBRATED, COVERAGE, *INTERACTIONS)
    }
    with threadpool_limits(limits=workers, user_api="blas"):
        for fold, (keep, out) in enumerate(folds, start=1):
            scores, _ = fit_stage_two(
                features,
                means,
                covariance,
                heads,
                target,
                fold_ids,
                train[keep],
                train[out],
                fold,
            )
            for name, values in scores.items():
                pooled_oof[name][out] = values
            scopes.append(
                (f"train_fold_{fold}", target[train[out]], records[train[out]], scores)
            )
        validation, meta = fit_stage_two(
            features, means, covariance, heads, target, fold_ids, train, assess, 0
        )
    np.testing.assert_allclose(validation[RAW], archived, atol=1e-10, rtol=0)
    validation[RAW] = archived
    scopes.extend(
        (
            ("train_oof", target[train], records[train], pooled_oof),
            ("archived_val", target[assess], records[assess], validation),
        )
    )
    metrics, comparisons = evaluate(scopes)
    pred = []
    for split, block, scores in (
        ("train", train, pooled_oof),
        ("val", assess, validation),
    ):
        pred.extend(
            {
                "split": split,
                "slide_id": slides[index],
                "record_num": records[index],
                "target": target[index],
                "fold": fold_ids[index],
                "mean_epithelium": means[index, 0],
                "mean_cancer": means[index, 1],
                **{arm: float(values[i]) for arm, values in scores.items()},
            }
            for i, index in enumerate(block)
        )
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".l2-cm5-interaction-", dir=output.parent) as stage:
        temp = Path(stage) / "result"
        temp.mkdir(mode=0o700)
        write_rows(temp / "metrics.csv", metrics)
        write_rows(temp / "comparisons.csv", comparisons)
        write_rows(temp / "predictions.private.csv", pred)
        weight, intercept = heads[()]
        np.savez(
            temp / "heads.npz", base_weights=weight, base_intercept=intercept, **meta
        )
        manifest = {
            "scope": "nested_training_and_retrospective_validation",
            "config_sha256": file_digest(config_path),
            "train_slides": counts[0],
            "validation_slides": counts[1],
            "base_alpha": BASE_ALPHA,
            "meta_alpha": META_ALPHA,
            "base_heads": len(heads),
            "folds": FOLDS,
            "shuffle_seeds": SEEDS,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "archived_validation_max_abs_error": archive_error,
            "elapsed_seconds": perf_counter() - started,
            "artifacts": {p.name: file_digest(p) for p in sorted(temp.iterdir())},
        }
        (temp / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        temp.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    run(args.config, args.scratch, args.workers)


if __name__ == "__main__":
    main()
