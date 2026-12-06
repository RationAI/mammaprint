"""Screen a MuTILs student epithelial contrast in the intact L2 CM5 core."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, digest, file_digest
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates, load_scores
from scripts.ml.run_l1_mask_pool_ridge import check_file, load_l2
from scripts.ml.run_l1_or_validation import load_cohorts, validation_bootstrap
from scripts.ml.run_l2_cm5_assay_weighting import ALPHA, fit_weighted
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family, publish
from scripts.ml.run_l2_cm5_score_shape import verify_baseline


FOLDS = 5
STRIDE = 112
RAW = "l2_cm5"
STUDENT = "mutils_student"
OLD = "existing_epi"
RERANK = "existing_epi_reranked"
BRANCH_RATIO = 0.5
WEIGHT_FLOOR = 0.25
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261205
DEFAULT_SEEDS = (20261205, 20261206, 20261207)


@dataclass(frozen=True)
class Pool:
    current: np.ndarray
    contrasts: np.ndarray
    coverage: list[dict]


def load_pupils(spec, width):
    with np.load(check_file(spec), allow_pickle=False) as bundle:
        folds, weights, intercepts = (
            bundle[key] for key in ("folds", "weights", "intercepts")
        )
    if (
        folds.dtype.kind not in "iu"
        or not np.array_equal(folds, np.arange(FOLDS + 1))
        or weights.dtype != np.float32
        or weights.shape != (FOLDS + 1, width)
        or intercepts.shape != (FOLDS + 1,)
        or intercepts.dtype.kind != "f"
        or not np.isfinite(weights).all()
        or not np.isfinite(intercepts).all()
    ):
        raise ValueError("Invalid locked pupil head bundle")
    return weights, intercepts.astype(np.float64)


def coordinates_seed(slide, seed):
    data = hashlib.sha256(f"{seed}:{slide}".encode()).digest()[:16]
    return np.random.default_rng(int.from_bytes(data, "big"))


def tile_weights(slide, xy, current, pupil_scores, seeds):
    """Share one registration-derived ordering across all fold-specific controls."""
    canonical = np.lexsort((xy[:, 1], xy[:, 0]))
    old_rank = np.lexsort((xy[:, 1], xy[:, 0], current))
    shuffled_orders = [
        canonical[coordinates_seed(slide, seed).permutation(len(xy))] for seed in seeds
    ]
    student = WEIGHT_FLOOR + (1 - WEIGHT_FLOOR) * np.clip(pupil_scores, 0, 1)
    weights = np.empty((len(xy), student.shape[1], 2 + len(seeds)))
    weights[:, :, 0] = student
    weights[old_rank, :, 1] = np.sort(student, axis=0)
    for arm, order in enumerate(shuffled_orders, start=2):
        weights[canonical, :, arm] = student[order]
    old_weights = WEIGHT_FLOOR + (1 - WEIGHT_FLOOR) * current
    return old_weights, weights


def pool_moments(slide, xy, vectors, epi, pupils, intercepts, seeds):
    """Compute each weighted mean minus the intact mean on exact archived tiles."""
    vectors = vectors.astype(np.float64, copy=False)
    mean = vectors.mean(axis=0).astype(np.float32)
    pupil_scores = vectors @ pupils.T + intercepts
    current, pupil_weights = tile_weights(slide, xy, epi, pupil_scores, seeds)
    weights = np.column_stack((current, pupil_weights.reshape(len(xy), -1)))
    sums = weights.sum(axis=0)
    centered = weights - sums / len(xy)
    contrasts = ((centered.T @ vectors) / sums[:, None]).astype(np.float32)
    return (
        mean,
        contrasts[0],
        contrasts[1:].reshape(*pupil_weights.shape[1:], vectors.shape[1]),
        sums / len(xy),
        np.std(weights, axis=0),
    )


def pool_slide(archive, scan, scratch, pupils, intercepts, seeds, item):
    number, slide = item
    try:
        table = archive.table(slide, scratch, ["x", "y", "embedding"])
        xy = coordinates(table, STRIDE, "archived L2 CM5 bag")
        if not len(xy):
            raise ValueError("Empty archived L2 CM5 bag")
        score, problem = scan.align(slide, xy)
        if problem is not None or score is None:
            raise ValueError("Exact mask coordinates are unavailable")
        epi = score[:, 0]
        if not np.isfinite(epi).all() or ((epi < 0) | (epi > 1)).any():
            raise ValueError("Epithelial mask is outside its expected range")
        vectors = _matrix(table["embedding"].combine_chunks(), pupils.shape[1])
        return len(xy), pool_moments(slide, xy, vectors, epi, pupils, intercepts, seeds)
    except Exception as exc:
        raise RuntimeError(
            f"L2 CM5 bag {number + 1} could not be pooled ({type(exc).__name__})"
        ) from None


def pool_split(
    spec, slides, mean, count, scan, scratch, pupil_ids, pupils, bias, seeds, workers
):
    archive = Archive.open(spec["uri"])
    if (
        digest(archive.files) != spec["inventory_sha256"]
        or set(slides) - archive.files.keys()
    ):
        raise ValueError("Archived L2 CM5 inventory mismatch")
    pupil_arms = 2 + len(seeds)
    width = mean.shape[1]
    current = np.empty((len(slides), width), dtype=np.float32)
    contrasts = np.empty(
        (len(slides), len(pupil_ids), pupil_arms, width), dtype=np.float32
    )
    coverage = []
    pool_one = partial(
        pool_slide,
        archive,
        scan,
        scratch,
        pupils[pupil_ids].astype(np.float64),
        bias[pupil_ids],
        seeds,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (n, pooled) in enumerate(pool.map(pool_one, enumerate(slides))):
            observed, current[i], contrasts[i], average, spread = pooled
            if n != count[i] or not np.array_equal(observed, mean[i]):
                raise ValueError(f"Archived L2 mean/count mismatch at bag {i + 1}")
            row = {
                "slide_id": slides[i],
                "tiles": n,
                "aligned_epi_tiles": n,
                "old_epi_mean_weight": average[0],
                "old_epi_weight_sd": spread[0],
            }
            for j, fold in enumerate(pupil_ids):
                position = 1 + j * pupil_arms
                row[f"pupil_{fold}_mean_weight"] = average[position]
                row[f"pupil_{fold}_weight_sd"] = spread[position]
            coverage.append(row)
            if (i + 1) % 100 == 0 or i + 1 == len(slides):
                print(f"Pooled {i + 1}/{len(slides)} intact CM5 bags", flush=True)
    return Pool(current, contrasts, coverage)


def ridge(x, y):
    return fit_weighted(x, x @ x.T, y, np.ones(len(y)))


def fit_part(mean, contrast_by_arm, target, family, fit, assess):
    keep = ~np.isin(family[fit], family[assess])
    purged = int((~keep).sum())
    fit = fit[keep]
    train_mean = mean[fit]
    mean_energy = float(np.var(train_mean, axis=0).sum())
    if mean_energy <= 0 or len(set(target[fit] >= 0)) != 2:
        raise ValueError("Purged training partition has degenerate features or labels")
    weight, intercept = ridge(train_mean, target[fit])
    predictions = {RAW: mean[assess] @ weight + intercept}
    heads = {f"{RAW}_weight": weight, f"{RAW}_intercept": intercept}
    scales = {}
    for arm, contrasts in contrast_by_arm.items():
        extra_train = contrasts[fit].astype(np.float64)
        extra_energy = float(np.var(extra_train, axis=0).sum())
        if extra_energy <= 0:
            raise ValueError(f"Degenerate training contrast in {arm}")
        scale = BRANCH_RATIO * np.sqrt(mean_energy / extra_energy)
        design = np.column_stack((train_mean, scale * extra_train))
        weight, intercept = ridge(design, target[fit])
        extra_assess = contrasts[assess].astype(np.float64)
        assessment = np.column_stack((mean[assess], scale * extra_assess))
        predictions[arm] = assessment @ weight + intercept
        heads.update(
            {
                f"{arm}_weight": weight,
                f"{arm}_intercept": intercept,
                f"{arm}_scale": scale,
            }
        )
        scales[arm] = scale
    return (
        predictions,
        heads,
        {
            "training_rows": len(fit),
            "purged_rows": purged,
            **scales,
        },
    )


def contrast_arms(current, pupil, shuffled):
    names = (STUDENT, RERANK, *shuffled)
    return {OLD: current, **{name: pupil[:, i] for i, name in enumerate(names)}}


def evaluate(scopes, shuffled):
    pairs = [(STUDENT, RAW), (STUDENT, RERANK), (STUDENT, OLD)]
    pairs.extend((STUDENT, arm) for arm in shuffled)
    pairs.extend((arm, RAW) for arm in (OLD, RERANK, *shuffled))
    metrics, comparisons = [], []
    for scope, target, records, scores in scopes:
        by_arm = {
            arm: validation_metrics(target, values) for arm, values in scores.items()
        }
        metrics.extend(
            {"scope": scope, "arm": arm, **row} for arm, row in by_arm.items()
        )
        labels = target >= 0
        full = scope in {"train_oof", "archived_val"}
        if full:
            draws = stratified_record_draws(
                labels, records, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
            )
            counts = np.array(
                [np.bincount(draw, minlength=len(labels)) for draw in draws]
            )
            bootstrap = {
                arm: validation_bootstrap(target, values, counts, draws)
                for arm, values in scores.items()
            }
        for candidate, reference in pairs:
            new = (scores[candidate] >= 0) == labels
            old = (scores[reference] >= 0) == labels
            row = {
                "scope": scope,
                "candidate": candidate,
                "reference": reference,
                "corrected": int((new & ~old).sum()),
                "introduced": int((~new & old).sum()),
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


def run(config_path, scratch, workers):
    started = perf_counter()
    config = json.loads(config_path.read_bytes())
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= workers <= 4:
        raise ValueError("Use one to four CPU workers")
    seeds = tuple(config.get("random_seeds", DEFAULT_SEEDS))
    if (
        len(seeds) != 3
        or len(set(seeds)) != 3
        or any(type(s) is not int for s in seeds)
    ):
        raise ValueError("Expected three distinct integer control seeds")
    shuffled = tuple(f"student_shuffled_{seed}" for seed in seeds)
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("Expected the locked development roster")
    cohorts = load_cohorts(config, roster)
    train, val = cohorts["train"], cohorts["val"]
    counts = [len(train.slides), len(val.slides)]
    if counts != config["counts"]:
        raise ValueError("Unexpected development cohort sizes")
    slides = np.asarray(train.slides + val.slides)
    records = np.concatenate((train.records, val.records))
    target = np.concatenate((train.target, val.target))
    family = np.array([canonical_family(record) for record in records])
    splits = np.repeat(("train", "val"), counts)
    fold_ids = np.array([roster[s]["fold"] for s in slides])
    training = np.flatnonzero(splits == "train")
    assessment = np.flatnonzero(splits == "val")
    folds = reference_training_folds(target[training], fold_ids[training], FOLDS)
    width = config["embedding_width"]
    mean, count = load_l2(
        config["l2_cm5_cache"], slides, records, target, splits, width
    )
    pupils, intercepts = load_pupils(config["pupil_heads"], width)
    with threadpool_limits(limits=workers, user_api="blas"):
        archived, archive_error = verify_baseline(
            config,
            {(): ridge(mean[training], target[training])},
            mean,
            assessment,
            val,
        )
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    scan = load_scores(config["scores"], set(slides), 2, STRIDE, scratch)
    with threadpool_limits(limits=1, user_api="blas"):
        pools = {
            split: pool_split(
                config["l2_cm5"][split],
                cohort.slides,
                mean[rows],
                count[rows],
                scan,
                scratch,
                pupil_ids,
                pupils,
                intercepts,
                seeds,
                workers,
            )
            for split, cohort, rows, pupil_ids in (
                ("train", train, training, np.arange(FOLDS + 1)),
                ("val", val, assessment, np.array([0])),
            )
        }
    score_checksums = scan.checksums
    del scan
    pooling_seconds = perf_counter() - started
    train_pool, val_pool = pools["train"], pools["val"]
    oof = {
        arm: np.empty(len(training)) for arm in (RAW, OLD, STUDENT, RERANK, *shuffled)
    }
    scopes, purges, outer_heads = [], [], {}
    with threadpool_limits(limits=workers, user_api="blas"):
        for fold, (keep, out) in enumerate(folds, start=1):
            scopestr = f"train_fold_{fold}"
            extras = contrast_arms(
                train_pool.current, train_pool.contrasts[:, fold], shuffled
            )
            scores, heads, purge = fit_part(
                mean[training], extras, target[training], family[training], keep, out
            )
            for arm, values in scores.items():
                oof[arm][out] = values
            outer_heads.update({f"fold_{fold}_{k}": v for k, v in heads.items()})
            scopes.append(
                (scopestr, target[training[out]], family[training[out]], scores)
            )
            purges.append({"scope": scopestr, "pupil_fold": fold, **purge})
        extras = contrast_arms(
            np.concatenate((train_pool.current, val_pool.current)),
            np.concatenate((train_pool.contrasts[:, 0], val_pool.contrasts[:, 0])),
            shuffled,
        )
        scores, final_heads, purge = fit_part(
            mean, extras, target, family, training, assessment
        )
        purges.append({"scope": "archived_val", "pupil_fold": 0, **purge})
    scopes.extend(
        (
            ("train_oof", target[training], family[training], oof),
            ("archived_val", target[assessment], family[assessment], scores),
        )
    )
    metrics, comparisons = evaluate(scopes, shuffled)
    predictions = [
        {
            "split": splits[j],
            "slide_id": slides[j],
            "record_num": records[j],
            "target": target[j],
            "fold": fold_ids[j],
            "archived_unpurged_l2_cm5": archived[i] if splits[j] == "val" else None,
            **{arm: pred[arm][i] for arm in oof},
        }
        for rows, pred in ((training, oof), (assessment, scores))
        for i, j in enumerate(rows)
    ]

    def write(stage):
        write_rows(stage / "metrics.csv", metrics)
        write_rows(stage / "comparisons.csv", comparisons)
        write_rows(stage / "folds.csv", purges)
        write_rows(stage / "predictions.private.csv", predictions)
        for split, pool in pools.items():
            write_rows(stage / f"coverage-{split}.private.csv", pool.coverage)
        np.savez(
            stage / "heads.npz",
            pupil_folds=np.arange(FOLDS + 1),
            pupil_weights=pupils,
            pupil_intercepts=intercepts,
            tile_weight_floor=WEIGHT_FLOOR,
            alpha=ALPHA,
            random_seeds=seeds,
            **final_heads,
            **outer_heads,
        )

    publish(
        output,
        {
            "scope": "accession_grouped_training_and_retrospective_validation",
            "config_sha256": file_digest(config_path),
            "pupil_heads_sha256": config["pupil_heads"]["sha256"],
            "scores_sha256": score_checksums,
            "train_slides": counts[0],
            "validation_slides": counts[1],
            "train_core_tiles": int(count[training].sum()),
            "validation_core_tiles": int(count[assessment].sum()),
            "alpha": ALPHA,
            "folds": FOLDS,
            "branch_rms_ratio": BRANCH_RATIO,
            "tile_weight_floor": WEIGHT_FLOOR,
            "branch": "weighted_cm5_mean_minus_intact_cm5_mean",
            "primary_comparisons": [[STUDENT, RAW], [STUDENT, RERANK]],
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "random_seeds": seeds,
            "all_cm5_mean_count_parity": True,
            "unpurged_archived_validation_max_abs_error": archive_error,
            "purged_vs_unpurged_max_abs_score_change": float(
                np.max(np.abs(scores[RAW] - archived))
            ),
            "stream_workers": workers,
            "stream_blas_threads_per_worker": 1,
            "pooling_seconds_including_preflight": pooling_seconds,
            "elapsed_seconds": perf_counter() - started,
        },
        write,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.config, args.scratch, args.workers)


if __name__ == "__main__":
    main()
