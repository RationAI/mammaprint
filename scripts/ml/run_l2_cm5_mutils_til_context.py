"""Screen an independent MuTILs TIL contrast on intact L2 CM5 tile bags."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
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
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.run_l1_mask_pool_ridge import load_l2
from scripts.ml.run_l1_or_validation import load_cohorts, validation_bootstrap
from scripts.ml.run_l2_cm5_mutils_context import (
    ALPHA,
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    BRANCH_RATIO,
    DEFAULT_SEEDS,
    FOLDS,
    RAW,
    STRIDE,
    STUDENT,
    WEIGHT_FLOOR,
    coordinates_seed,
    load_pupils,
    ridge,
)
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family, publish
from scripts.ml.run_l2_cm5_score_shape import verify_baseline


EPI = STUDENT
TIL = "mutils_til"
COMBINED = "mutils_student_plus_til"
EPI_BINS = 5


def sham_branch(seed):
    return f"conditional_til_{seed}"


def arm_branches(seeds):
    return {
        RAW: (),
        EPI: (EPI,),
        TIL: (TIL,),
        COMBINED: (EPI, TIL),
        **{
            f"{EPI}_plus_{sham_branch(seed)}": (EPI, sham_branch(seed))
            for seed in seeds
        },
    }


def tile_weights(slide, xy, epi_scores, til_scores, pupil_folds, seeds):
    """Keep the exact TIL weight values within each local epithelial rank bin."""
    epi = WEIGHT_FLOOR + (1 - WEIGHT_FLOOR) * np.clip(epi_scores, 0, 1)
    til = WEIGHT_FLOOR + (1 - WEIGHT_FLOOR) * np.clip(til_scores, 0, 1)
    weights = np.empty((*epi.shape, 2 + len(seeds)), dtype=np.float64)
    weights[:, :, 0] = epi
    weights[:, :, 1] = til
    weights[:, :, 2:] = til[:, :, None]
    for column, fold in enumerate(pupil_folds):
        rank = np.lexsort((xy[:, 1], xy[:, 0], epi_scores[:, column]))
        bins = np.array_split(rank, EPI_BINS)
        for branch, seed in enumerate(seeds, start=2):
            rng = coordinates_seed(f"{slide}:pupil-{fold}", seed)
            for members in bins:
                weights[members, column, branch] = til[rng.permutation(members), column]
    return weights


def pool_moments(slide, xy, vectors, epi_pupils, til_pupils, pupil_folds, seeds):
    """Share one decoded tile matrix among both pupils and all controls."""
    vectors = vectors.astype(np.float64, copy=False)
    mean = vectors.mean(axis=0).astype(np.float32)
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    if not np.array_equal(order, np.arange(len(order))):
        vectors = vectors[order]
        xy = xy[order]
    epi_weights, epi_bias = epi_pupils
    til_weights, til_bias = til_pupils
    weights = tile_weights(
        slide,
        xy,
        vectors @ epi_weights.T + epi_bias,
        vectors @ til_weights.T + til_bias,
        pupil_folds,
        seeds,
    )
    changed = (weights[:, :, 2:] != weights[:, :, 1:2]).mean(axis=0)
    sums = weights.sum(axis=0)
    average = sums / len(xy)
    centered = (weights - average).reshape(len(xy), -1)
    contrasts = ((centered.T @ vectors) / sums.reshape(-1, 1)).astype(np.float32)
    return (
        mean,
        contrasts.reshape(*sums.shape, vectors.shape[1]),
        average,
        weights.std(axis=0),
        changed,
    )


def pool_slide(archive, scratch, epi_pupils, til_pupils, pupil_folds, seeds, item):
    number, slide = item
    try:
        table = archive.table(slide, scratch, ["x", "y", "embedding"])
        xy = coordinates(table, STRIDE, "archived L2 CM5 bag")
        if not len(xy):
            raise ValueError("Empty archived L2 CM5 bag")
        vectors = _matrix(table["embedding"].combine_chunks(), epi_pupils[0].shape[1])
        pooled = pool_moments(
            slide, xy, vectors, epi_pupils, til_pupils, pupil_folds, seeds
        )
        return len(xy), pooled
    except Exception as exc:
        raise RuntimeError(
            f"L2 CM5 bag {number + 1} could not be pooled ({type(exc).__name__})"
        ) from None


def select_pupils(pupils, folds):
    weights, intercepts = pupils
    return weights[folds].astype(np.float64), intercepts[folds]


def pool_split(
    spec,
    slides,
    mean,
    count,
    scratch,
    pupil_folds,
    epi_pupils,
    til_pupils,
    seeds,
    workers,
):
    archive = Archive.open(spec["uri"])
    if (
        digest(archive.files) != spec["inventory_sha256"]
        or set(slides) - archive.files.keys()
    ):
        raise ValueError("Archived L2 CM5 inventory mismatch")
    contrasts = np.empty(
        (len(slides), len(pupil_folds), 2 + len(seeds), mean.shape[1]), dtype=np.float32
    )
    coverage = []
    pool_one = partial(
        pool_slide,
        archive,
        scratch,
        select_pupils(epi_pupils, pupil_folds),
        select_pupils(til_pupils, pupil_folds),
        pupil_folds,
        seeds,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (n, pooled) in enumerate(pool.map(pool_one, enumerate(slides))):
            observed, contrasts[i], average, spread, changed = pooled
            if n != count[i] or not np.array_equal(observed, mean[i]):
                raise ValueError(f"Archived L2 mean/count mismatch at bag {i + 1}")
            row = {"slide_id": slides[i], "tiles": n, "pupil_scored_tiles": n}
            for j, fold in enumerate(pupil_folds):
                row[f"pupil_{fold}_epi_mean_weight"] = average[j, 0]
                row[f"pupil_{fold}_epi_weight_sd"] = spread[j, 0]
                row[f"pupil_{fold}_til_mean_weight"] = average[j, 1]
                row[f"pupil_{fold}_til_weight_sd"] = spread[j, 1]
                for k, seed in enumerate(seeds):
                    row[f"pupil_{fold}_til_{seed}_fraction_changed"] = changed[j, k]
            coverage.append(row)
            if (i + 1) % 100 == 0 or i + 1 == len(slides):
                print(f"Pooled {i + 1}/{len(slides)} intact CM5 bags", flush=True)
    return contrasts, coverage


def fit_part(mean, contrast_by_branch, target, family, fit, assess, arms):
    keep = ~np.isin(family[fit], family[assess])
    purged = int((~keep).sum())
    fit = fit[keep]
    train_mean, assess_mean = mean[fit], mean[assess]
    mean_energy = float(np.var(train_mean, axis=0).sum())
    if mean_energy <= 0 or len(set(target[fit] >= 0)) != 2:
        raise ValueError("Purged training partition has degenerate features or labels")
    train, assessment, scales = {}, {}, {}
    for branch, contrast in contrast_by_branch.items():
        train_branch = contrast[fit].astype(np.float64)
        energy = float(np.var(train_branch, axis=0).sum())
        if energy <= 0:
            raise ValueError(f"Degenerate training contrast in {branch}")
        scale = BRANCH_RATIO * np.sqrt(mean_energy / energy)
        train[branch] = train_branch * scale
        assessment[branch] = contrast[assess].astype(np.float64) * scale
        scales[f"{branch}_scale"] = scale
    predictions, heads = {}, dict(scales)
    for arm, branches in arms.items():
        design = np.column_stack((train_mean, *(train[name] for name in branches)))
        features = np.column_stack(
            (assess_mean, *(assessment[name] for name in branches))
        )
        weight, intercept = ridge(design, target[fit])
        predictions[arm] = features @ weight + intercept
        heads[f"{arm}_weight"] = weight
        heads[f"{arm}_intercept"] = intercept
    return (
        predictions,
        heads,
        {"training_rows": len(fit), "purged_rows": purged, **scales},
    )


def comparison_pairs(arms):
    controls = tuple(arm for arm in arms if arm not in (RAW, EPI, TIL, COMBINED))
    primary = [(COMBINED, EPI), *((COMBINED, sham) for sham in controls)]
    return primary, [(TIL, RAW), (EPI, RAW), (COMBINED, RAW)]


def evaluate(scopes, pairs):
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
        or any(type(seed) is not int for seed in seeds)
        or len(set(seeds)) != 3
    ):
        raise ValueError("Expected three distinct integer control seeds")
    arms = arm_branches(seeds)
    names = (EPI, TIL, *(sham_branch(seed) for seed in seeds))
    primary, secondary = comparison_pairs(arms)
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
    fold_ids = np.array([roster[slide]["fold"] for slide in slides])
    training = np.flatnonzero(splits == "train")
    assessment = np.flatnonzero(splits == "val")
    folds = reference_training_folds(target[training], fold_ids[training], FOLDS)
    width = config["embedding_width"]
    mean, count = load_l2(
        config["l2_cm5_cache"], slides, records, target, splits, width
    )
    epi_pupils = load_pupils(config["pupil_heads"], width)
    til_pupils = load_pupils(config["til_pupil_heads"], width)
    with threadpool_limits(limits=workers, user_api="blas"):
        archived, archive_error = verify_baseline(
            config,
            {(): ridge(mean[training], target[training])},
            mean,
            assessment,
            val,
        )
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        pools = {
            split: pool_split(
                config["l2_cm5"][split],
                cohort.slides,
                mean[rows],
                count[rows],
                scratch,
                pupil_folds,
                epi_pupils,
                til_pupils,
                seeds,
                workers,
            )
            for split, cohort, rows, pupil_folds in (
                ("train", train, training, np.arange(FOLDS + 1)),
                ("val", val, assessment, np.array([0])),
            )
        }
    pooling_seconds = perf_counter() - started
    train_pool, val_pool = pools["train"][0], pools["val"][0]
    oof = {arm: np.empty(len(training)) for arm in arms}
    scopes, purges, outer_heads = [], [], {}
    with threadpool_limits(limits=workers, user_api="blas"):
        for fold, (keep, out) in enumerate(folds, start=1):
            scope = f"train_fold_{fold}"
            extras = {name: train_pool[:, fold, i] for i, name in enumerate(names)}
            scores, heads, purge = fit_part(
                mean[training],
                extras,
                target[training],
                family[training],
                keep,
                out,
                arms,
            )
            for arm, values in scores.items():
                oof[arm][out] = values
            outer_heads.update(
                {f"fold_{fold}_{key}": value for key, value in heads.items()}
            )
            scopes.append((scope, target[training[out]], family[training[out]], scores))
            purges.append({"scope": scope, "pupil_fold": fold, **purge})
        extras = {
            name: np.concatenate((train_pool[:, 0, i], val_pool[:, 0, i]))
            for i, name in enumerate(names)
        }
        scores, final_heads, purge = fit_part(
            mean, extras, target, family, training, assessment, arms
        )
        purges.append({"scope": "archived_val", "pupil_fold": 0, **purge})
    scopes.extend(
        (
            ("train_oof", target[training], family[training], oof),
            ("archived_val", target[assessment], family[assessment], scores),
        )
    )
    metrics, comparisons = evaluate(scopes, primary + secondary)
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
        for split, (_, coverage) in pools.items():
            write_rows(stage / f"coverage-{split}.private.csv", coverage)
        np.savez(
            stage / "heads.npz",
            pupil_folds=np.arange(FOLDS + 1),
            pupil_weights=epi_pupils[0],
            pupil_intercepts=epi_pupils[1],
            til_pupil_weights=til_pupils[0],
            til_pupil_intercepts=til_pupils[1],
            tile_weight_floor=WEIGHT_FLOOR,
            conditional_sham_bins=EPI_BINS,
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
            "til_pupil_heads_sha256": config["til_pupil_heads"]["sha256"],
            "train_slides": counts[0],
            "validation_slides": counts[1],
            "train_core_tiles": int(count[training].sum()),
            "validation_core_tiles": int(count[assessment].sum()),
            "alpha": ALPHA,
            "folds": FOLDS,
            "branch_rms_ratio": BRANCH_RATIO,
            "tile_weight_floor": WEIGHT_FLOOR,
            "branch": "weighted_cm5_mean_minus_intact_cm5_mean",
            "arm_branches": arms,
            "primary_comparisons": primary,
            "secondary_comparisons": secondary,
            "conditional_sham_bins": EPI_BINS,
            "conditional_sham_rank": "raw epithelial score with x then y tie-break",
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
