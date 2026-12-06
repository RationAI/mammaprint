"""Test fold-safe summaries of the signed score distribution in L2 CM5 bags."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import _matrix, _staged_file, digest, file_digest
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive
from scripts.ml.run_l1_mask_pool_ridge import check_file, load_l2
from scripts.ml.run_l1_or_validation import (
    archived_baselines,
    load_cohorts,
    validation_bootstrap,
)


BASE_ALPHA = 100.0
META_ALPHA = 10.0
FOLDS = 5
LOW_QUANTILE = 0.10
HIGH_QUANTILE = 0.90
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261205
TILE_BATCH_SIZE = 2048
ARCHIVE_SCORE_TOLERANCE = 1e-10
TILE_SCORE_TOLERANCE = 5e-8
RAW = "l2_cm5"
CALIBRATED = "calibrated_mean"
SHAPE = "calibrated_mean_and_shape"


@dataclass(frozen=True)
class ScoreSpec:
    heads: tuple[tuple[int, ...], ...]
    directions: np.ndarray
    intercepts: np.ndarray


def fit_base_heads(features, target, fold_ids):
    """Keep one deployment head and all uniquely needed cross-fit heads."""
    ids = list(range(1, FOLDS + 1))
    keys = [(), *combinations(ids, 1), *combinations(ids, 2)]
    heads = {}
    for key in keys:
        train = ~np.isin(fold_ids, key) & (fold_ids > 0)
        weight, intercept = ridge_path(features[train], target[train], (BASE_ALPHA,))
        heads[key] = (weight[:, 0], float(intercept[0]))
    return heads


def score_specs(heads, width, seeds):
    """Apply the same deterministic isometry to each base vector per control."""
    permutations, signs = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        permutations.append(rng.permutation(width))
        signs.append(rng.choice([-1, 1], size=width))
    all_directions = {
        key: [
            coef,
            *(
                coef[order] * sign
                for order, sign in zip(permutations, signs, strict=True)
            ),
        ]
        for key, (coef, _) in heads.items()
    }
    specs = {}
    for fold in range(FOLDS + 1):
        keys = (
            ((),)
            if fold == 0
            else (
                (fold,),
                *(
                    tuple(sorted((fold, other)))
                    for other in range(1, FOLDS + 1)
                    if other != fold
                ),
            )
        )
        specs[fold] = ScoreSpec(
            keys,
            np.column_stack([vector for key in keys for vector in all_directions[key]]),
            np.array([heads[key][1] for key in keys]),
        )
    return specs, np.asarray(permutations), np.asarray(signs)


def score_bag(archive, scratch, width, specs, features, expected_counts, task):
    i, slide, fold = task
    spec = specs[fold]
    info = archive.files[slide]
    parts = []
    with _staged_file(
        archive.uri, archive.directory, info["name"], info["bytes"], scratch
    ) as path:
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != expected_counts[i]:
            raise ValueError(f"Archived L2 CM5 tile count differs for {slide}")
        for batch in parquet.iter_batches(
            batch_size=TILE_BATCH_SIZE, columns=["embedding"], use_threads=False
        ):
            if len(batch):
                vectors = _matrix(batch.column(0), width).astype(np.float64)
                parts.append(vectors @ spec.directions)
    score = np.concatenate(parts, axis=0).reshape(
        expected_counts[i], len(spec.heads), -1
    )
    mean = score.mean(axis=0)
    low, high = np.quantile(score, (LOW_QUANTILE, HIGH_QUANTILE), axis=0)
    spread = high - low
    asymmetry = high + low - 2 * mean
    exact_mean = features[i] @ spec.directions[:, :: mean.shape[1]] + spec.intercepts
    mean_error = float(np.max(np.abs(mean[:, 0] + spec.intercepts - exact_mean)))
    if mean_error > TILE_SCORE_TOLERANCE or not np.isfinite(score).all():
        raise ValueError(
            f"Tile and archived CM5 mean scores disagree for {slide}: {mean_error:.3g}"
        )
    by_head = {
        key: (exact_mean[j], spread[j], asymmetry[j])
        for j, key in enumerate(spec.heads)
    }
    return by_head, mean_error


def score_split(
    spec, slides, tasks, scratch, width, projections, features, counts, workers
):
    archive = Archive.open(spec["uri"])
    if (
        digest(archive.files) != spec["inventory_sha256"]
        or set(slides) - archive.files.keys()
    ):
        raise ValueError("L2 CM5 inventory differs from the split lock")
    score = partial(score_bag, archive, scratch, width, projections, features, counts)
    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, row in enumerate(executor.map(score, tasks), start=1):
            results.append(row)
            if i % 100 == 0 or i == len(tasks):
                print(f"Scored {i}/{len(tasks)} L2 CM5 bags", flush=True)
    return results


def lookup(rows, indices, fold_ids, outer):
    """Select three-fifths heads for outer-CV fit, four-fifths/all for scoring."""
    features = []
    for row in indices:
        fold = fold_ids[row]
        if not fold:
            if outer:
                raise ValueError(
                    "Archived validation cannot enter training cross-fitting"
                )
            key = ()
        elif not outer or outer == fold:
            key = (fold,)
        else:
            key = tuple(sorted((outer, fold)))
        features.append(rows[row][key])
    means = np.array([row[0] for row in features])
    width = np.stack([row[1] for row in features], axis=1)
    asymmetry = np.stack([row[2] for row in features], axis=1)
    return means, width, asymmetry


def fit_meta(rows, target, fold_ids, train, assess, outer, names):
    fit_mean, fit_width, fit_asymmetry = lookup(rows, train, fold_ids, outer)
    val_mean, val_width, val_asymmetry = lookup(rows, assess, fold_ids, outer)
    if outer and (
        (fold_ids[train] == outer).any() or (fold_ids[assess] != outer).any()
    ):
        raise ValueError("Invalid outer fold membership")
    fit_designs = [fit_mean[:, None]]
    val_designs = [val_mean[:, None]]
    fit_designs.extend(
        np.column_stack((fit_mean, v, a))
        for v, a in zip(fit_width, fit_asymmetry, strict=True)
    )
    val_designs.extend(
        np.column_stack((val_mean, v, a))
        for v, a in zip(val_width, val_asymmetry, strict=True)
    )
    predictions = {RAW: val_mean}
    parameters = {}
    for name, fit, val in zip(names, fit_designs, val_designs, strict=True):
        center = fit.mean(axis=0)
        scale = fit.std(axis=0)
        scale[scale == 0] = 1
        standardized = (fit - center) / scale
        coef, intercept = ridge_path(standardized, target[train], (META_ALPHA,))
        predictions[name] = (val - center) / scale @ coef[:, 0] + intercept[0]
        parameters.update(
            {
                f"{name}_center": center,
                f"{name}_scale": scale,
                f"{name}_weights": coef[:, 0],
                f"{name}_intercept": intercept[0],
            }
        )
    return predictions, parameters


def comparison_pairs(names):
    controls = names[2:]
    return [
        (CALIBRATED, RAW),
        (SHAPE, RAW),
        (SHAPE, CALIBRATED),
        *((control, CALIBRATED) for control in controls),
        *((SHAPE, control) for control in controls),
    ]


def evaluate(scopes, names):
    estimates, comparisons, subgroups = [], [], []
    for scope, target, records, scores in scopes:
        labels = target >= 0
        metrics = {
            name: validation_metrics(target, score) for name, score in scores.items()
        }
        full = scope in {"train_oof", "archived_val"}
        if full:
            draws = stratified_record_draws(
                labels, records, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
            )
            weights = np.array(
                [np.bincount(draw, minlength=len(labels)) for draw in draws]
            )
            boot = {
                name: validation_bootstrap(target, score, weights, draws)
                for name, score in scores.items()
            }
        estimates.extend(
            {"scope": scope, "arm": name, **values} for name, values in metrics.items()
        )
        for candidate, reference in comparison_pairs(names):
            new, old = scores[candidate], scores[reference]
            new_correct, old_correct = (new >= 0) == labels, (old >= 0) == labels
            row = {
                "scope": scope,
                "candidate": candidate,
                "reference": reference,
                "corrected": int(np.count_nonzero(new_correct & ~old_correct)),
                "introduced": int(np.count_nonzero(~new_correct & old_correct)),
            }
            for metric in ("auroc", "index_mae", "balanced_accuracy"):
                key = f"val_{metric}"
                low, high = None, None
                if full:
                    low, high = np.quantile(
                        boot[candidate][metric] - boot[reference][metric],
                        (0.025, 0.975),
                    )
                row[f"delta_{metric}"] = (
                    metrics[candidate][key] - metrics[reference][key]
                )
                row[f"delta_{metric}_ci_low"] = low
                row[f"delta_{metric}_ci_high"] = high
            comparisons.append(row)
            if full and candidate == SHAPE and reference in {RAW, CALIBRATED}:
                for group, mask in (
                    ("higher_index", target >= 0.30),
                    ("lower_index", target <= -0.30),
                ):
                    for subset, select in (
                        ("all", mask),
                        ("reference_wrong", mask & ~old_correct),
                    ):
                        change = (new - old)[select]
                        margin = np.where(labels[select], change, -change)
                        subgroups.append(
                            {
                                "scope": scope,
                                "candidate": candidate,
                                "reference": reference,
                                "index_group": group,
                                "subset": subset,
                                "slides": len(change),
                                "mean_score_delta": float(change.mean())
                                if len(change)
                                else None,
                                "mean_true_margin_delta": float(margin.mean())
                                if len(margin)
                                else None,
                                "toward_true_class": int(np.count_nonzero(margin > 0)),
                                "away_from_true_class": int(
                                    np.count_nonzero(margin < 0)
                                ),
                            }
                        )
    return estimates, comparisons, subgroups


def verify_baseline(config, heads, features, indices, cohort):
    with np.load(check_file(config["frozen_head"]), allow_pickle=False) as archive:
        matches = np.flatnonzero(archive["model_ids"].astype(str) == "l2/cm5")
        if len(matches) != 1:
            raise ValueError("Expected one frozen l2/cm5 head")
        w = archive["weights"][matches[0]]
        b = archive["intercepts"][matches[0]]
    archived = archived_baselines(config["cm5"], cohort)[RAW]
    weight, intercept = heads[()]
    reconstructed = features[indices] @ weight + intercept
    frozen = features[indices] @ w + b
    for score in (reconstructed, frozen):
        if not np.allclose(score, archived, atol=ARCHIVE_SCORE_TOLERANCE, rtol=0):
            raise ValueError("Archived L2 CM5 validation prediction parity failed")
    return archived, float(np.max(np.abs(reconstructed - archived)))


def run(config_path: Path, scratch: Path, workers: int) -> None:
    started = perf_counter()
    config = json.loads(config_path.read_bytes())
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("At least one worker is required")
    seeds = config["random_seeds"]
    if (
        len(seeds) != 3
        or len(set(seeds)) != 3
        or any(type(seed) is not int for seed in seeds)
    ):
        raise ValueError("Expected three distinct integer control seeds")
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("An exact development roster is required")
    cohorts = load_cohorts(config, roster)
    train_cohort, val_cohort = (cohorts[split] for split in ("train", "val"))
    sizes = [len(train_cohort.slides), len(val_cohort.slides)]
    if sizes != config["counts"]:
        raise ValueError("Unexpected development cohort sizes")
    slides = np.asarray(train_cohort.slides + val_cohort.slides)
    records = np.concatenate((train_cohort.records, val_cohort.records))
    target = np.concatenate((train_cohort.target, val_cohort.target))
    splits = np.repeat(("train", "val"), sizes)
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    fold_ids = np.asarray([roster[s]["fold"] for s in slides])
    folds = reference_training_folds(target[train], fold_ids[train], FOLDS)
    width = config["embedding_width"]
    features, counts = load_l2(
        config["l2_cm5_cache"], slides, records, target, splits, width
    )
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    with threadpool_limits(limits=workers, user_api="blas"):
        heads = fit_base_heads(features, target, fold_ids)
        archived, archive_error = verify_baseline(
            config, heads, features, val, val_cohort
        )
    projections, permutations, signs = score_specs(heads, width, seeds)
    pooled = []
    with threadpool_limits(limits=1, user_api="blas"):
        for split, indices in (("train", train), ("val", val)):
            tasks = [(i, slides[i], fold_ids[i]) for i in indices]
            pooled.extend(
                score_split(
                    config["l2_cm5"][split],
                    slides[indices],
                    tasks,
                    scratch,
                    width,
                    projections,
                    features,
                    counts,
                    workers,
                )
            )
    rows, mean_errors = zip(*pooled, strict=True)
    pooling_seconds = perf_counter() - started

    names = [CALIBRATED, SHAPE, *[f"random_{seed}" for seed in seeds]]
    oof = {name: np.empty(len(train)) for name in (RAW, *names)}
    scopes = []
    for fold, (fit, assess) in enumerate(folds, start=1):
        scores, _ = fit_meta(
            rows, target, fold_ids, train[fit], train[assess], fold, names
        )
        for name, values in scores.items():
            oof[name][assess] = values
        scopes.append(
            (
                f"train_fold_{fold}",
                target[train[assess]],
                records[train[assess]],
                scores,
            )
        )
    validation, meta = fit_meta(rows, target, fold_ids, train, val, 0, names)
    if not np.allclose(validation[RAW], archived, atol=ARCHIVE_SCORE_TOLERANCE, rtol=0):
        raise ValueError("Validation scorer differs from the locked raw data path")
    validation[RAW] = archived
    scopes.extend(
        (
            ("train_oof", target[train], records[train], oof),
            ("archived_val", target[val], records[val], validation),
        )
    )
    estimates, comparisons, subgroups = evaluate(scopes, names)
    predictions = []
    for split, indices, scores in (("train", train, oof), ("val", val, validation)):
        predictions.extend(
            {
                "slide_id": slides[row],
                "record_num": records[row],
                "split": split,
                "fold": fold_ids[row],
                "target": target[row],
                "tile_count": counts[row],
                "max_base_mean_parity_error": mean_errors[row],
                **{name: float(values[i]) for name, values in scores.items()},
            }
            for i, row in enumerate(indices)
        )
    with TemporaryDirectory(prefix=".l2-cm5-score-shape-", dir=output.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir(mode=0o700)
        write_rows(result / "metrics.csv", estimates)
        write_rows(result / "comparisons.csv", comparisons)
        write_rows(result / "subgroups.csv", subgroups)
        write_rows(result / "predictions.csv", predictions)
        np.savez(
            result / "heads.npz",
            base_head_keys=[",".join(map(str, key)) for key in heads],
            base_weights=np.stack([weight for weight, _ in heads.values()]),
            base_intercepts=[intercept for _, intercept in heads.values()],
            control_permutations=permutations,
            control_signs=signs,
            **meta,
        )
        manifest = {
            "scope": "nested_training_and_retrospective_validation",
            "config_sha256": file_digest(config_path),
            "train_slides": sizes[0],
            "validation_slides": sizes[1],
            "base_alpha": BASE_ALPHA,
            "meta_alpha": META_ALPHA,
            "folds": FOLDS,
            "base_heads": len(heads),
            "quantiles": [LOW_QUANTILE, HIGH_QUANTILE],
            "meta_features": ["mean", "q90_minus_q10", "q90_plus_q10_minus_2_mean"],
            "random_seeds": seeds,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "max_tile_score_mean_error": max(mean_errors),
            "archived_validation_max_abs_error": archive_error,
            "pooling_seconds": pooling_seconds,
            "elapsed_seconds": perf_counter() - started,
            "artifacts": {p.name: file_digest(p) for p in sorted(result.iterdir())},
        }
        (result / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    run(args.config, args.scratch, args.workers)


if __name__ == "__main__":
    main()
