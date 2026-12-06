"""Test a fixed local epithelial-support rule within the archived L2 CM5 bags."""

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
from scipy.spatial import cKDTree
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
from scripts.ml.run_l1_mask_pool_ridge import check_file, load_l2, train_arm
from scripts.ml.run_l1_or_validation import (
    archived_baselines,
    load_cohorts,
    validation_bootstrap,
)


ALPHA = 100.0
FOLDS = 5
STRIDE = 112
RADIUS = 224
ELIGIBLE_CANCER = 0.90
ELIGIBLE_EPITHELIUM = 0.50
SUPPORT_EPITHELIUM = 0.75
DOWNWEIGHT = 0.25
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261205
PARITY_TOLERANCE = 1e-10
BASELINE = "l2_cm5"
SUPPORT = "epithelial_support"


def pool_slide(archive, scan, scratch, width, seeds, slide):
    table = archive.table(slide, scratch, ["x", "y", "embedding"])
    xy = coordinates(table, STRIDE, f"cm5/{slide}")
    if not len(xy):
        raise ValueError(f"Empty archived L2 CM5 bag for {slide}")
    scores, problem = scan.align(slide, xy)
    if problem is not None or scores is None:
        raise ValueError(f"L2 CM5 score alignment failed for {slide}: {problem}")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError(f"Invalid score range for {slide}")
    vectors = _matrix(table["embedding"].combine_chunks(), width)
    epithelial, cancer = scores.T
    eligible = np.flatnonzero(
        (cancer > ELIGIBLE_CANCER) & (epithelial <= ELIGIBLE_EPITHELIUM)
    )
    eligible = eligible[np.lexsort((xy[eligible, 1], xy[eligible, 0]))]
    anchors = xy[epithelial > SUPPORT_EPITHELIUM]
    chosen = eligible
    if len(anchors) and len(eligible):
        nearest, _ = cKDTree(anchors).query(xy[eligible])
        chosen = eligible[nearest > RADIUS]

    total = vectors.sum(axis=0, dtype=np.float64)
    baseline = (total / len(xy)).astype(np.float32)
    k = len(chosen)
    retained_weight = len(xy) - (1 - DOWNWEIGHT) * k

    def weighted_mean(rows):
        removed = vectors[rows].sum(axis=0, dtype=np.float64)
        return ((total - (1 - DOWNWEIGHT) * removed) / retained_weight).astype(
            np.float32
        )

    means = [weighted_mean(chosen) if k else baseline]
    overlap = []
    for seed in seeds:
        material = hashlib.sha256(f"{seed}:{slide}".encode()).digest()[:16]
        rng = np.random.default_rng(int.from_bytes(material, "big"))
        random_rows = rng.choice(eligible, size=k, replace=False)
        means.append(weighted_mean(random_rows) if k else baseline)
        overlap.append(
            int(np.intersect1d(chosen, random_rows, assume_unique=True).size)
        )
    row = {
        "slide_id": slide,
        "cm5_tiles": len(xy),
        "eligible_tiles": len(eligible),
        "anchor_tiles": len(anchors),
        "downweighted_tiles": k,
        "retained_weight_fraction": retained_weight / len(xy),
        **{f"random_{seed}_overlap": n for seed, n in zip(seeds, overlap, strict=True)},
    }
    return baseline, np.stack(means), row


def pool_split(spec, slides, scan, scratch, width, seeds, workers):
    archive = Archive.open(spec["uri"])
    if (
        digest(archive.files) != spec["inventory_sha256"]
        or set(slides) - archive.files.keys()
    ):
        raise ValueError("L2 CM5 inventory differs from the split lock")
    pool = partial(pool_slide, archive, scan, scratch, width, seeds)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, result in enumerate(executor.map(pool, slides), start=1):
            rows.append(result)
            if i % 100 == 0 or i == len(slides):
                print(f"Pooled {i}/{len(slides)} L2 CM5 bags", flush=True)
    return rows


def load_frozen_head(spec, width):
    with np.load(check_file(spec), allow_pickle=False) as bundle:
        matches = np.flatnonzero(bundle["model_ids"].astype(str) == "l2/cm5")
        if len(matches) != 1:
            raise ValueError("Expected one frozen l2/cm5 head")
        i = matches[0]
        weight, intercept = bundle["weights"][i], float(bundle["intercepts"][i])
    if (
        weight.shape != (width,)
        or not np.isfinite(weight).all()
        or not np.isfinite(intercept)
    ):
        raise ValueError("Malformed frozen L2 CM5 head")
    return weight, intercept


def evaluate(cohort, prediction, controls):
    labels = cohort.target >= 0
    draws = stratified_record_draws(
        labels, cohort.records, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
    )
    weights = np.array([np.bincount(draw, minlength=len(labels)) for draw in draws])
    estimates = []
    comparisons = []
    subgroups = []
    for mode, scores in prediction.items():
        metrics = {
            name: validation_metrics(cohort.target, values)
            for name, values in scores.items()
        }
        boot = {
            name: validation_bootstrap(cohort.target, values, weights, draws)
            for name, values in scores.items()
        }
        estimates.extend(
            {"mode": mode, "arm": name, **values} for name, values in metrics.items()
        )
        pairs = [(name, BASELINE) for name in scores if name != BASELINE]
        pairs.extend((SUPPORT, name) for name in controls)
        for candidate, reference in pairs:
            new, old = scores[candidate], scores[reference]
            new_correct = (new >= 0) == labels
            old_correct = (old >= 0) == labels
            row = {
                "mode": mode,
                "candidate": candidate,
                "reference": reference,
                "corrected": int(np.count_nonzero(new_correct & ~old_correct)),
                "introduced": int(np.count_nonzero(~new_correct & old_correct)),
            }
            for metric in ("auroc", "index_mae", "balanced_accuracy"):
                key = f"val_{metric}"
                low, high = np.quantile(
                    boot[candidate][metric] - boot[reference][metric], (0.025, 0.975)
                )
                row[f"delta_{metric}"] = (
                    metrics[candidate][key] - metrics[reference][key]
                )
                row[f"delta_{metric}_ci_low"] = float(low)
                row[f"delta_{metric}_ci_high"] = float(high)
            comparisons.append(row)

            if reference == BASELINE:
                for group, mask in (
                    ("higher_index", cohort.target >= 0.30),
                    ("lower_index", cohort.target <= -0.30),
                ):
                    for subset, choose in (
                        ("all", mask),
                        ("baseline_wrong", mask & ~old_correct),
                    ):
                        change = (new - old)[choose]
                        margin = np.where(labels[choose], change, -change)
                        subgroups.append(
                            {
                                "mode": mode,
                                "arm": candidate,
                                "group": group,
                                "subset": subset,
                                "slides": len(change),
                                "mean_prediction_delta": float(change.mean())
                                if len(change)
                                else None,
                                "mean_true_margin_delta": float(margin.mean())
                                if len(change)
                                else None,
                                "moves_toward_true_class": int(
                                    np.count_nonzero(margin > 0)
                                ),
                                "moves_away_from_true_class": int(
                                    np.count_nonzero(margin < 0)
                                ),
                            }
                        )
    return estimates, comparisons, subgroups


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
    folds = reference_training_folds(
        train_cohort.target,
        np.asarray([roster[s]["fold"] for s in train_cohort.slides]),
        FOLDS,
    )
    width = config["embedding_width"]
    baseline, counts = load_l2(
        config["l2_cm5_cache"], slides, records, target, splits, width
    )
    locked = archived_baselines(config["cm5"], val_cohort)["l2_cm5"]
    weight, intercept = load_frozen_head(config["frozen_head"], width)
    frozen_baseline = baseline[val] @ weight + intercept
    if not np.allclose(frozen_baseline, locked, atol=PARITY_TOLERANCE, rtol=0):
        raise ValueError("Frozen L2 baseline disagrees with archived validation scores")

    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    scan = load_scores(config["scores"], set(slides), 2, STRIDE, scratch)
    pooled = []
    for split, cohort in cohorts.items():
        pooled.extend(
            pool_split(
                config["l2_cm5"][split],
                cohort.slides,
                scan,
                scratch,
                width,
                seeds,
                workers,
            )
        )
    del scan
    observed, features, coverage = zip(*pooled, strict=True)
    if not np.array_equal(np.stack(observed), baseline) or not np.array_equal(
        [row["cm5_tiles"] for row in coverage], counts
    ):
        raise ValueError("Streamed L2 CM5 means or tile counts differ from the archive")
    features = np.stack(features, axis=1)
    del observed, pooled
    pooling_seconds = perf_counter() - started

    controls = [f"random_{seed}" for seed in seeds]
    arms = [BASELINE, SUPPORT, *controls]
    frozen = {BASELINE: frozen_baseline}
    refit, parameters, training = {}, {}, []
    with threadpool_limits(limits=workers, user_api="blas"):
        designs = (baseline, *features)
        for name, design in zip(arms, designs, strict=True):
            print(f"Fitting {name}", flush=True)
            design = design.astype(np.float64, copy=False)
            _, _, rows, w, b, values = train_arm(
                name, design, target, train, val, folds, np.array([ALPHA]), ALPHA
            )
            refit[name] = values
            parameters[f"{name}_weights"] = w
            parameters[f"{name}_intercept"] = b
            training.extend(rows)
            if name != BASELINE:
                frozen[name] = design[val] @ weight + intercept
    if not np.allclose(refit[BASELINE], locked, atol=PARITY_TOLERANCE, rtol=0):
        raise ValueError("Refit L2 baseline disagrees with archived validation scores")
    parity = {
        mode: float(np.max(np.abs(values[BASELINE] - locked)))
        for mode, values in (("frozen", frozen), ("refit", refit))
    }
    frozen[BASELINE] = refit[BASELINE] = locked
    prediction = {"frozen": frozen, "refit": refit}
    metrics, comparisons, subgroups = evaluate(val_cohort, prediction, controls)
    rows = [
        {
            "slide_id": slide,
            "record_num": record,
            "target": value,
            **{
                f"{mode}_{name}": float(values[name][i])
                for mode, values in prediction.items()
                for name in arms
            },
        }
        for i, (slide, record, value) in enumerate(
            zip(val_cohort.slides, val_cohort.records, val_cohort.target, strict=True)
        )
    ]
    coverage_rows = [
        dict(split=split, **row) for split, row in zip(splits, coverage, strict=True)
    ]
    with TemporaryDirectory(prefix=".epithelial-support-", dir=output.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir(mode=0o700)
        write_rows(result / "training_cv.csv", training)
        write_rows(result / "metrics.csv", metrics)
        write_rows(result / "comparisons.csv", comparisons)
        write_rows(result / "subgroups.csv", subgroups)
        write_rows(result / "coverage.csv", coverage_rows)
        write_rows(result / "validation_predictions.csv", rows)
        np.savez(result / "refit_heads.npz", **parameters)
        manifest = {
            "config_sha256": file_digest(config_path),
            "train_slides": sizes[0],
            "validation_slides": sizes[1],
            "scope": "retrospective_validation",
            "alpha": ALPHA,
            "fit_folds": FOLDS,
            "policy": {
                "cancer_strictly_above": ELIGIBLE_CANCER,
                "eligible_epithelium_at_most": ELIGIBLE_EPITHELIUM,
                "anchor_epithelium_strictly_above": SUPPORT_EPITHELIUM,
                "anchor_radius_l2_px": RADIUS,
                "nominal_anchor_radius_um": 217.28,
                "downweight": DOWNWEIGHT,
            },
            "random_seeds": seeds,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "archived_prediction_max_abs_error": parity,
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
