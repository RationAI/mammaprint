"""Fit L2 mean-pooled ridge models under independently applied tile filters."""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from preprocessing.slide_statistics import (
    _matrix,
    digest,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates, load_scores
from scripts.ml.record_families import canonical_family


MASKS = ("tissue", "epithelium", "cancer", "and", "or")
SCORE_COLUMNS = tuple(f"{name}_overlap" for name in MASKS[:3])
SPLITS = ("train", "val")


def pooled_thresholds(vectors, scores, thresholds):
    """Pool each nested filter in one pass over its disjoint score buckets."""
    if (
        not len(vectors)
        or not np.isfinite(scores).all()
        or ((scores < -1e-8) | (scores > 1 + 1e-8)).any()
    ):
        raise ValueError("Expected a nonempty bag and finite mask scores in [0, 1]")
    tissue, epithelium, cancer = np.clip(scores, 0, 1).T
    gate_scores = (
        tissue,
        epithelium,
        cancer,
        np.minimum(epithelium, cancer),
        np.maximum(epithelium, cancer),
    )
    means = [vectors.mean(axis=0, dtype=np.float64)]
    counts = [len(vectors)]
    for score in gate_scores:
        # A score equal to a cutoff belongs to the lower bucket (strict >).
        bins = np.searchsorted(thresholds, score, side="left")
        order = np.argsort(bins, kind="stable")
        bin_sizes = np.bincount(bins, minlength=len(thresholds) + 1)
        boundaries = np.r_[0, bin_sizes.cumsum()]
        tail_count = 0
        tail_sum = np.zeros(vectors.shape[1], dtype=np.float64)
        gate_means = np.zeros((len(thresholds), vectors.shape[1]), dtype=np.float32)
        gate_counts = np.zeros(len(thresholds), dtype=np.int64)
        for i in reversed(range(len(thresholds))):
            if bin_sizes[i + 1]:
                tail_count += bin_sizes[i + 1]
                tail_sum += vectors[order[boundaries[i + 1] : boundaries[i + 2]]].sum(
                    axis=0, dtype=np.float64
                )
            gate_counts[i] = tail_count
            if tail_count:
                gate_means[i] = tail_sum / tail_count
        means.extend(gate_means)
        counts.extend(gate_counts)
    return np.asarray(means, dtype=np.float32), np.asarray(counts, dtype=np.int64)


def pool_slide(item, *, archives, scan, stride, width, thresholds, scratch):
    i, slide_id, split = item
    table = archives[split].table(slide_id, scratch, ["x", "y", "embedding"])
    xy = coordinates(table, stride, f"{split} bag {i}")
    scores, issue = scan.align(slide_id, xy)
    if issue is not None:
        raise ValueError(f"{split} bag {i} failed coordinate alignment: {issue}")
    vectors = _matrix(table["embedding"].combine_chunks(), width)
    return pooled_thresholds(vectors, scores, thresholds)


def metrics(target, predictions, prefix):
    signs = target >= 0
    return {
        f"{prefix}_mae": float(np.abs(target - predictions).mean())
        if len(target)
        else None,
        f"{prefix}_auroc": float(roc_auc_score(signs, predictions))
        if np.unique(signs).size == 2
        else None,
    }


def fit_arm(features, counts, target, fit, assess, alpha, fallback=None):
    trained = fit[counts[fit] > 0]
    covered = counts[assess] > 0
    if len(trained) < 2:
        return (None if fallback is None else fallback.copy()), None
    model = Ridge(alpha=alpha, solver="cholesky").fit(
        features[trained].astype(np.float64), target[trained]
    )
    predictions = np.full(len(assess), np.nan) if fallback is None else fallback.copy()
    if covered.any():
        predictions[covered] = model.predict(
            features[assess[covered]].astype(np.float64)
        )
    return predictions, np.r_[model.intercept_, model.coef_]


def paired_results(features, counts, target, splits, folds, families, arm_keys, alpha):
    train = np.flatnonzero(splits == "train")
    val = np.flatnonzero(splits == "val")
    fit = train[~np.isin(families[train], families[val])]
    groups = []
    for fold in sorted(set(folds[train])):
        held = train[folds[train] == fold]
        eligible = train[~np.isin(families[train], families[held])]
        groups.append((eligible, held))

    reference, reference_oof = None, None
    rows, weights = [], {}
    for i, ((mask, threshold), x, n) in enumerate(
        zip(arm_keys, features, counts, strict=True)
    ):
        predicted, weight = fit_arm(x, n, target, fit, val, alpha, reference)
        oof = np.full(len(target), np.nan)
        for eligible, held in groups:
            fallback = None if reference_oof is None else reference_oof[held]
            fold_scores, _ = fit_arm(x, n, target, eligible, held, alpha, fallback)
            if fold_scores is None:
                raise ValueError("Could not fit a full-bag baseline fold")
            oof[held] = fold_scores
        if i == 0:
            if weight is None or not np.isfinite(oof[train]).all():
                raise ValueError("Could not fit the full-bag baseline")
            reference, reference_oof = predicted, oof
        val_covered = n[val] > 0
        has_score = weight is not None and val_covered.any()
        name = "all_tiles" if threshold is None else f"{mask}_{threshold:.2f}"
        status = "scored"
        if weight is not None:
            weights[name] = weight
            if not has_score:
                status = "no_validation_bags"
        else:
            status = "insufficient_train"
        row = {
            "mask": mask,
            "threshold": threshold,
            "status": status,
            "train_nonempty": int(np.count_nonzero(n[train])),
            "validation_fit_slides": int(np.count_nonzero(n[fit])),
            "val_nonempty": int(val_covered.sum()),
            "val_nonempty_index_nonnegative": int(
                np.count_nonzero(val_covered & (target[val] >= 0))
            ),
            "val_nonempty_index_negative": int(
                np.count_nonzero(val_covered & (target[val] < 0))
            ),
            "val_coverage": float(val_covered.mean()),
            "train_tile_fraction": float(n[train].sum() / counts[0, train].sum()),
            "val_tile_fraction": float(n[val].sum() / counts[0, val].sum()),
        }
        for prefix, cohort, scores in (
            ("val_with_fallback", target[val], predicted),
            (
                "val_strict",
                target[val][val_covered],
                None if predicted is None else predicted[val_covered],
            ),
            (
                "val_baseline_same_bags",
                target[val][val_covered],
                reference[val_covered],
            ),
            ("train_oof_with_fallback", target[train], oof[train]),
        ):
            row.update(
                metrics(cohort, scores, prefix)
                if has_score
                else metrics(np.array([]), np.array([]), prefix)
            )
        rows.append(row)
    return rows, weights, len(fit), [len(eligible) for eligible, _ in groups]


def plot(rows, path, tissue_floor):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, grid = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    panels = (
        ("val_with_fallback_mae", "Validation index MAE"),
        ("val_with_fallback_auroc", "Validation AUROC"),
        ("val_coverage", "Validation slides with retained tiles"),
        ("val_tile_fraction", "Validation tiles retained"),
    )
    labels = (
        "Tissue",
        "Epithelium",
        "Cancer",
        "Epithelium AND cancer",
        "Epithelium OR cancer",
    )
    for (column, title), axis in zip(panels, grid.flat, strict=True):
        axis.set(title=title, xlabel="Minimum mask score (strict >)")
        axis.axhline(rows[0][column], color="0.5", linestyle="--", linewidth=1)
        axis.axvline(tissue_floor, color="0.7", linestyle=":", linewidth=1)
        for mask, label in zip(MASKS, labels, strict=True):
            points = [row for row in rows if row["mask"] == mask]
            axis.plot(
                [row["threshold"] for row in points],
                [row[column] if row[column] is not None else np.nan for row in points],
                marker=".",
                linewidth=1.5,
                label=label,
            )
        axis.grid(alpha=0.25)
        if column in ("val_coverage", "val_tile_fraction"):
            axis.yaxis.set_major_formatter(PercentFormatter(1))
    grid[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle(
        "L2 mask thresholds and validation performance\n"
        "Dashed line = all tiles · dotted line = source tissue floor · empty bags use the baseline score"
    )
    fig.savefig(path, dpi=165)
    plt.close(fig)


def run(config_path: Path, output: Path, scratch: Path, workers: int):
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("Expected at least one pool worker")
    config = json.loads(config_path.read_text())
    thresholds = np.asarray(config["thresholds"], dtype=np.float64)
    if not np.array_equal(thresholds, np.arange(5, 101, 5) / 100):
        raise ValueError("Expected the locked 0.05 threshold grid")
    roster = load_reference_roster(config)
    mapping = Path(config["mapping_path"])
    if file_digest(mapping) != config["mapping_sha256"]:
        raise ValueError("Mapping checksum mismatch")
    membership = load_membership(mapping, labels="dev")
    slides = [membership[slide_id] for slide_id in sorted(roster)]
    splits = np.array([slide.split for slide in slides])
    target = np.asarray([slide.target for slide in slides], dtype=np.float64)
    if (
        not np.isfinite(target).all()
        or any(
            (slide.split, slide.record_num)
            != (roster[slide.slide_id]["split"], roster[slide.slide_id]["record_num"])
            for slide in slides
        )
        or {split: int(np.count_nonzero(splits == split)) for split in SPLITS}
        != config["counts"]
    ):
        raise ValueError("The sealed development roster and mapping disagree")
    if set(config["embeddings"]) != set(SPLITS):
        raise ValueError("Only train and validation embedding artifacts are allowed")
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    archives = {split: Archive.open(config["embeddings"][split]) for split in SPLITS}
    if any(slide.slide_id not in archives[slide.split].files for slide in slides):
        raise ValueError("An embedding archive is missing a sealed development bag")
    scan = load_scores(
        config["scores"],
        set(roster),
        2,
        config["stride"],
        scratch,
        score_columns=SCORE_COLUMNS,
    )
    arm_keys = [
        ("all_tiles", None),
        *((mask, float(t)) for mask in MASKS for t in thresholds),
    ]
    features = np.empty((len(arm_keys), len(slides), config["width"]), dtype=np.float32)
    counts = np.empty(features.shape[:2], dtype=np.int64)
    process = partial(
        pool_slide,
        archives=archives,
        scan=scan,
        stride=config["stride"],
        width=config["width"],
        thresholds=thresholds,
        scratch=scratch,
    )
    tasks = [(i, slide.slide_id, slide.split) for i, slide in enumerate(slides)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (means, sizes) in enumerate(pool.map(process, tasks)):
            features[:, i], counts[:, i] = means, sizes
            if (i + 1) % 100 == 0 or i + 1 == len(slides):
                print(f"Pooled {i + 1}/{len(slides)} development bags", flush=True)
    del scan, process
    folds = np.array([roster[slide.slide_id]["fold"] for slide in slides])
    families = np.array([canonical_family(slide.record_num) for slide in slides])
    rows, weights, fit_count, fold_counts = paired_results(
        features, counts, target, splits, folds, families, arm_keys, config["alpha"]
    )
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        stage = Path(temp)
        with (stage / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(stage / "ridge_weights.npz", **weights)
        plot(rows, stage / "validation_curves.png", config["tissue_floor"])
        write_json(
            stage / "receipt.json",
            {
                "experiment": config["experiment"],
                "config_sha256": file_digest(config_path),
                "embedding_inventories": {
                    split: digest(archive.files) for split, archive in archives.items()
                },
                "roster_counts": config["counts"],
                "validation_fit_slides": fit_count,
                "oof_fold_fit_slides": fold_counts,
                "planned_threshold_arms": len(arm_keys) - 1,
                "fitted_models_including_baseline": len(weights),
                "scored_arms_including_baseline": sum(
                    row["status"] == "scored" for row in rows
                ),
                "artifacts": {
                    file.name: file_digest(file) for file in sorted(stage.iterdir())
                },
            },
        )
        os.rename(stage, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.config, args.output, args.scratch, args.workers)


if __name__ == "__main__":
    main()
