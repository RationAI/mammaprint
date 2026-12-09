"""Fit L2 mean-pooled ridge models under independently applied tile filters."""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched, product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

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


SINGLE_MASKS = ("tissue", "epithelium", "cancer")
COMBINED_MASKS = ("and", "or")
SCORE_COLUMNS = tuple(f"{name}_overlap" for name in SINGLE_MASKS)
SPLITS = ("train", "val")


def bucket_totals(vectors, bins, size):
    """Reduce each disjoint bucket once, accumulating in float64."""
    counts = np.bincount(bins, minlength=size)
    offsets = np.r_[0, counts.cumsum()]
    order = np.argsort(bins, kind="stable")
    sums = np.zeros((size, vectors.shape[1]), dtype=np.float64)
    for i in np.flatnonzero(counts):
        sums[i] = vectors[order[offsets[i] : offsets[i + 1]]].sum(
            axis=0, dtype=np.float64
        )
    return sums, counts


def suffix_grid(values):
    return values[::-1, ::-1].cumsum(axis=0).cumsum(axis=1)[::-1, ::-1]


def arm_keys(thresholds):
    levels = thresholds.tolist()
    return [
        ("all_tiles", None, None, None),
        *(
            (
                mask,
                t,
                t if mask == "epithelium" else None,
                t if mask == "cancer" else None,
            )
            for mask in SINGLE_MASKS
            for t in levels
        ),
        *(
            (mask, None, e, c)
            for mask in COMBINED_MASKS
            for e, c in product(levels, repeat=2)
        ),
    ]


def pooled_thresholds(vectors, scores, thresholds):
    """Pool the three individual masks and both full two-cutoff grids."""
    if (
        not len(vectors)
        or not np.isfinite(scores).all()
        or ((scores < -1e-8) | (scores > 1 + 1e-8)).any()
    ):
        raise ValueError("Expected a nonempty bag and finite mask scores in [0, 1]")
    # Equal scores belong to the lower bucket for a strict > cutoff.
    tissue, epithelium, cancer = np.searchsorted(
        thresholds, np.clip(scores, 0, 1), side="left"
    ).T
    size = len(thresholds) + 1
    width = vectors.shape[1]
    tissue_sums, tissue_counts = bucket_totals(vectors, tissue, size)
    joint_sums, joint_counts = bucket_totals(
        vectors, epithelium * size + cancer, size * size
    )

    def assemble(tissue_bins, joint_bins):
        joint = suffix_grid(joint_bins)
        epi, ca, both = joint[1:, 0], joint[0, 1:], joint[1:, 1:]
        either = epi[:, None] + ca[None, :] - both
        shape = tissue_bins.shape[1:]
        return np.concatenate(
            (
                joint[0, :1],
                tissue_bins[::-1].cumsum(axis=0)[::-1][1:],
                epi,
                ca,
                both.reshape(-1, *shape),
                either.reshape(-1, *shape),
            )
        )

    counts = assemble(tissue_counts, joint_counts.reshape(size, size))
    sums = assemble(tissue_sums, joint_sums.reshape(size, size, width))
    means = np.divide(
        sums,
        counts[:, None],
        out=np.zeros_like(sums, dtype=np.float32),
        where=counts[:, None] > 0,
    )
    return means, counts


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
    for i, ((mask, threshold, epithelial_cutoff, cancer_cutoff), x, n) in enumerate(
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
        if mask in COMBINED_MASKS:
            name = f"{mask}_e{epithelial_cutoff:.2f}_c{cancer_cutoff:.2f}"
        else:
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
            "epithelium_threshold": epithelial_cutoff,
            "cancer_threshold": cancer_cutoff,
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
        if (i + 1) % 50 == 0 or i + 1 == len(arm_keys):
            print(f"Evaluated {i + 1}/{len(arm_keys)} settings", flush=True)
    return rows, weights, len(fit), [len(eligible) for eligible, _ in groups]


def plot(rows, directory, thresholds, tissue_floor):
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
    for (column, title), axis in zip(panels, grid.flat, strict=True):
        axis.set(title=title, xlabel="Minimum mask score (strict >)")
        axis.axhline(rows[0][column], color="0.5", linestyle="--", linewidth=1)
        axis.axvline(tissue_floor, color="0.7", linestyle=":", linewidth=1)
        for mask in SINGLE_MASKS:
            points = [row for row in rows if row["mask"] == mask]
            axis.plot(
                [row["threshold"] for row in points],
                [row[column] if row[column] is not None else np.nan for row in points],
                marker=".",
                linewidth=1.5,
                label=mask.capitalize(),
            )
        axis.grid(alpha=0.25)
        if column in ("val_coverage", "val_tile_fraction"):
            axis.yaxis.set_major_formatter(PercentFormatter(1))
    grid[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle(
        "L2 mask thresholds and validation performance\n"
        "Dashed line = all tiles · dotted line = source tissue floor · empty bags use the baseline score"
    )
    fig.savefig(directory / "validation_curves.png", dpi=165)
    plt.close(fig)

    fig, grid = plt.subplots(2, 4, figsize=(18, 8), layout="constrained")
    ticks = thresholds[[0, 4, 9, 14, 19]]
    half_step = (thresholds[1] - thresholds[0]) / 2
    bounds = (thresholds[0] - half_step, thresholds[-1] + half_step)
    for j, (column, title) in enumerate(panels):
        grids = [
            np.asarray(
                [row[column] for row in rows if row["mask"] == mask], dtype=float
            )
            .reshape(len(thresholds), len(thresholds))
            .T
            for mask in COMBINED_MASKS
        ]
        finite = np.concatenate([matrix[np.isfinite(matrix)] for matrix in grids])
        is_fraction = column in ("val_coverage", "val_tile_fraction")
        low, high = (0, 1)
        if not is_fraction and finite.size:
            low, high = (finite.min(), finite.max())
            if low == high:
                low, high = low - 0.001, high + 0.001
        for i, (mask, values) in enumerate(zip(COMBINED_MASKS, grids, strict=True)):
            axis = grid[i, j]
            dim = axis.imshow(
                np.ma.masked_invalid(values),
                origin="lower",
                extent=(*bounds, *bounds),
                interpolation="nearest",
                vmin=low,
                vmax=high,
                cmap="viridis_r" if column.endswith("_mae") else "viridis",
            )
            axis.set(
                title=f"{mask.upper()} · {title}",
                xlabel="Epithelium cutoff",
                ylabel="Cancer cutoff",
                xticks=ticks,
                yticks=ticks,
                facecolor="#e8e8e8",
            )
        bar = fig.colorbar(dim, ax=grid[:, j], shrink=0.85)
        if is_fraction:
            bar.ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle(
        "Independent L2 epithelium and cancer cutoffs\n"
        "Empty bags use the all-tile model · Gray cells have no scored comparison"
    )
    fig.savefig(directory / "combined_mask_heatmaps.png", dpi=165)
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
    if config["combined_grid"] != "cartesian":
        raise ValueError("Expected independent combined-mask cutoffs")
    started = perf_counter()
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
    arms = arm_keys(thresholds)
    features = np.empty((len(arms), len(slides), config["width"]), dtype=np.float32)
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
        for batch in batched(tasks, 4 * workers):
            batch_indices = (item[0] for item in batch)
            for i, (means, sizes) in zip(
                batch_indices, pool.map(process, batch), strict=True
            ):
                features[:, i], counts[:, i] = means, sizes
                if (i + 1) % 100 == 0 or i + 1 == len(slides):
                    print(f"Pooled {i + 1}/{len(slides)} development bags", flush=True)
    del scan, process
    fit_started = perf_counter()
    folds = np.array([roster[slide.slide_id]["fold"] for slide in slides])
    families = np.array([canonical_family(slide.record_num) for slide in slides])
    rows, weights, fit_count, fold_counts = paired_results(
        features, counts, target, splits, folds, families, arms, config["alpha"]
    )
    fit_seconds = perf_counter() - fit_started
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        stage = Path(temp)
        with (stage / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(stage / "ridge_weights.npz", **weights)
        plot(rows, stage, thresholds, config["tissue_floor"])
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
                "planned_threshold_arms": len(arms) - 1,
                "input_and_pool_seconds": fit_started - started,
                "fit_and_score_seconds": fit_seconds,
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
