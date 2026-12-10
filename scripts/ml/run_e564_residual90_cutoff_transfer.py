"""Transfer a fixed L1 mask cutoff to matched CM5 Residual90 encoder bags."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, load_membership
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import SCORE_COLUMNS, coordinates
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import (
    COHORTS,
    DRAWS,
    POOL_WORKERS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRIDE,
    TOL,
    WIDTHS,
    arm_metrics,
    check_embedding_schema,
    open_archives,
    paired_contrast,
    refuse_unpublished,
    ridge_scores,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E564"
ENCODERS = {"h1_residual90": "h_optimus_1", "virchow2_residual90": "virchow2"}
MASKS = ("cm5", "cancer_085", "and_095_085", "count_matched_random")
BASELINE, CANCER, AND, RANDOM = MASKS
BLEND = "cm5_and_equal_score_blend"
EPITHELIUM_CUTOFF = 0.95
CANCER_CUTOFF = 0.85
RANDOM_SEED = 20261210
TILE_COUNTS = {"train": 4_132_220, "val": 870_352}


def pool_slide(h1_table, virchow_table, slide):
    """Align the Virchow2 mask scores by coordinate and pool both encoders."""
    tables = {"h1_residual90": h1_table, "virchow2_residual90": virchow_table}
    vectors, ordered, positions = {}, {}, {}
    for arm, table in tables.items():
        width = WIDTHS[ENCODERS[arm]]
        check_embedding_schema(table.schema, width)
        xy = coordinates(table, STRIDE, arm)
        order = np.lexsort((xy[:, 1], xy[:, 0]))
        ordered[arm] = xy[order]
        positions[arm] = order
        vectors[arm] = _matrix(table["embedding"].combine_chunks(), width)[order]
        if not len(xy):
            raise ValueError("The reference bag is empty")
    if not np.array_equal(*ordered.values()):
        raise ValueError("The E563 encoder bags have different tile coordinates")
    columns = [virchow_table[name].combine_chunks() for name in SCORE_COLUMNS]
    if any(column.type != pa.float64() or column.null_count for column in columns):
        raise ValueError("Expected the saved float64 mask scores")
    scores = np.column_stack([column.to_numpy() for column in columns])
    if not np.isfinite(scores).all() or ((scores < -1e-8) | (scores > 1 + 1e-8)).any():
        raise ValueError("Expected finite mask scores in [0, 1]")
    epithelium, cancer = scores[positions["virchow2_residual90"]].T
    cancer_only = np.flatnonzero(cancer > CANCER_CUTOFF)
    both = cancer_only[epithelium[cancer_only] > EPITHELIUM_CUTOFF]
    key = hashlib.sha256(f"{RANDOM_SEED}:{slide}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key, "little"))
    random = rng.permutation(len(scores))[: len(both)]
    tiles = (np.arange(len(scores)), cancer_only, both, random)
    counts = np.asarray([len(indices) for indices in tiles])
    means = {}
    for arm, matrix in vectors.items():
        means[arm] = np.zeros((len(MASKS), matrix.shape[1]), dtype=np.float32)
        for i, indices in enumerate(tiles):
            if len(indices):
                means[arm][i] = matrix[indices].mean(axis=0, dtype=np.float64)
    return means, counts


def predict_partition(grams, counts, target, fit, held):
    """Fit each cutoff from covered training bags and fall back on CM5."""
    baseline = ridge_scores(grams[0], target, fit, held)
    predictions = {BASELINE: baseline}
    for mask, gram, count in zip(MASKS[1:], grams[1:], counts.T[1:], strict=True):
        covered = count[held] > 0
        eligible = fit[count[fit] > 0]
        if len(eligible) < 2:
            raise ValueError("Too few covered training bags for a fixed cutoff")
        prediction = baseline.copy()
        if covered.any():
            prediction[covered] = ridge_scores(gram, target, eligible, held[covered])
        predictions[mask] = prediction
    predictions[BLEND] = 0.5 * (baseline + predictions[AND])
    return predictions


def evaluate(features, counts, target, families, folds, train, val):
    matrix = features.astype(np.float64)
    grams = matrix @ matrix.swapaxes(-1, -2)
    oof = {arm: np.full(len(target), np.nan) for arm in (*MASKS, BLEND)}
    for _, fit, held in cross_validation(train, folds, families, target):
        for arm, score in predict_partition(grams, counts, target, fit, held).items():
            oof[arm][held] = score
    grouped = {arm: score[train] for arm, score in oof.items()}
    if not all(np.isfinite(score).all() for score in grouped.values()):
        raise ValueError("An original fold is missing predictions")
    val_fit = purged_indices(families, train, val)
    return grouped, predict_partition(grams, counts, target, val_fit, val)


def run(config, scratch):
    specs = config["arms"]
    refuse_unpublished(specs)
    if (
        specs.keys() != ENCODERS.keys()
        or config["reference_roster"]["sha256"] != ROSTER_SHA256
    ):
        raise ValueError(
            "Expected the two E563 encoder arms and pinned development roster"
        )
    roster = load_reference_roster(config)
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    slides = sorted(roster)
    splits = np.array([roster[s]["split"] for s in slides])
    records = [roster[s]["record_num"] for s in slides]
    families = np.array([canonical_family(record) for record in records])
    folds = np.array([roster[s]["fold"] for s in slides])
    if any(
        mapping[s].split != split or mapping[s].record_num != record
        for s, split, record in zip(slides, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in slides], dtype=np.float64)
    scopes = {name: np.flatnonzero(splits == name) for name in SPLIT_COUNTS}
    if {
        name: len(rows) for name, rows in scopes.items()
    } != SPLIT_COUNTS or not np.isfinite(target).all():
        raise ValueError("Unexpected development coverage")
    archives, receipts = {}, {}
    for arm, spec in specs.items():
        archives[arm], receipts[arm] = open_archives(spec, roster)
        if receipts[arm] != spec["inventory"]:
            raise ValueError("An E563 archive inventory changed")

    def one(slide):
        split = roster[slide]["split"]
        fields = ["x", "y", "embedding"]
        h1 = archives["h1_residual90"][split].table(slide, scratch, fields)
        v2 = archives["virchow2_residual90"][split].table(
            slide, scratch, [*fields, *SCORE_COLUMNS]
        )
        return pool_slide(h1, v2, slide)

    features = {
        arm: np.empty((len(MASKS), len(slides), WIDTHS[encoder]), dtype=np.float32)
        for arm, encoder in ENCODERS.items()
    }
    counts = np.empty((len(slides), len(MASKS)), dtype=np.int64)
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        # Submit bounded batches so completed pools cannot accumulate behind a slow read.
        for start in range(0, len(slides), 4 * POOL_WORKERS):
            for i, (means, counts_row) in enumerate(
                pool.map(one, slides[start : start + 4 * POOL_WORKERS]), start
            ):
                for arm, matrix in means.items():
                    features[arm][:, i] = matrix
                counts[i] = counts_row
    coverage = {}
    for name, rows in scopes.items():
        n_tiles = counts[rows, 0].sum()
        if n_tiles != TILE_COUNTS[name]:
            raise ValueError("Residual90 tile totals differ from E563")
        coverage[name] = {
            arm: {
                "slides_with_tiles": int(np.count_nonzero(counts[rows, i])),
                "tiles": int(counts[rows, i].sum()),
                "retained_fraction": float(counts[rows, i].sum() / n_tiles),
            }
            for i, arm in enumerate(MASKS)
        }

    cohorts = {name: {} for name in COHORTS}
    with threadpool_limits(limits=POOL_WORKERS):
        for arm, matrix in features.items():
            predictions = evaluate(
                matrix, counts, target, families, folds, scopes["train"], scopes["val"]
            )
            for name, rows, scores in zip(
                COHORTS, scopes.values(), predictions, strict=True
            ):
                y = target[rows]
                metrics = {
                    mask: arm_metrics(y, score) for mask, score in scores.items()
                }
                for metric, expected in specs[arm]["baseline"][name].items():
                    if abs(metrics[BASELINE][metric] - expected) > TOL:
                        raise ValueError("An unfiltered reference did not replay E563")
                draws = stratified_record_draws(y >= 0, families[rows], DRAWS, SEED)
                pairs = [(mask, BASELINE) for mask in scores if mask != BASELINE]
                pairs.extend(((AND, CANCER), (AND, RANDOM), (BLEND, AND)))
                cohorts[name][arm] = {
                    "metrics": metrics,
                    "paired_family_bootstrap": {
                        f"{candidate}_minus_{reference}": paired_contrast(
                            y, scores[candidate], scores[reference], draws
                        )
                        for candidate, reference in pairs
                    },
                }
    return {
        "experiment": EXPERIMENT,
        "primary_cohort": COHORTS[0],
        "coverage": coverage,
        "cohorts": cohorts,
        "archive_inputs": receipts,
        "validation_fit_slides": len(
            purged_indices(families, scopes["train"], scopes["val"])
        ),
        "random_seed": RANDOM_SEED,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    report = run(json.loads(args.config.read_bytes()), args.scratch)
    print(json.dumps(report, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
