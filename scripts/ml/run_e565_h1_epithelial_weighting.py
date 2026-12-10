"""Compare epithelial weighting and a matched shuffle on H1 L1 CM5 Residual90."""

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
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import coordinates
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import (
    COHORTS,
    DRAWS,
    POOL_WORKERS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRIDE,
    STRONG,
    TOL,
    WIDTHS,
    arm_metrics,
    check_embedding_schema,
    open_archives,
    paired_contrast,
    refuse_unpublished,
    score_cohorts,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E565"
MASK_COLUMNS = ("residual_overlap", "epithelium_overlap")
COLUMNS = ("x", "y", "embedding", *MASK_COLUMNS)
ARMS = ("uniform", "epithelial_weighted", "permuted_weights")
UNIFORM, WEIGHTED, PERMUTED = ARMS
RANDOM_SEED = 20261210
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
PARENT_TILES = {"train": 4_156_719, "val": 874_536}
RESIDUAL_TILES = {"train": 4_132_220, "val": 870_352}
# Matched H1/PARSE aggregate, sorted coordinates within each sorted split roster.
RESIDUAL_COORDINATES = {
    "train": "1519444c284a380499a2340ad44106e0e4f5ed2bd94d8199c1b5d9dfd68b2f50",
    "val": "23538b4debd042cca42a837c6dda54aea3b7353fb6916f9f79946fe4dcfa9734",
}
WIDTH = WIDTHS["h_optimus_1"]


def pool_slide(table, slide):
    """Share the clean tiles and weight distribution across the two weighted arms."""
    check_embedding_schema(table.schema, WIDTH)
    xy = coordinates(table, STRIDE, "H1 bag")
    overlaps = []
    for name in MASK_COLUMNS:
        if table.schema.names.count(name) != 1:
            raise ValueError(f"Missing or ambiguous {name} field")
        column = table[name].combine_chunks()
        if column.type != pa.float64() or column.null_count:
            raise ValueError(f"Expected non-null float64 {name}")
        values = column.to_numpy()
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"Expected finite {name} values in [0, 1]")
        overlaps.append(values)
    residual, epithelial = overlaps
    kept = np.flatnonzero(residual > 0.90)
    if not len(kept):
        raise ValueError("An H1 bag has no Residual90 tiles")
    clean_xy = xy[kept]
    kept = kept[np.lexsort((clean_xy[:, 1], clean_xy[:, 0]))]
    vectors = _matrix(table["embedding"].combine_chunks(), WIDTH)[kept]
    weights = 0.5 + 0.5 * epithelial[kept]
    key = hashlib.sha256(f"{RANDOM_SEED}:{slide}".encode()).digest()
    shuffled = np.random.default_rng(int.from_bytes(key, "little")).permutation(weights)
    means = (
        vectors.mean(axis=0, dtype=np.float64),
        np.average(vectors, axis=0, weights=weights),
        np.average(vectors, axis=0, weights=shuffled),
    )
    return np.stack(means).astype(np.float32), len(xy), xy[kept]


def summarize(target, families, scores, expected):
    if not all(np.isfinite(score).all() for score in scores.values()):
        raise ValueError("A scoring arm did not predict every assessment slide")
    metrics = {arm: arm_metrics(target, score) for arm, score in scores.items()}
    replay = {
        metric: abs(metrics[UNIFORM][metric] - expected[metric])
        for metric in ("auroc", "index_mae")
    }
    if not all(delta <= TOL for delta in replay.values()):
        raise ValueError("The uniform Residual90 arm did not replay E563")
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    high_risk = target <= -STRONG
    weighted_miss = scores[WEIGHTED] >= 0
    comparisons = {}
    for reference in (UNIFORM, PERMUTED):
        reference_miss = scores[reference] >= 0
        comparisons[f"{WEIGHTED}_minus_{reference}"] = paired_contrast(
            target, scores[WEIGHTED], scores[reference], draws
        ) | {
            "strong_high_risk_misses_corrected": int(
                (high_risk & reference_miss & ~weighted_miss).sum()
            ),
            "strong_high_risk_misses_introduced": int(
                (high_risk & ~reference_miss & weighted_miss).sum()
            ),
        }
    return {
        "slides": len(target),
        "families": len(set(families)),
        "baseline_replay_absolute_differences": replay,
        "arm_metrics": metrics,
        "paired_family_bootstrap": comparisons,
    }


def run(config, scratch):
    spec = config["archive"]
    refuse_unpublished({"h1_cm5_parent": spec})
    if (
        config["reference_roster"]["sha256"] != ROSTER_SHA256
        or config["data_mapping"]["sha256"] != MAPPING_SHA256
    ):
        raise ValueError("Expected the pinned development roster and mapping")
    roster = load_reference_roster(config)
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    slides = sorted(roster)
    splits = np.array([roster[s]["split"] for s in slides])
    records = [roster[s]["record_num"] for s in slides]
    families = np.array([canonical_family(record) for record in records])
    folds = np.array([roster[s]["fold"] for s in slides])
    if any(
        s not in mapping or mapping[s].split != split or mapping[s].record_num != record
        for s, split, record in zip(slides, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in slides], dtype=np.float64)
    scopes = {name: np.flatnonzero(splits == name) for name in SPLIT_COUNTS}
    if {
        name: len(rows) for name, rows in scopes.items()
    } != SPLIT_COUNTS or not np.isfinite(target).all():
        raise ValueError("Unexpected development coverage")
    archives, receipts = open_archives(spec, roster)
    if receipts != spec["inventory"]:
        raise ValueError("The H1 CM5 parent archive inventory changed")

    def one(slide):
        archive = archives[roster[slide]["split"]]
        return pool_slide(archive.table(slide, scratch, list(COLUMNS)), slide)

    features = np.empty((len(ARMS), len(slides), WIDTH), dtype=np.float32)
    counts = {name: np.zeros(2, dtype=np.int64) for name in scopes}
    hashes = {name: hashlib.sha256() for name in scopes}
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for start in range(0, len(slides), 4 * POOL_WORKERS):
            batch = slides[start : start + 4 * POOL_WORKERS]
            for i, (means, parent, clean) in enumerate(pool.map(one, batch), start):
                split = splits[i]
                features[:, i] = means
                counts[split] += (parent, len(clean))
                hashes[split].update(np.asarray((len(clean),), dtype="<i8").tobytes())
                hashes[split].update(clean.astype("<i8", copy=False).tobytes())
    coverage = {}
    for name in scopes:
        parent, residual = map(int, counts[name])
        digest = hashes[name].hexdigest()
        if (
            parent != PARENT_TILES[name]
            or residual != RESIDUAL_TILES[name]
            or digest != RESIDUAL_COORDINATES[name]
        ):
            raise ValueError("The H1 Residual90 tiles differ from the pinned witness")
        coverage[name] = {
            "parent_tiles": parent,
            "residual90_tiles_each_arm": residual,
            "residual90_coordinate_sets_sha256": digest,
        }

    train, val = scopes["train"], scopes["val"]
    with threadpool_limits(limits=POOL_WORKERS, user_api="blas"):
        predictions = {
            arm: score_cohorts(matrix, target, families, folds, train, val)
            for arm, matrix in zip(ARMS, features, strict=True)
        }
    return {
        "experiment": EXPERIMENT,
        "primary_cohort": COHORTS[0],
        "coverage": coverage,
        "archive_inputs": receipts,
        "random_seed": RANDOM_SEED,
        "validation_fit_slides": len(purged_indices(families, train, val)),
        "cohorts": {
            name: summarize(
                target[rows],
                families[rows],
                {arm: scores[name] for arm, scores in predictions.items()},
                config["baseline"][name],
            )
            for name, rows in zip(COHORTS, (train, val), strict=True)
        },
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
