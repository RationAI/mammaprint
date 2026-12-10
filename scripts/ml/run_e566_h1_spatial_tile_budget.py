"""Compare spatially balanced and random 1,000-tile H1 slide means."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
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
    draw_digest,
    open_archives,
    paired_contrast,
    refuse_unpublished,
    score_cohorts,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E566"
ARMS = ("full", "random_1000", "spatial_1000")
FULL, RANDOM, SPATIAL = ARMS
CAP = 1000
CELL_WIDTH = 8 * STRIDE
SAMPLE_SEED = 20261210
WIDTH = WIDTHS["h_optimus_1"]
COLUMNS = ("x", "y", "embedding")


def sample_tiles(xy, slide):
    """Choose one tile per occupied cell per round until the cap is filled."""
    cells = np.unique(xy // CELL_WIDTH, axis=0, return_inverse=True)[1]
    all_tiles = np.arange(len(xy))
    if len(xy) <= CAP:
        return (all_tiles, all_tiles, all_tiles), cells
    key = hashlib.sha256(f"{EXPERIMENT}:{SAMPLE_SEED}:{slide}".encode()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(key, "little")))
    priority = rng.permutation(len(xy))
    # Group tiles by cell while preserving the random priority within each cell.
    by_cell = priority[np.argsort(cells[priority], kind="stable")]
    _, starts, counts = np.unique(cells[by_cell], return_index=True, return_counts=True)
    round_number = all_tiles - np.repeat(starts, counts)
    cell_priority = rng.permutation(len(counts))
    order = np.lexsort((cell_priority[cells[by_cell]], round_number))
    return (
        all_tiles,
        np.sort(priority[:CAP]),
        np.sort(by_cell[order[:CAP]]),
    ), cells


def pool_slide(table, slide):
    check_embedding_schema(table.schema, WIDTH)
    xy = coordinates(table, STRIDE, "H1 Residual90 bag")
    if not len(xy):
        raise ValueError("An H1 Residual90 bag is empty")
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    xy = xy[order]
    vectors = _matrix(table["embedding"].combine_chunks(), WIDTH)[order]
    selections, cells = sample_tiles(xy, slide)
    full_mean = vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
    means = [full_mean]
    for selection in selections[1:]:
        means.append(
            full_mean
            if len(selection) == len(xy)
            else vectors[selection].mean(axis=0, dtype=np.float64).astype(np.float32)
        )
    cell_counts = [len(np.unique(cells[index])) for index in selections]
    return np.stack(means), xy, cell_counts


def summarize(target, families, scores, expected):
    if not all(np.isfinite(score).all() for score in scores.values()):
        raise ValueError("A sampling arm omitted an assessment slide")
    metrics = {arm: arm_metrics(target, score) for arm, score in scores.items()}
    replay = {
        name: abs(metrics[FULL][name] - value) for name, value in expected.items()
    }
    if not all(delta <= TOL for delta in replay.values()):
        raise ValueError("The full-bag baseline did not replay E563")
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    strong = target <= -STRONG
    contrasts = {}
    for candidate, reference in ((SPATIAL, RANDOM), (SPATIAL, FULL), (RANDOM, FULL)):
        candidate_miss, reference_miss = scores[candidate] >= 0, scores[reference] >= 0
        contrasts[f"{candidate}_minus_{reference}"] = paired_contrast(
            target, scores[candidate], scores[reference], draws
        ) | {
            "strong_high_risk_misses_corrected": int(
                (strong & reference_miss & ~candidate_miss).sum()
            ),
            "strong_high_risk_misses_introduced": int(
                (strong & ~reference_miss & candidate_miss).sum()
            ),
        }
    return {
        "slides": len(target),
        "families": len(set(families)),
        "bootstrap_draw_sha256": draw_digest(draws),
        "baseline_replay_absolute_differences": replay,
        "arm_metrics": metrics,
        "paired_family_bootstrap": contrasts,
    }


def run(config, scratch):
    spec = config["archive"]
    refuse_unpublished({"h1_residual90": spec})
    if config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Expected the pinned development roster")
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
    if any(len(scopes[name]) != count for name, count in SPLIT_COUNTS.items()) or (
        not np.isfinite(target).all()
    ):
        raise ValueError("Unexpected development coverage")
    archives, receipts = open_archives(spec, roster)
    if receipts != spec["inventory"]:
        raise ValueError("An E563 archive inventory changed")

    def one(slide):
        archive = archives[roster[slide]["split"]]
        return pool_slide(archive.table(slide, scratch, list(COLUMNS)), slide)

    features = np.empty((len(ARMS), len(slides), WIDTH), dtype=np.float32)
    tile_counts = np.empty(len(slides), dtype=np.int64)
    cell_counts = np.empty((len(slides), len(ARMS)), dtype=np.int64)
    hashes = {split: hashlib.sha256() for split in scopes}
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for start in range(0, len(slides), 4 * POOL_WORKERS):
            batch = slides[start : start + 4 * POOL_WORKERS]
            for i, (means, xy, cells) in enumerate(pool.map(one, batch), start):
                features[:, i] = means
                tile_counts[i] = len(xy)
                cell_counts[i] = cells
                digest = hashes[splits[i]]
                digest.update(np.asarray((len(xy),), dtype="<i8").tobytes())
                digest.update(xy.astype("<i8", copy=False).tobytes())
    coverage = {}
    for split, rows in scopes.items():
        counts = tile_counts[rows]
        baseline_tiles = int(counts.sum())
        digest = hashes[split].hexdigest()
        if {"tiles": baseline_tiles, "sha256": digest} != config["coordinates"][split]:
            raise ValueError(
                "The H1 Residual90 coordinates differ from the pinned witness"
            )
        capped_tiles = int(np.minimum(counts, CAP).sum())
        coverage[split] = {
            "slides": len(rows),
            "slides_with_more_than_cap": int((counts > CAP).sum()),
            "full_tiles": baseline_tiles,
            "tiles_per_capped_arm": capped_tiles,
            "retained_fraction_per_capped_arm": capped_tiles / baseline_tiles,
            "occupied_cell_total": {
                arm: int(cell_counts[rows, i].sum()) for i, arm in enumerate(ARMS)
            },
            "full_coordinate_sets_sha256": digest,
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
        "tile_cap": CAP,
        "cell_width_level_pixels": CELL_WIDTH,
        "sampling_seed": SAMPLE_SEED,
        "coverage": coverage,
        "archive_inputs": receipts,
        "test_inputs": [],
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
    result = run(json.loads(args.config.read_bytes()), args.scratch)
    print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
