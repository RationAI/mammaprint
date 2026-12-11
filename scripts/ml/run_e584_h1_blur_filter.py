"""Drop low-sharpness tiles from the H1 L1 CM5 residual90 bags and refit E563 (E584 stage 2).

Order of work, fixed by the preregistration:

1. Label-blind calibration. The stage-1 Laplacian-variance tables are read for the
   1,732 development slides and their coordinates are checked against the pinned
   residual90 witness. The absolute floor is the 5th percentile of the pooled
   training-tile variance, clipped to [300, 500]. Each slide drops its lowest 10%
   (floor of 0.1 x n tiles, ties by x then y) plus every tile strictly below the
   floor. A slide that would lose every tile keeps its E563 bag. Five count-matched
   random removals per slide are drawn with fixed seeds. If the floor alone would
   remove more than 20% of training tiles beyond the per-slide 10%, the run stops
   here and reports the calibration without reading any label.
2. Pooling. The E563 H1 residual90 bags are read once. Every bag must hold exactly
   the scored coordinates. Each arm is the mean of its kept tile vectors.
3. Labels and scoring. The full-bag arm must replay the recorded E563 grouped OOF
   and validation AUROC and MAE to 1e-10 before any other arm is scored. Then the
   filtered and random arms are fitted with the E563 recipe and compared on paired
   family bootstraps (2,000 draws, seed 20261205).

The test split is never opened. The aggregate holds no slide identifiers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _local_dir,
    _matrix,
    _staged_file,
    digest,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.fit_magnification_mask_screen import auc_draws, stratified_record_draws
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates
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


EXPERIMENT = "E584"
# Stage-1 identity, repeated here to keep the Job payload under its size cap.
# tests/test_e584_h1_blur_filter.py checks they equal the stage-1 worker's values.
WORKFLOW = "e584-l1-cm5-residual90-laplacian-variance"
SELECTION_DIGEST = "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
SCORE_SCHEMA = pa.schema(
    [
        ("x", pa.int64()),
        ("y", pa.int64()),
        ("laplacian_variance", pa.float64()),
        ("gray_mean", pa.float64()),
    ]
)
WIDTH = WIDTHS["h_optimus_1"]
COLUMNS = ("x", "y", "embedding")
RELATIVE_FRACTION = 0.10
FLOOR_QUANTILE = 0.05
FLOOR_RANGE = (300.0, 500.0)
MAX_FLOOR_EXTRA_FRACTION = 0.20
CONTROLS = 5
SAMPLE_SEED = 20261211
FULL, FILTERED = "full", "filtered"
RANDOM = tuple(f"random_{k}" for k in range(1, CONTROLS + 1))
ARMS = (FULL, FILTERED, *RANDOM)
GO_DELTA_AUROC = 0.005
SHARD_URI = re.compile(r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts")


# ------------------------------------------------------------------ scores


def refuse_unpublished_scores(shards: dict) -> None:
    if not shards or any(
        not isinstance(uri, str) or SHARD_URI.fullmatch(uri) is None
        for uri in shards.values()
    ):
        raise ValueError("Stage-1 shard runs are unpublished or unexpected")


def read_score_table(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    table = pq.read_table(path)
    if table.schema.remove_metadata() != SCORE_SCHEMA:
        raise ValueError("Unexpected Laplacian score schema")
    xy = coordinates(table, STRIDE, "Laplacian score table")
    if not len(xy) or not np.array_equal(np.lexsort((xy[:, 1], xy[:, 0])), np.arange(len(xy))):
        raise ValueError("Score rows must be non-empty and sorted by x then y")
    values = table["laplacian_variance"].to_numpy()
    gray = table["gray_mean"].to_numpy()
    if not (np.isfinite(values).all() and (values >= 0).all() and np.isfinite(gray).all()):
        raise ValueError("Invalid Laplacian scores")
    return xy, values, gray


def load_scores(shards: dict, roster: dict, scratch: Path) -> tuple[dict, dict]:
    """Every development slide from exactly one finished, verified shard."""
    owners, receipts = {}, {}
    for shard, base in sorted(shards.items(), key=lambda item: int(item[0])):
        meta = f"{base}/metadata"
        with _staged_file(meta, _local_dir(meta), "shard_manifest.json", None, scratch) as path:
            manifest = json.loads(path.read_bytes())
            manifest_sha = file_digest(path)
        tags = manifest["tags"]
        if (
            tags["workflow"] != WORKFLOW
            or tags["selection_digest"] != SELECTION_DIGEST
            or tags["roster_sha256"] != ROSTER_SHA256
            or (tags["shard"], tags["shards"]) != (str(shard), str(len(shards)))
        ):
            raise ValueError("A shard manifest has an unexpected identity")
        archive = Archive.open(f"{base}/scores")
        rows = {row["slide_id"]: row for row in manifest["slides"]}
        if set(archive.files) != set(rows) or any(
            archive.files[s]["bytes"] != rows[s]["bytes"] for s in rows
        ):
            raise ValueError("A shard listing differs from its manifest")
        for slide, row in rows.items():
            if slide in owners or slide not in roster or row["split"] != roster[slide]["split"]:
                raise ValueError("Shard slides overlap or leave the development roster")
            owners[slide] = (archive, row)
        receipts[shard] = {
            "slides": len(rows),
            "tiles": sum(row["tiles"] for row in rows.values()),
            "shard_manifest_sha256": manifest_sha,
        }
    if set(owners) != set(roster):
        raise ValueError("The stage-1 shards do not cover the development roster")

    def one(slide):
        archive, row = owners[slide]
        info = archive.files[slide]
        with _staged_file(archive.uri, archive.directory, info["name"], info["bytes"], scratch) as path:
            if file_digest(path) != row["sha256"]:
                raise ValueError("A score file differs from its shard manifest")
            xy, values, gray = read_score_table(path)
        if len(xy) != row["tiles"]:
            raise ValueError("A score file tile count differs from its manifest")
        return xy, values, gray, row["source_format"]

    slides = sorted(roster)
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        loaded = dict(zip(slides, pool.map(one, slides), strict=True))
    return loaded, receipts


def coordinate_digests(slides, splits, xy_by_slide) -> dict:
    """The E565/E566 per-split residual90 coordinate witness."""
    result = {}
    for split in SPLIT_COUNTS:
        h, tiles = hashlib.sha256(), 0
        for slide, s in zip(slides, splits, strict=True):
            if s != split:
                continue
            xy = xy_by_slide[slide]
            h.update(np.asarray((len(xy),), dtype="<i8").tobytes())
            h.update(xy.astype("<i8", copy=False).tobytes())
            tiles += len(xy)
        result[split] = {"tiles": tiles, "sha256": h.hexdigest()}
    return result


# ------------------------------------------------------------------ calibration


def absolute_floor(training_values: np.ndarray) -> dict:
    raw = float(np.quantile(training_values, FLOOR_QUANTILE))
    floor = float(np.clip(raw, *FLOOR_RANGE))
    return {"quantile": FLOOR_QUANTILE, "raw_quantile_value": raw, "floor": floor}


def filter_slide(xy: np.ndarray, values: np.ndarray, floor: float):
    """Keep mask, whether the slide fell back to its full bag, and rule counts."""
    n = len(values)
    order = np.lexsort((xy[:, 1], xy[:, 0], values))
    relative = np.zeros(n, dtype=bool)
    relative[order[: int(np.floor(RELATIVE_FRACTION * n))]] = True
    below = values < floor
    keep = ~(relative | below)
    fallback = not keep.any()
    if fallback:
        keep[:] = True
    return keep, fallback, int(relative.sum()), int(below.sum()), int((below & ~relative).sum())


def random_controls(slide: str, n: int, removed: int) -> list[np.ndarray]:
    """Five count-matched uniform removals with per-slide fixed seeds."""
    masks = []
    for k in range(1, CONTROLS + 1):
        keep = np.ones(n, dtype=bool)
        if removed:
            key = hashlib.sha256(f"{EXPERIMENT}:{SAMPLE_SEED}:{slide}:{k}".encode()).digest()
            rng = np.random.Generator(np.random.PCG64(int.from_bytes(key, "little")))
            keep[rng.choice(n, size=removed, replace=False)] = False
        masks.append(keep)
    return masks


def calibrate(slides, splits, scores) -> tuple[dict, dict]:
    """Fix the floor and every arm's tile selection before any label is read."""
    training = np.concatenate(
        [scores[s][1] for s, split in zip(slides, splits, strict=True) if split == "train"]
    )
    floor = absolute_floor(training)
    selections, stats = {}, {}
    for slide, split in zip(slides, splits, strict=True):
        xy, values, _, fmt = scores[slide]
        keep, fallback, relative, below, extra = filter_slide(xy, values, floor["floor"])
        removed = int((~keep).sum())
        selections[slide] = [keep, *random_controls(slide, len(keep), removed)]
        group = stats.setdefault(split, {}).setdefault(fmt, {
            "slides": 0, "tiles": 0, "removed_tiles": 0, "relative_rule_tiles": 0,
            "below_floor_tiles": 0, "below_floor_only_tiles": 0,
            "slides_with_below_floor_tiles": 0, "slides_losing_over_half": 0,
            "fallback_slides": 0,
        })
        group["slides"] += 1
        group["tiles"] += len(keep)
        group["removed_tiles"] += removed
        group["relative_rule_tiles"] += relative
        group["below_floor_tiles"] += below
        group["below_floor_only_tiles"] += extra
        group["slides_with_below_floor_tiles"] += int(below > 0)
        group["slides_losing_over_half"] += int(removed > len(keep) / 2)
        group["fallback_slides"] += int(fallback)
    coverage = {}
    for split, formats in stats.items():
        totals = {key: sum(g[key] for g in formats.values()) for key in next(iter(formats.values()))}
        coverage[split] = {"all": totals, "by_source_format": formats}
        for group in (totals, *formats.values()):
            group["removed_fraction"] = group["removed_tiles"] / group["tiles"]
            group["below_floor_only_fraction"] = group["below_floor_only_tiles"] / group["tiles"]
        quantiles = {}
        for fmt in formats:
            pooled = np.concatenate([
                scores[s][1] for s, sp in zip(slides, splits, strict=True)
                if sp == split and scores[s][3] == fmt
            ])
            quantiles[fmt] = {
                str(q): float(np.quantile(pooled, q)) for q in (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9)
            }
        coverage[split]["laplacian_variance_quantiles_by_source_format"] = quantiles
    extra = coverage["train"]["all"]["below_floor_only_fraction"]
    h = hashlib.sha256()
    for slide in slides:
        for mask in selections[slide]:
            h.update(np.packbits(mask).tobytes())
    calibration = {
        "rule": (
            "drop the lowest floor(0.10 n) tiles per slide (ties by x then y) and every "
            "tile with variance strictly below the absolute floor; keep the E563 bag "
            "when nothing would remain"
        ),
        "absolute_floor": floor,
        "floor_range": list(FLOOR_RANGE),
        "max_floor_extra_fraction": MAX_FLOOR_EXTRA_FRACTION,
        "training_floor_extra_fraction": extra,
        "calibration_stop": extra > MAX_FLOOR_EXTRA_FRACTION,
        "random_controls": CONTROLS,
        "random_seed": SAMPLE_SEED,
        "selection_masks_sha256": h.hexdigest(),
        "coverage": coverage,
        "labels_read": False,
    }
    return calibration, selections


# ------------------------------------------------------------------ pooling


def pool_slide(table: pa.Table, xy_scored: np.ndarray, masks: list[np.ndarray]):
    check_embedding_schema(table.schema, WIDTH)
    xy = coordinates(table, STRIDE, "H1 Residual90 bag")
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    if not np.array_equal(xy[order], xy_scored):
        raise ValueError("An H1 Residual90 bag differs from its scored coordinates")
    vectors = _matrix(table["embedding"].combine_chunks(), WIDTH)[order]
    full = vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
    means = [full]
    for keep in masks:
        means.append(
            full if keep.all()
            else vectors[keep].mean(axis=0, dtype=np.float64).astype(np.float32)
        )
    return np.stack(means)


# ------------------------------------------------------------------ scoring


def verify_replay(metrics: dict, expected: dict) -> dict:
    replay = {name: abs(metrics[name] - expected[name]) for name in ("auroc", "index_mae")}
    if not all(delta <= TOL for delta in replay.values()):
        raise ValueError(f"The full-bag arm did not replay the E563 witness: {replay}")
    return replay


def directional(target, candidate, reference):
    strong = target <= -STRONG
    c_miss, r_miss = candidate >= 0, reference >= 0
    return {
        "strong_high_risk_misses_corrected": int((strong & r_miss & ~c_miss).sum()),
        "strong_high_risk_misses_introduced": int((strong & ~r_miss & c_miss).sum()),
    }


def control_contrast(target, candidate, controls, draws):
    """Candidate minus the mean of the count-matched random arms, paired per draw."""
    labels = target >= 0
    d_auc = auc_draws(labels, candidate, draws) - np.mean(
        [auc_draws(labels, c, draws) for c in controls], axis=0
    )
    c_err = np.abs(candidate - target)
    r_err = [np.abs(c - target) for c in controls]
    d_mae = np.array([
        c_err[d].mean() - np.mean([e[d].mean() for e in r_err]) for d in draws
    ])
    c_point = arm_metrics(target, candidate)
    r_points = [arm_metrics(target, c) for c in controls]
    return {
        "slides": len(target),
        "delta_auroc": c_point["auroc"] - float(np.mean([p["auroc"] for p in r_points])),
        "delta_auroc_ci": [float(q) for q in np.quantile(d_auc, (0.025, 0.975))],
        "delta_index_mae": c_point["index_mae"]
        - float(np.mean([p["index_mae"] for p in r_points])),
        "delta_index_mae_ci": [float(q) for q in np.quantile(d_mae, (0.025, 0.975))],
        "control_strong_high_risk_misses": [p["strong_high_risk_misses"] for p in r_points],
    }


def summarize(target, families, scores, expected):
    if not all(np.isfinite(score).all() for score in scores.values()):
        raise ValueError("An arm omitted an assessment slide")
    metrics = {arm: arm_metrics(target, score) for arm, score in scores.items()}
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    controls = [scores[arm] for arm in RANDOM]
    return {
        "slides": len(target),
        "families": len(set(families)),
        "bootstrap_draw_sha256": draw_digest(draws),
        "baseline_replay_absolute_differences": verify_replay(metrics[FULL], expected),
        "arm_metrics": metrics,
        "paired_family_bootstrap": {
            "filtered_minus_full": paired_contrast(
                target, scores[FILTERED], scores[FULL], draws
            ) | directional(target, scores[FILTERED], scores[FULL]),
            "filtered_minus_random_mean": control_contrast(
                target, scores[FILTERED], controls, draws
            ),
            "full_minus_random_mean": control_contrast(
                target, scores[FULL], controls, draws
            ),
        },
    }


def go_decision(primary: dict) -> dict:
    contrast = primary["paired_family_bootstrap"]["filtered_minus_full"]
    control = primary["paired_family_bootstrap"]["filtered_minus_random_mean"]
    checks = {
        "delta_auroc_at_least_0.005": contrast["delta_auroc"] >= GO_DELTA_AUROC,
        "delta_auroc_ci_above_0": contrast["delta_auroc_ci"][0] > 0,
        "index_mae_not_worse": contrast["delta_index_mae"] <= 0,
        "strong_high_risk_misses_not_increased": contrast["delta_strong_high_risk_misses"] <= 0,
        "beats_count_matched_random_ci_above_0": control["delta_auroc_ci"][0] > 0,
    }
    return {"checks": checks, "go": all(checks.values())}


# ------------------------------------------------------------------ run


def run(config, output, scratch):
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError("Use a new output and an existing parent and scratch directory")
    spec = config["archive"]
    refuse_unpublished({"h1_residual90": spec})
    refuse_unpublished_scores(config["scores"]["shards"])
    if config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Expected the pinned development roster")
    started = perf_counter()
    roster = load_reference_roster(config)
    slides = sorted(roster)
    splits = np.array([roster[s]["split"] for s in slides])
    records = [roster[s]["record_num"] for s in slides]
    families = np.array([canonical_family(record) for record in records])
    folds = np.array([roster[s]["fold"] for s in slides])
    scopes = {name: np.flatnonzero(splits == name) for name in SPLIT_COUNTS}
    if {name: len(rows) for name, rows in scopes.items()} != SPLIT_COUNTS:
        raise ValueError("Unexpected development coverage")

    # Phase 1: label-blind calibration.
    scores, shard_receipts = load_scores(config["scores"]["shards"], roster, scratch)
    scored_xy = {slide: scores[slide][0] for slide in slides}
    witness = coordinate_digests(slides, splits, scored_xy)
    if witness != config["coordinates"]:
        raise ValueError("The scored coordinates differ from the residual90 witness")
    calibration, selections = calibrate(slides, splits, scores)
    print(json.dumps({"calibration": calibration}, allow_nan=False, sort_keys=True), flush=True)
    aggregate = {
        "experiment": EXPERIMENT,
        "primary_cohort": COHORTS[0],
        "score_inputs": shard_receipts,
        "scored_coordinates": witness,
        "calibration": calibration,
        "test_inputs": [],
    }
    if calibration["calibration_stop"]:
        aggregate["status"] = "calibration_stop"
        return finish(output, aggregate, None, slides, splits, selections, started)

    # Phase 2: pool every arm from one read of the E563 bags.
    archives, receipts = open_archives(spec, roster)
    if receipts != spec["inventory"]:
        raise ValueError("An E563 archive inventory changed")

    def one(slide):
        archive = archives[roster[slide]["split"]]
        table = archive.table(slide, scratch, list(COLUMNS))
        return pool_slide(table, scored_xy[slide], selections[slide])

    features = np.empty((len(ARMS), len(slides), WIDTH), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for start in range(0, len(slides), 4 * POOL_WORKERS):
            batch = slides[start : start + 4 * POOL_WORKERS]
            for i, means in enumerate(pool.map(one, batch), start):
                features[:, i] = means
    aggregate["archive_inputs"] = receipts

    # Phase 3: labels, the E563 replay gate, then the other arms.
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    if any(
        s not in mapping or mapping[s].split != split or mapping[s].record_num != record
        for s, split, record in zip(slides, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in slides], dtype=np.float64)
    if not np.isfinite(target).all():
        raise ValueError("Unexpected development labels")
    train, val = scopes["train"], scopes["val"]
    cohorts = dict(zip(COHORTS, (train, val), strict=True))
    with threadpool_limits(limits=POOL_WORKERS, user_api="blas"):
        predictions = {FULL: score_cohorts(features[0], target, families, folds, train, val)}
        for name, rows in cohorts.items():
            verify_replay(
                arm_metrics(target[rows], predictions[FULL][name]), config["baseline"][name]
            )
        print("The full-bag arm replayed the E563 witnesses.", flush=True)
        for arm, matrix in zip(ARMS[1:], features[1:], strict=True):
            predictions[arm] = score_cohorts(matrix, target, families, folds, train, val)
    aggregate["validation_fit_slides"] = len(purged_indices(families, train, val))
    aggregate["cohorts"] = {
        name: summarize(
            target[rows],
            families[rows],
            {arm: scores_[name] for arm, scores_ in predictions.items()},
            config["baseline"][name],
        )
        for name, rows in cohorts.items()
    }
    aggregate["go_rule"] = go_decision(aggregate["cohorts"][COHORTS[0]])
    aggregate["status"] = "scored"
    return finish(output, aggregate, predictions, slides, splits, selections, started)


def finish(output, aggregate, predictions, slides, splits, selections, started):
    aggregate["elapsed_seconds"] = perf_counter() - started
    with TemporaryDirectory(prefix=".e584-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez_compressed(
            stage / "selection.private.npz",
            slide_ids=np.array(slides),
            splits=splits,
            kept_tiles=np.array([[m.sum() for m in selections[s]] for s in slides]),
        )
        if predictions is not None:
            np.savez_compressed(
                stage / "predictions.private.npz",
                slide_ids=np.array(slides),
                **{f"{arm}__{name}": v for arm, per in predictions.items() for name, v in per.items()},
            )
        write_json(stage / "aggregate.json", aggregate)
        write_json(
            stage / "manifest.json",
            {
                "experiment": EXPERIMENT,
                "aggregate_sha256": digest(aggregate),
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(output)
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
