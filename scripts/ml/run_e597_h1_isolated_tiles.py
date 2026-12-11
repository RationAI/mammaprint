"""Drop isolated CM5 tiles from the H1 residual90 bags and refit E563 (E597).

Rules run on the full uncapped L1 CM5 lattice from the cancer-mask tiler: tiles
that a 3x3 binary opening removes (primary) or that have no 8-connected CM5
neighbour (secondary). Phases, as preregistered: custody without labels; one
label-blind bag pass with a removal stop; then labels, the E563 replay to 1e-10,
and the new arms. The test split is never opened; the aggregate has no slide IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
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
    BLOCK_ROWS,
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


EXPERIMENT = "E597"
WIDTH = WIDTHS["h_optimus_1"]
ARM = "h1_residual90"
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
MANIFEST, POOLED = "manifest.json", f"pooled-{ARM}.private.npz"
ARTIFACTS = (POOLED, "predictions.private.npz", "aggregate.json")
SELECTION_DIGEST = "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
SELECTION_SHA256 = "5c38b300b83646240d56c2de61ddc2d8971624566c65e6961af3fc505f955f5b"
CM5_COLUMN, CM5_GATE = "cancer_overlap", 0.5
LABEL_COLUMNS = frozenset({"mammaprint_index", "type"})
TILER_BATCH_ROWS = 1 << 20
FULL, OPENED, CONNECTED = "full", "opened", "connected"
RULES = (OPENED, CONNECTED)
CONTROLS = 10
SAMPLE_SEED = 20261211
RANDOM = {r: tuple(f"random_{r}_{k}" for k in range(1, CONTROLS + 1)) for r in RULES}
ARMS = (FULL, *RULES, *RANDOM[OPENED], *RANDOM[CONNECTED])
EDGE_UM = 200.0
MAX_REMOVED_FRACTION = 0.25
MAX_FALLBACK_FRACTION = 0.05
GO_DELTA_AUROC = 0.005
MEAN_TOLERANCE = 1e-6
QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)


# ------------------------------------------------------------------ E563 (as E586)


def load_e563(spec, mapping_sha, witnesses, ids, train, val):
    """Verify the pinned E563 manifest, its artifacts and the saved witnesses."""
    root = Path(spec["directory"])
    if file_digest(root / MANIFEST) != spec["manifest_sha256"]:
        raise ValueError("The E563 manifest differs from the pinned digest")
    manifest = json.loads((root / MANIFEST).read_bytes())
    keys = ("experiment", "roster_sha256", "mapping_sha256", "head_sha256")
    if tuple(manifest.get(k) for k in keys) != (
        "E563",
        ROSTER_SHA256,
        mapping_sha,
        spec["head_sha256"],
    ):
        raise ValueError("The E563 manifest does not describe the pinned baseline")
    receipts = {MANIFEST: spec["manifest_sha256"]}
    for name in ARTIFACTS:
        sha = manifest.get("artifacts", {}).get(name)
        if not isinstance(sha, str) or file_digest(root / name) != sha:
            raise ValueError(f"E563 artifact digest mismatch: {name}")
        receipts[name] = sha
    with np.load(root / POOLED, allow_pickle=False) as data:
        pooled = {key: data[key] for key in ("slide_ids", "counts", "features")}
    with np.load(root / ARTIFACTS[1], allow_pickle=False) as data:
        predictions = {key: data[key] for key in data.files}
    saved = json.loads((root / ARTIFACTS[2]).read_bytes())
    if (saved.get("experiment"), saved.get("head_sha256")) != (
        "E563",
        spec["head_sha256"],
    ):
        raise ValueError("The saved E563 aggregate is not the pinned baseline")
    for cohort in COHORTS:
        found, want = saved["cohorts"][cohort], witnesses[cohort]
        got = {**found["arm_metrics"][ARM], **found}
        if any(got[k] != want[k] for k in want):
            raise ValueError(
                f"The saved E563 aggregate differs from the {cohort} witness"
            )
    if (
        not np.array_equal(pooled["slide_ids"], ids)
        or not np.array_equal(predictions["train_ids"], ids[train])
        or not np.array_equal(predictions["val_ids"], ids[val])
        or pooled["features"].shape != (len(ids), WIDTH)
        or not np.isfinite(pooled["features"]).all()
    ):
        raise ValueError("E563 artifacts are not in the development roster order")
    return pooled, predictions, receipts


def replay(features, target, families, folds, train, val, predictions, witnesses):
    """Refit E563 from its pooled means; witnesses and saved scores to 1e-10."""
    scores = score_cohorts(features, target, families, folds, train, val)
    result = {}
    for cohort, rows in zip(COHORTS, (train, val), strict=True):
        got = arm_metrics(target[rows], scores[cohort])
        metric = max(abs(got[k] - witnesses[cohort][k]) for k in ("auroc", "index_mae"))
        score = float(np.max(np.abs(scores[cohort] - predictions[f"{ARM}__{cohort}"])))
        if metric > TOL or score > TOL:
            raise ValueError(f"The E563 {cohort} replay failed: {metric}, {score}")
        result[cohort] = {"metric_max_abs_diff": metric, "score_max_abs_diff": score}
    return scores, result


# ------------------------------------------------------------------ geometry


def neighbourhood(grid):
    """The nine 3x3-shifted views of a boolean grid (outside counts as background)."""
    p, (h, w) = np.pad(grid, 1), grid.shape
    return [
        p[1 + a : 1 + a + h, 1 + b : 1 + b + w] for a in (-1, 0, 1) for b in (-1, 0, 1)
    ]


def opening(grid):
    """3x3 binary opening: erosion then dilation with a 3x3 square."""
    return np.logical_or.reduce(
        neighbourhood(np.logical_and.reduce(neighbourhood(grid)))
    )


def neighbour_counts(grid):
    """Number of occupied 8-connected neighbours of every cell."""
    return np.sum(neighbourhood(grid), axis=0, dtype=np.int64) - grid


def occupancy(cells, pad=2):
    """Boolean (row = y, column = x) grid of lattice cells with a background margin."""
    low = cells.min(axis=0) - pad
    shape = cells.max(axis=0) - low + pad + 1
    grid = np.zeros((shape[1], shape[0]), dtype=bool)
    grid[cells[:, 1] - low[1], cells[:, 0] - low[0]] = True
    return grid, low


def lookup(grid, low, cells):
    q = cells - low
    if (
        (q < 0).any()
        or (q[:, 0] >= grid.shape[1]).any()
        or (q[:, 1] >= grid.shape[0]).any()
    ):
        raise ValueError("Cells lie outside the lattice grid")
    return grid[q[:, 1], q[:, 0]]


def outer_edge_um(tissue, cm5, query, mpp):
    """E555 outer-edge distance (um) on the hole-filled tissue lattice."""
    from scipy import ndimage

    grid, low = occupancy(np.concatenate((tissue, cm5)))
    distance = ndimage.distance_transform_edt(ndimage.binary_fill_holes(grid))
    return lookup(distance, low, query) * STRIDE * mpp


def slide_rules(cm5, bag):
    """Keep flags of the bag cells under both rules, from the full CM5 lattice."""
    grid, low = occupancy(cm5)
    if not lookup(grid, low, bag).all():
        raise ValueError("A residual90 bag tile is not a CM5 lattice member")
    opened, counts = opening(grid), neighbour_counts(grid)
    bag_counts = lookup(counts, low, bag)
    keep = {OPENED: lookup(opened, low, bag), CONNECTED: bag_counts > 0}
    lattice = {
        OPENED: int((grid & ~opened).sum()),
        CONNECTED: int((grid & (counts == 0)).sum()),
    }
    return keep, lattice, np.bincount(bag_counts, minlength=9)


def random_controls(slide, rule, n, removed):
    """Count-matched uniform removals with per-slide fixed seeds."""
    masks = []
    for k in range(1, CONTROLS + 1):
        keep = np.ones(n, dtype=bool)
        if removed:
            key = hashlib.sha256(
                f"{EXPERIMENT}:{SAMPLE_SEED}:{rule}:{slide}:{k}".encode()
            )
            rng = np.random.Generator(
                np.random.PCG64(int.from_bytes(key.digest(), "little"))
            )
            keep[rng.choice(n, size=removed, replace=False)] = False
        masks.append(keep)
    return masks


# ------------------------------------------------------------------ tiler inputs


def read_batches(path, columns):
    """Stream only the named columns; label columns are never requested."""
    if LABEL_COLUMNS & set(columns):
        raise ValueError("A label column was requested from a tiler file")
    source = pq.ParquetFile(path)
    if missing := set(columns) - set(source.schema_arrow.names):
        raise ValueError(f"Tiler file lacks columns {sorted(missing)}")
    yield from source.iter_batches(
        batch_size=TILER_BATCH_ROWS, columns=columns, use_threads=False
    )


def lattice_cells(path, ids, origin, stride, gate=None):
    """Per-slide lattice cells (even source-grid positions) and source-row counts.

    Rows of slides not in ``ids`` are dropped batch by batch and only counted.
    """
    n, value_set = len(ids), pa.array(ids, type=pa.string())
    rows, parts, skipped = np.zeros(n, dtype=np.int64), [], 0
    names = (
        ["x", "y"]
        if "x" in pq.ParquetFile(path).schema_arrow.names
        else ["tile_x", "tile_y"]
    )
    for batch in read_batches(path, ["slide_id", *names, *([gate] if gate else [])]):
        index = pc.index_in(
            pc.cast(batch.column("slide_id"), pa.string()), value_set=value_set
        )
        keep = pc.is_valid(index)
        kept = pc.sum(keep).as_py() or 0
        skipped += batch.num_rows - kept
        if not kept:
            continue
        batch, index = (
            batch.filter(keep),
            index.filter(keep).to_numpy().astype(np.int64),
        )
        xy = [batch.column(name) for name in names]
        if any(c.null_count or not pa.types.is_integer(c.type) for c in xy):
            raise ValueError("Tiler coordinates must be non-null integers")
        if gate and (
            batch.column(gate).null_count
            or not (batch.column(gate).to_numpy() > CM5_GATE).all()
        ):
            raise ValueError("A tiler tile fails the CM5 gate")
        rows += np.bincount(index, minlength=n)
        pos, rest = np.divmod(
            np.column_stack([c.to_numpy() for c in xy]) - origin[index], stride[index]
        )
        if rest.any() or (pos < 0).any():
            raise ValueError("Tiler coordinates are off the source grid")
        on = (pos % 2 == 0).all(axis=1)
        parts.append(np.column_stack((index[on], pos[on] // 2)))
    found = np.concatenate(parts) if parts else np.empty((0, 3), dtype=np.int64)
    found = found[np.lexsort(found.T[::-1])]
    if len(found) > 1 and (np.diff(found, axis=0) == 0).all(axis=1).any():
        raise ValueError("Duplicate tiler coordinates")
    bounds = np.r_[0, np.cumsum(np.bincount(found[:, 0], minlength=n))]
    return [found[bounds[i] : bounds[i + 1], 1:] for i in range(n)], rows, skipped


def load_selection(spec, roster, scratch):
    """The pinned frozen-selection manifest, cut to development slides."""
    uri = spec["uri"]
    with _staged_file(uri, _local_dir(uri), "manifest.json", None, scratch) as path:
        sha, manifest = file_digest(path), json.loads(path.read_bytes())
    contents = {key: value for key, value in manifest.items() if key != "digest"}
    recomputed = hashlib.sha256(
        json.dumps(contents, sort_keys=True).encode()
    ).hexdigest()
    if sha != SELECTION_SHA256 or {manifest.get("digest"), recomputed} != {
        SELECTION_DIGEST
    }:
        raise ValueError("The selection manifest differs from the pin")
    if (
        manifest["level"],
        manifest["cap"],
        manifest["seed"],
        manifest["tiling_source"],
    ) != (
        1,
        3000,
        42,
        spec["tiler"],
    ) or manifest["grid"]["phase"] != [0, 0]:
        raise ValueError(
            "Expected the L1 cap-3,000 seed-42 selection of the pinned tiler"
        )
    entries = {s["slide_id"]: s for s in manifest["slides"] if s["slide_id"] in roster}
    if set(entries) != set(roster):
        raise ValueError("The selection lacks development roster slides")
    for slide, e in entries.items():
        if (
            e["split"] != roster[slide]["split"]
            or e["status"] != "selected"
            or (e["tile_extent_x"], e["tile_extent_y"]) != (STRIDE, STRIDE)
            or (e["stride_x"], e["stride_y"]) != (STRIDE // 2, STRIDE // 2)
            or not 0 < e["tile_count"] <= min(3000, e["grid_count"])
            or not 0.4 < e["mpp_x"] < 0.6
            or abs(e["mpp_x"] / e["mpp_y"] - 1) > 0.01
        ):
            raise ValueError("A selection entry disagrees with the roster or geometry")
    return entries, {"manifest_sha256": sha, "digest": SELECTION_DIGEST}


def grid_of(entries, slides):
    origin = [
        [entries[s]["grid_origin_x"], entries[s]["grid_origin_y"]] for s in slides
    ]
    stride = [[entries[s]["stride_x"], entries[s]["stride_y"]] for s in slides]
    return np.array(origin, dtype=np.int64).reshape(-1, 2), np.array(
        stride, dtype=np.int64
    ).reshape(-1, 2)


def load_tiler(uri, scratch, slides, entries, tissue=False):
    """CM5 lattice checked against the selection, or the aligned tissue lattice."""
    listing = Archive.open(uri)
    receipt = {"uri": uri}
    with ExitStack() as stack:
        paths = {}
        for name in ("slides", "tiles"):
            info = listing.files[name]
            paths[name] = stack.enter_context(
                _staged_file(
                    listing.uri, listing.directory, info["name"], info["bytes"], scratch
                )
            )
            receipt[name] = {"bytes": info["bytes"], "sha256": file_digest(paths[name])}
        if not tissue:
            ids = [str(entries[s]["source_slide_id"]) for s in slides]
            cells, rows, skipped = lattice_cells(
                paths["tiles"], ids, *grid_of(entries, slides), CM5_COLUMN
            )
            if [len(c) for c in cells] != [
                entries[s]["grid_count"] for s in slides
            ] or rows.tolist() != [entries[s]["source_tile_count"] for s in slides]:
                raise ValueError("The tiler does not hold every recorded CM5 tile")
        else:
            names = pq.ParquetFile(paths["slides"]).schema_arrow.names
            origin = [n for n in ("grid_origin_x", "grid_origin_y") if n in names]
            by_stem = {}
            for batch in read_batches(
                paths["slides"], ["id", "path", "stride_x", "stride_y", *origin]
            ):
                for row in batch.to_pylist():
                    by_stem.setdefault(Path(str(row["path"])).stem, []).append(row)
            aligned = {
                s: str(rows[0]["id"])
                for s in slides
                if len(rows := by_stem.get(s, [])) == 1
                and all(
                    (rows[0][f"stride_{a}"], rows[0].get(f"grid_origin_{a}", 0))
                    == (entries[s][f"stride_{a}"], entries[s][f"grid_origin_{a}"])
                    for a in "xy"
                )
            }
            keys = [s for s in slides if s in aligned]
            found, _, skipped = lattice_cells(
                paths["tiles"], [aligned[s] for s in keys], *grid_of(entries, keys)
            )
            found = dict(zip(keys, found, strict=True))
            cells = [found[s] if len(found.get(s, ())) else None for s in slides]
    lattice = [c for c in cells if c is not None]
    receipt |= {
        "development_slides": len(lattice),
        "development_lattice_cells": int(sum(map(len, lattice))),
        "other_slide_rows_dropped": int(skipped),
    }
    return cells, receipt


# ------------------------------------------------------------------ bags


def read_bag(path):
    """Coordinates, vectors (file order) and the E563 ``bag_mean`` full mean."""
    total, vectors, chunks = np.zeros(WIDTH, dtype=np.float64), [], []
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, WIDTH)
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=["x", "y", "embedding"], use_threads=False
        ):
            matrix = _matrix(batch["embedding"], WIDTH)
            total += matrix.sum(axis=0, dtype=np.float64)
            vectors.append(matrix)
            chunks.append(batch.select(["x", "y"]))
    if not chunks:
        raise ValueError("Empty embedding bag")
    xy = coordinates(pa.Table.from_batches(chunks), STRIDE, "residual90 bag")
    return xy, np.concatenate(vectors), (total / len(xy)).astype(np.float32)


def pool_slide(slide, xy, vectors, full, entry, cm5, tissue):
    """Every arm's mean, which arms are unchanged, and the slide's removal counts."""
    step, rest = np.divmod(
        xy - [entry["grid_origin_x"], entry["grid_origin_y"]], STRIDE
    )
    if rest.any():
        raise ValueError("A residual90 bag tile is off the CM5 lattice")
    keeps, lattice, neighbours = slide_rules(cm5, step)
    n, edge = len(xy), None
    stats = {"tiles": n, "lattice": len(cm5), "neighbours": neighbours, "outside": 0}
    if tissue is not None:
        edge = outer_edge_um(tissue, cm5, step, entry["mpp_x"]) <= EDGE_UM
        key = (tissue[:, 0] << 32) | tissue[:, 1]
        stats["outside"] = int((~np.isin((cm5[:, 0] << 32) | cm5[:, 1], key)).sum())
    stats["edge"] = -1 if edge is None else int(edge.sum())
    masks, controls = [], []
    for rule in RULES:
        keep = keeps[rule]
        would = int((~keep).sum())
        if would == n:
            keep = np.ones(n, dtype=bool)
        removed = int((~keep).sum())
        stats[rule] = {
            "would_remove": would,
            "removed": removed,
            "fallback": int(would == n),
            "lattice_removed": lattice[rule],
            "edge_removed": -1 if edge is None else int((edge & ~keep).sum()),
        }
        masks.append(keep)
        controls.extend(random_controls(slide, rule, n, removed))
    masks.extend(controls)
    means = np.empty((len(ARMS), WIDTH), dtype=np.float32)
    unchanged = np.ones(len(ARMS), dtype=bool)
    means[0] = full
    for a, keep in enumerate(masks, 1):
        unchanged[a] = keep.all()
        means[a] = (
            full if unchanged[a] else vectors[keep].mean(axis=0, dtype=np.float64)
        )
    return means, unchanged, stats, masks


def pool_bags(spec, slides, roster, entries, cm5, tissue, scratch):
    archives, receipts = open_archives(spec, roster)
    if receipts != spec["inventory"]:
        raise ValueError("An E563 archive inventory changed")
    position = {s: i for i, s in enumerate(slides)}

    def one(slide):
        archive, i = archives[roster[slide]["split"]], position[slide]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as f:
            xy, vectors, full = read_bag(f)
        result = pool_slide(slide, xy, vectors, full, entries[slide], cm5[i], tissue[i])
        return xy[np.lexsort((xy[:, 1], xy[:, 0]))], full, *result

    features = np.empty((len(ARMS), len(slides), WIDTH), dtype=np.float32)
    unchanged = np.empty((len(ARMS), len(slides)), dtype=bool)
    full = np.empty((len(slides), WIDTH), dtype=np.float32)
    stats, hashes, tiles, masks = [], {}, {}, hashlib.sha256()
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for start in range(0, len(slides), 4 * POOL_WORKERS):
            batch = slides[start : start + 4 * POOL_WORKERS]
            for i, result in enumerate(pool.map(one, batch), start):
                xy, full[i], features[:, i], unchanged[:, i], row, kept = result
                split = roster[slides[i]]["split"]
                h = hashes.setdefault(split, hashlib.sha256())
                h.update(np.asarray((len(xy),), dtype="<i8").tobytes())
                h.update(xy.astype("<i8", copy=False).tobytes())
                tiles[split] = tiles.get(split, 0) + len(xy)
                for keep in kept:
                    masks.update(np.packbits(keep).tobytes())
                stats.append(row)
            print(f"Pooled {start + len(batch)}/{len(slides)} slides.", flush=True)
    witness = {
        s: {"tiles": tiles[s], "sha256": hashes[s].hexdigest()} for s in SPLIT_COUNTS
    }
    return features, unchanged, full, stats, witness, masks.hexdigest(), receipts


# ------------------------------------------------------------------ calibration


def removal_summary(stats):
    tiles = np.array([s["tiles"] for s in stats])
    lattice = np.array([s["lattice"] for s in stats])
    known = np.array([s["edge"] >= 0 for s in stats])
    edge = np.array([max(s["edge"], 0) for s in stats])
    result = {
        "slides": len(stats),
        "residual90_tiles": int(tiles.sum()),
        "lattice_cm5_cells": int(lattice.sum()),
        "bag_tiles_by_cm5_neighbour_count": np.sum(
            [s["neighbours"] for s in stats], axis=0
        ).tolist(),
        "edge_available_slides": int(known.sum()),
        "edge200_tiles": int(edge.sum()),
        "cm5_cells_outside_tissue_lattice": sum(s["outside"] for s in stats),
    }
    for rule in RULES:
        removed = np.array([s[rule]["removed"] for s in stats])
        at_edge = sum(max(s[rule]["edge_removed"], 0) for s in stats)
        lattice_removed = sum(s[rule]["lattice_removed"] for s in stats)
        result[rule] = {
            "removed_tiles": int(removed.sum()),
            "removed_fraction": float(removed.sum() / tiles.sum()),
            "slides_with_removal": int((removed > 0).sum()),
            "slides_losing_over_half": int((removed > tiles / 2).sum()),
            "fallback_slides": sum(s[rule]["fallback"] for s in stats),
            "removed_per_slide_quantiles": {
                str(q): float(np.quantile(removed, q)) for q in QUANTILES
            },
            "removed_fraction_per_slide_quantiles": {
                str(q): float(np.quantile(removed / tiles, q)) for q in QUANTILES
            },
            "lattice_removed_fraction": lattice_removed / int(lattice.sum()),
            "removed_edge200_tiles": int(at_edge),
            "edge_slides_removed_tiles": int(removed[known].sum()),
        }
    return result


def calibrate(stats, splits, masks_sha):
    coverage = {
        split: removal_summary(
            [s for s, sp in zip(stats, splits, strict=True) if sp == split]
        )
        for split in SPLIT_COUNTS
    }
    train = coverage["train"][OPENED]
    fallback = train["fallback_slides"] / coverage["train"]["slides"]
    return {
        "edge_um": EDGE_UM,
        "random_controls": CONTROLS,
        "random_seed": SAMPLE_SEED,
        "selection_masks_sha256": masks_sha,
        "max_removed_fraction": MAX_REMOVED_FRACTION,
        "max_fallback_fraction": MAX_FALLBACK_FRACTION,
        "training_opened_fallback_fraction": fallback,
        "calibration_stop": train["removed_fraction"] > MAX_REMOVED_FRACTION
        or fallback > MAX_FALLBACK_FRACTION,
        "coverage": coverage,
        "labels_read": False,
    }


# ------------------------------------------------------------------ scoring


def interval(values):
    return [float(q) for q in np.quantile(values, (0.025, 0.975))]


def summarize(target, families, scores, expected_draws):
    if not all(np.isfinite(s).all() for s in scores.values()):
        raise ValueError("An arm omitted an assessment slide")
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    if draw_digest(draws) != expected_draws:
        raise ValueError("The bootstrap draws differ from E563")
    auc = {arm: auc_draws(target >= 0, s, draws) for arm, s in scores.items()}
    mae = {
        arm: np.array([np.abs(s - target)[d].mean() for d in draws])
        for arm, s in scores.items()
    }
    point = {arm: arm_metrics(target, s) for arm, s in scores.items()}
    full, high = scores[FULL], target <= -STRONG
    result = {
        "slides": len(target),
        "families": len(set(families)),
        "bootstrap_draw_sha256": expected_draws,
        "arm_metrics": {arm: point[arm] for arm in (FULL, *RULES)},
    }
    for rule in RULES:
        arms, s = RANDOM[rule], scores[rule]
        r_point = {
            k: float(np.mean([point[a][k] for a in arms]))
            for k in ("auroc", "index_mae")
        }
        result[f"random_{rule}_controls"] = r_point | {
            "strong_high_risk_misses": [
                point[a]["strong_high_risk_misses"] for a in arms
            ],
        }
        c_miss, b_miss = high & (s >= 0), high & (full >= 0)
        result[f"{rule}_minus_{FULL}"] = paired_contrast(target, s, full, draws) | {
            "strong_high_risk_misses_corrected": int((b_miss & ~c_miss).sum()),
            "strong_high_risk_misses_introduced": int((c_miss & ~b_miss).sum()),
            "sign_disagreements": int(((s >= 0) != (full >= 0)).sum()),
            "score_pearson": float(np.corrcoef(s, full)[0, 1]),
        }
        result[f"{rule}_minus_random_mean"] = {
            "delta_auroc": point[rule]["auroc"] - r_point["auroc"],
            "delta_auroc_ci": interval(
                auc[rule] - np.mean([auc[a] for a in arms], axis=0)
            ),
            "delta_index_mae": point[rule]["index_mae"] - r_point["index_mae"],
            "delta_index_mae_ci": interval(
                mae[rule] - np.mean([mae[a] for a in arms], axis=0)
            ),
            "mean_abs_score_shift_from_full": float(np.abs(s - full).mean()),
            "random_mean_abs_score_shift_from_full": float(
                np.mean([np.abs(scores[a] - full).mean() for a in arms])
            ),
        }
    return result


def go_decision(primary, rule):
    """Preregistered go rule on the grouped OOF contrasts of one rule."""
    contrast = primary[f"{rule}_minus_{FULL}"]
    checks = {
        "delta_auroc_at_least_0.005": contrast["delta_auroc"] >= GO_DELTA_AUROC,
        "delta_auroc_ci_above_0": contrast["delta_auroc_ci"][0] > 0,
        "index_mae_ci_upper_not_above_0": contrast["delta_index_mae_ci"][1] <= 0,
        "beats_random_ci_above_0": primary[f"{rule}_minus_random_mean"][
            "delta_auroc_ci"
        ][0]
        > 0,
    }
    return {
        "checks": checks,
        "go": all(checks.values()),
        "strong_high_risk_net_increase_flag": contrast["delta_strong_high_risk_misses"]
        > 0,
    }


# ------------------------------------------------------------------ run


def run(config, output, scratch):
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError(
            "Use a new output and an existing parent and scratch directory"
        )
    refuse_unpublished({ARM: config["archive"]})
    if (config["reference_roster"]["sha256"], config["data_mapping"]["sha256"]) != (
        ROSTER_SHA256,
        MAPPING_SHA256,
    ):
        raise ValueError("Expected the pinned development roster and mapping")
    started = perf_counter()
    roster = load_reference_roster(config)
    slides = sorted(roster)
    ids, splits = np.array(slides), np.array([roster[s]["split"] for s in slides])
    records = [roster[s]["record_num"] for s in slides]
    families = np.array([canonical_family(r) for r in records])
    folds = np.array([roster[s]["fold"] for s in slides])
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    if (len(train), len(val)) != tuple(SPLIT_COUNTS.values()):
        raise ValueError("Unexpected development coverage")

    # Phase 1: custody of E563, the selection and both tiler lattices. No labels.
    pooled, predictions, receipts = load_e563(
        config["e563"], MAPPING_SHA256, config["witnesses"], ids, train, val
    )
    spec = config["selection"]
    entries, selection = load_selection(spec, roster, scratch)
    cm5, cm5_receipt = load_tiler(spec["tiler"], scratch, slides, entries)
    tissue, tissue_receipt = load_tiler(
        spec["tissue_tiler"], scratch, slides, entries, True
    )

    # Phase 2: label-blind selection from one read of the E563 bags.
    features, unchanged, full, stats, witness, masks_sha, archive = pool_bags(
        config["archive"], slides, roster, entries, cm5, tissue, scratch
    )
    del cm5, tissue
    if witness != config["coordinates"]:
        raise ValueError(
            "The residual90 bag coordinates differ from the pinned witness"
        )
    deviation = float(np.max(np.abs(full - pooled["features"])))
    if [s["tiles"] for s in stats] != pooled[
        "counts"
    ].tolist() or deviation > MEAN_TOLERANCE:
        raise ValueError("The re-pooled full bags differ from the saved E563 means")
    # The full arm and every unchanged slide use the saved E563 means exactly.
    features[unchanged] = np.broadcast_to(pooled["features"], features.shape)[unchanged]
    calibration = calibrate(stats, splits, masks_sha)
    print(json.dumps({"calibration": calibration}, sort_keys=True), flush=True)
    aggregate = {
        "experiment": EXPERIMENT,
        "baseline": "E563 h1_residual90",
        "primary_rule": OPENED,
        "primary_cohort": COHORTS[0],
        "e563_inputs": receipts,
        "selection": selection,
        "cm5_tiler": cm5_receipt,
        "tissue_tiler": tissue_receipt,
        "archive_inputs": archive,
        "residual90_coordinates": witness,
        "full_bag_repool_max_abs_difference": deviation,
        "calibration": calibration,
        "test_inputs": [],
    }
    if calibration["calibration_stop"]:
        aggregate["status"] = "calibration_stop"
        return finish(output, aggregate, None, ids, splits, stats, started)

    # Phase 3: labels, the E563 replay gate, then the new arms.
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    if any(
        s not in mapping or (mapping[s].split, mapping[s].record_num) != (sp, r)
        for s, sp, r in zip(slides, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in slides], dtype=np.float64)
    if not np.isfinite(target).all():
        raise ValueError("Unexpected development labels")
    with threadpool_limits(limits=POOL_WORKERS, user_api="blas"):
        baseline, replayed = replay(
            pooled["features"],
            target,
            families,
            folds,
            train,
            val,
            predictions,
            config["witnesses"],
        )
        print("The E563 replay matched the recorded witnesses.", flush=True)
        scores = {FULL: baseline}
        for arm, matrix in zip(ARMS[1:], features[1:], strict=True):
            scores[arm] = score_cohorts(matrix, target, families, folds, train, val)
    aggregate["e563_replay"] = replayed
    aggregate["validation_fit_slides"] = len(purged_indices(families, train, val))
    aggregate["cohorts"] = {
        name: summarize(
            target[rows],
            families[rows],
            {arm: per[name] for arm, per in scores.items()},
            config["witnesses"][name]["bootstrap_draw_sha256"],
        )
        for name, rows in zip(COHORTS, (train, val), strict=True)
    }
    primary = aggregate["cohorts"][COHORTS[0]]
    aggregate["go_rule"] = {rule: go_decision(primary, rule) for rule in RULES}
    aggregate["status"] = "scored"
    return finish(output, aggregate, scores, ids, splits, stats, started)


def finish(output, aggregate, scores, ids, splits, stats, started):
    aggregate["elapsed_seconds"] = perf_counter() - started
    with TemporaryDirectory(prefix=".e597-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        counts = {
            k: [s[k] for s in stats] for k in ("tiles", "lattice", "edge", "outside")
        }
        for rule in RULES:
            for key in ("would_remove", "removed", "fallback", "edge_removed"):
                counts[f"{rule}__{key}"] = [s[rule][key] for s in stats]
        np.savez_compressed(
            stage / "selection.private.npz", slide_ids=ids, splits=splits, **counts
        )
        if scores is not None:
            np.savez_compressed(
                stage / "predictions.private.npz",
                slide_ids=ids,
                **{
                    f"{arm}__{name}": v
                    for arm, per in scores.items()
                    for name, v in per.items()
                },
            )
        write_json(stage / "aggregate.json", aggregate)
        artifacts = {p.name: file_digest(p) for p in sorted(stage.iterdir())}
        write_json(
            stage / "manifest.json",
            {
                "experiment": EXPERIMENT,
                "aggregate_sha256": digest(aggregate),
                "artifacts": artifacts,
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
