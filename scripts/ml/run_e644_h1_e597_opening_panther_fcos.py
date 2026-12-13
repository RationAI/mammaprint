"""E644: Fixed E597 3x3 CM5 border opening + E636 epithelial PANTHER (C=24 & C=16/24/32) + FCOS interaction.

Tests whether E597's verified +0.0019 OOF AUROC 3x3 CM5 border opening is
orthogonal to the E636 SOTA recipe (epithelial-weighted PANTHER C=24 and
multi-scale C=16/24/32 + metadata-free FCOS interaction OLS [1, h1, z, h1*z]).

Verification and leakage controls (dev-only: 1,428 train / 304 val; test never opened):
1. Reconstructs the exact E597 3x3 binary opening mask per slide from the pinned
   uncapped L1 CM5 tiler and frozen selection manifest (verifying both raw file
   SHA-256 5c38b300... and canonical body digest aa2737f2...).
2. Replays exact E563 (uniform), E565 (epithelial_weighted), E597 (opened_uniform),
   and untrimmed E636 (panther_c24_epi + fcos_inter, panther_ms_c16_24_32_epi +
   fcos_inter) inside the same run (all <= 1e-10 vs archived witnesses).
3. Applies the label-blind E597 3x3 opening keep-mask before tile subsampling,
   fold-honest PCA(64)+GMM(C=16,24,32), epithelial-weighted slide mean, and
   prototype shifts.
4. Includes a count-matched uniform random-removal control dropping the exact same
   number of tiles per slide before PANTHER subsampling and pooling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _local_dir, _staged_file, file_digest
from scripts.ml.e595_ridge_core import (
    DRAWS,
    POOL_WORKERS,
    SEED,
    STRONG,
    TOL,
    WIDTH,
    arm_metrics,
    cross_validation,
    draw_digest,
    open_archives,
    paired_contrast,
    purged_indices,
    refuse_unpublished,
    score_cohorts,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.panther_core import PCA_DIM, PROTO_SEED, load_dev_cohort
from scripts.ml.pool_magnification_masks import Archive
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    COLUMNS,
    PARENT_TILES,
    RESIDUAL_COORDINATES,
    RESIDUAL_TILES,
    PrototypeModel,
    extract_clean_bag,
    fetch_fcos_densities,
    subsample_tiles,
    weighted_panther_proto_block,
)
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    SCALES,
    average_energy_balanced_grams,
    fit_multiscale_prototypes,
    gram_ridge_with_fcos_modes,
)


EXPERIMENT = "E644"
PANTHER_REPLAY_TOL = 1e-3
SELECTION_DIGEST = "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
SELECTION_SHA256 = "5c38b300b83646240d56c2de61ddc2d8971624566c65e6961af3fc505f955f5b"
CM5_COLUMN = "cancer_overlap"
CM5_GATE = 0.5
LABEL_COLUMNS = frozenset({"mammaprint_index", "type"})
TILER_BATCH_ROWS = 1 << 20
RANDOM_DROP_SEED = 20261213


# ------------------------------------------------------------------ E597 lattice


def _neighbourhood(grid: np.ndarray) -> list[np.ndarray]:
    p = np.pad(grid, 1)
    h, w = grid.shape
    return [
        p[1 + a : 1 + a + h, 1 + b : 1 + b + w]
        for a in (-1, 0, 1)
        for b in (-1, 0, 1)
    ]


def binary_opening_3x3(grid: np.ndarray) -> np.ndarray:
    """Exact E597 3x3 binary opening: erosion then dilation with a 3x3 square."""
    eroded = np.logical_and.reduce(_neighbourhood(grid))
    return np.logical_or.reduce(_neighbourhood(eroded))


def _occupancy(cells: np.ndarray, pad: int = 2) -> tuple[np.ndarray, np.ndarray]:
    low = cells.min(axis=0) - pad
    shape = cells.max(axis=0) - low + pad + 1
    grid = np.zeros((shape[1], shape[0]), dtype=bool)
    grid[cells[:, 1] - low[1], cells[:, 0] - low[0]] = True
    return grid, low


def _lookup(grid: np.ndarray, low: np.ndarray, cells: np.ndarray) -> np.ndarray:
    q = cells - low
    if (
        (q < 0).any()
        or (q[:, 0] >= grid.shape[1]).any()
        or (q[:, 1] >= grid.shape[0]).any()
    ):
        raise ValueError("Bag coordinates lie outside the CM5 lattice grid")
    return grid[q[:, 1], q[:, 0]]


def opened_keep_mask(
    cm5_cells: np.ndarray,
    bag_xy: np.ndarray,
    origin: np.ndarray,
    stride: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Return exact E597 3x3 opening boolean keep-mask for bag_xy (with empty fallback)."""
    pos, rest = np.divmod(bag_xy - origin, stride)
    if rest.any() or (pos < 0).any() or (pos % 2 != 0).any():
        raise ValueError("Bag coordinates are not on the even L1 source grid")
    bag_cells = pos // 2
    grid, low = _occupancy(cm5_cells)
    if not _lookup(grid, low, bag_cells).all():
        raise ValueError("A residual90 bag tile is not a member of the CM5 lattice")
    opened = binary_opening_3x3(grid)
    keep = _lookup(opened, low, bag_cells)
    if not keep.any():
        return np.ones(len(bag_xy), dtype=bool), True
    return keep, False


def count_matched_random_mask(slide: str, n: int, removed: int) -> np.ndarray:
    """Deterministic per-slide count-matched uniform random removal mask."""
    keep = np.ones(n, dtype=bool)
    if removed > 0:
        if removed >= n:
            raise ValueError("Cannot remove all tiles in count-matched random control")
        key = hashlib.sha256(f"{EXPERIMENT}:{RANDOM_DROP_SEED}:{slide}".encode())
        rng = np.random.Generator(
            np.random.PCG64(int.from_bytes(key.digest(), "little"))
        )
        keep[rng.choice(n, size=removed, replace=False)] = False
    return keep


def _read_batches(path: Path, columns: list[str]):
    if LABEL_COLUMNS & set(columns):
        raise ValueError("Label columns must never be read from tiler files")
    source = pq.ParquetFile(path)
    if missing := set(columns) - set(source.schema_arrow.names):
        raise ValueError(f"Tiler parquet missing columns {sorted(missing)}")
    yield from source.iter_batches(
        batch_size=TILER_BATCH_ROWS, columns=columns, use_threads=False
    )


def load_selection_and_cm5_lattice(
    spec: dict, roster: dict, ids: np.ndarray, scratch: Path
) -> tuple[dict[str, dict], list[np.ndarray], dict]:
    """Verify frozen selection manifest and rebuild per-slide full L1 CM5 lattice."""
    sel_uri = spec["uri"]
    with _staged_file(
        sel_uri, _local_dir(sel_uri), "manifest.json", None, scratch
    ) as path:
        sha = file_digest(path)
        manifest = json.loads(path.read_bytes())
    body = {k: v for k, v in manifest.items() if k != "digest"}
    recomputed = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    if sha != SELECTION_SHA256 or {manifest.get("digest"), recomputed} != {
        SELECTION_DIGEST
    }:
        raise ValueError("Frozen CM5 selection manifest digest mismatch")
    if (
        manifest["level"],
        manifest["cap"],
        manifest["seed"],
        manifest["tiling_source"],
    ) != (1, 3000, 42, spec["tiler"]) or manifest["grid"]["phase"] != [0, 0]:
        raise ValueError("Selection manifest does not match pinned L1 CM5 tiler")
    entries = {s["slide_id"]: s for s in manifest["slides"] if s["slide_id"] in roster}
    if set(entries) != set(roster):
        raise ValueError("Selection manifest lacks development roster slides")

    tiler_uri = spec["tiler"]
    listing = Archive.open(tiler_uri)
    tiler_receipt: dict = {"uri": tiler_uri}
    n = len(ids)
    origin = np.array(
        [[entries[str(s)]["grid_origin_x"], entries[str(s)]["grid_origin_y"]] for s in ids],
        dtype=np.int64,
    )
    stride = np.array(
        [[entries[str(s)]["stride_x"], entries[str(s)]["stride_y"]] for s in ids],
        dtype=np.int64,
    )
    source_ids = [str(entries[str(s)]["source_slide_id"]) for s in ids]
    value_set = pa.array(source_ids, type=pa.string())

    with ExitStack() as stack:
        paths = {}
        for name in ("slides", "tiles"):
            info = listing.files[name]
            paths[name] = stack.enter_context(
                _staged_file(
                    listing.uri, listing.directory, info["name"], info["bytes"], scratch
                )
            )
            tiler_receipt[name] = {
                "bytes": info["bytes"],
                "sha256": file_digest(paths[name]),
            }
        expected_tiler = spec.get("expected_tiler")
        if expected_tiler is not None:
            for name in ("slides", "tiles"):
                if tiler_receipt[name] != expected_tiler[name]:
                    raise ValueError(f"CM5 tiler {name} receipt differs from E597 pin")

        names = (
            ["x", "y"]
            if "x" in pq.ParquetFile(paths["tiles"]).schema_arrow.names
            else ["tile_x", "tile_y"]
        )
        rows = np.zeros(n, dtype=np.int64)
        parts: list[np.ndarray] = []
        skipped = 0
        for batch in _read_batches(paths["tiles"], ["slide_id", *names, CM5_COLUMN]):
            index = pc.index_in(
                pc.cast(batch.column("slide_id"), pa.string()), value_set=value_set
            )
            keep = pc.is_valid(index)
            kept = pc.sum(keep).as_py() or 0
            skipped += batch.num_rows - kept
            if not kept:
                continue
            batch = batch.filter(keep)
            idx_np = index.filter(keep).to_numpy().astype(np.int64)
            xy = [batch.column(col) for col in names]
            if any(c.null_count or not pa.types.is_integer(c.type) for c in xy):
                raise ValueError("Tiler coordinates must be non-null integers")
            if (
                batch.column(CM5_COLUMN).null_count
                or not (batch.column(CM5_COLUMN).to_numpy() > CM5_GATE).all()
            ):
                raise ValueError("A CM5 tiler tile fails the cancer > 0.5 gate")
            rows += np.bincount(idx_np, minlength=n)
            pos, rest = np.divmod(
                np.column_stack([c.to_numpy() for c in xy]) - origin[idx_np],
                stride[idx_np],
            )
            if rest.any() or (pos < 0).any():
                raise ValueError("Tiler coordinates are off the source grid")
            on = (pos % 2 == 0).all(axis=1)
            parts.append(np.column_stack((idx_np[on], pos[on] // 2)))

    found = np.concatenate(parts) if parts else np.empty((0, 3), dtype=np.int64)
    found = found[np.lexsort(found.T[::-1])]
    if len(found) > 1 and (np.diff(found, axis=0) == 0).all(axis=1).any():
        raise ValueError("Duplicate CM5 tiler coordinates")
    bounds = np.r_[0, np.cumsum(np.bincount(found[:, 0], minlength=n))]
    cells = [found[bounds[i] : bounds[i + 1], 1:] for i in range(n)]
    if [len(c) for c in cells] != [
        entries[str(s)]["grid_count"] for s in ids
    ] or rows.tolist() != [entries[str(s)]["source_tile_count"] for s in ids]:
        raise ValueError("CM5 tiler does not hold every recorded selection tile")

    receipts = {
        "selection": {"manifest_sha256": sha, "digest": SELECTION_DIGEST},
        "cm5_tiler": {
            **tiler_receipt,
            "development_slides": n,
            "development_lattice_cells": len(found),
            "other_slide_rows_dropped": int(skipped),
        },
    }
    return entries, cells, receipts


# ------------------------------------------------------------------ encoding & scoring


def _record_stage(scratch: Path, stage: str) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "e644.stage").write_text(stage, encoding="utf-8")


def _encode_fold_arms(
    slide_indices: np.ndarray,
    ids: np.ndarray,
    splits: np.ndarray,
    archives: dict,
    opened_masks: list[np.ndarray],
    rand_masks: list[np.ndarray],
    models_untrimmed: dict[int, PrototypeModel],
    models_opened: dict[int, PrototypeModel],
    models_rand: dict[int, PrototypeModel],
    scratch: Path,
) -> dict[str, np.ndarray]:
    """Stream each slide once per fold and build untrimmed, opened, and random-drop blocks."""
    n = len(slide_indices)
    keys = (
        "untrim_c16_epi",
        "untrim_c24_epi",
        "untrim_c32_epi",
        "open_c16_epi",
        "open_c24_epi",
        "open_c32_epi",
        "rand_c24_epi",
    )
    dims = {
        "untrim_c16_epi": SCALES[0] * (1 + WIDTH),
        "untrim_c24_epi": SCALES[1] * (1 + WIDTH),
        "untrim_c32_epi": SCALES[2] * (1 + WIDTH),
        "open_c16_epi": SCALES[0] * (1 + WIDTH),
        "open_c24_epi": SCALES[1] * (1 + WIDTH),
        "open_c32_epi": SCALES[2] * (1 + WIDTH),
        "rand_c24_epi": SCALES[1] * (1 + WIDTH),
    }
    blocks = {k: np.empty((n, dims[k]), dtype=np.float32) for k in keys}
    pca_u = models_untrimmed[SCALES[0]].pca
    pca_o = models_opened[SCALES[0]].pca
    pca_r = models_rand[SCALES[1]].pca

    def _encode_one(pos: int) -> tuple[int, dict[str, np.ndarray]]:
        g_idx = int(slide_indices[pos])
        slide = str(ids[g_idx])
        archive = archives[str(splits[g_idx])]
        vectors, w_epi, _, _, _ = extract_clean_bag(
            archive.table(slide, scratch, list(COLUMNS)), slide
        )
        m_open = opened_masks[g_idx]
        m_rand = rand_masks[g_idx]

        # Untrimmed (exact E636 replay)
        proj_u = pca_u.transform(vectors.astype(np.float32, copy=False))
        u16, _ = weighted_panther_proto_block(
            vectors, models_untrimmed[SCALES[0]].gmm.predict_proba(proj_u), w_epi
        )
        u24, _ = weighted_panther_proto_block(
            vectors, models_untrimmed[SCALES[1]].gmm.predict_proba(proj_u), w_epi
        )
        u32, _ = weighted_panther_proto_block(
            vectors, models_untrimmed[SCALES[2]].gmm.predict_proba(proj_u), w_epi
        )

        # E597 3x3 opened
        v_o, w_o = vectors[m_open], w_epi[m_open]
        proj_o = pca_o.transform(v_o.astype(np.float32, copy=False))
        o16, _ = weighted_panther_proto_block(
            v_o, models_opened[SCALES[0]].gmm.predict_proba(proj_o), w_o
        )
        o24, _ = weighted_panther_proto_block(
            v_o, models_opened[SCALES[1]].gmm.predict_proba(proj_o), w_o
        )
        o32, _ = weighted_panther_proto_block(
            v_o, models_opened[SCALES[2]].gmm.predict_proba(proj_o), w_o
        )

        # Count-matched random removal control at C=24
        v_r, w_r = vectors[m_rand], w_epi[m_rand]
        proj_r = pca_r.transform(v_r.astype(np.float32, copy=False))
        r24, _ = weighted_panther_proto_block(
            v_r, models_rand[SCALES[1]].gmm.predict_proba(proj_r), w_r
        )
        return pos, {
            "untrim_c16_epi": u16,
            "untrim_c24_epi": u24,
            "untrim_c32_epi": u32,
            "open_c16_epi": o16,
            "open_c24_epi": o24,
            "open_c32_epi": o32,
            "rand_c24_epi": r24,
        }

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for pos, row_blocks in pool.map(_encode_one, range(n)):
            for k in keys:
                blocks[k][pos] = row_blocks[k]
    return blocks


def _score_split(
    slide_indices: np.ndarray,
    fit_global: np.ndarray,
    held_global: np.ndarray,
    blocks: dict[str, np.ndarray],
    gm_epi_untrim: np.ndarray,
    gm_epi_open: np.ndarray,
    gm_epi_rand: np.ndarray,
    target: np.ndarray,
    log_density: np.ndarray,
    families: np.ndarray,
    folds: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, list[float]]]]:
    pos_map = {int(g): i for i, g in enumerate(slide_indices)}
    fit_l = np.array([pos_map[int(g)] for g in fit_global], dtype=np.int64)
    held_l = np.array([pos_map[int(g)] for g in held_global], dtype=np.int64)

    sub_y = target[slide_indices]
    sub_logd = log_density[slide_indices]
    sub_fam = families[slide_indices]
    sub_folds = folds[slide_indices]

    sub_gm_u = gm_epi_untrim[np.ix_(slide_indices, slide_indices)]
    sub_gm_o = gm_epi_open[np.ix_(slide_indices, slide_indices)]
    sub_gm_r = gm_epi_rand[np.ix_(slide_indices, slide_indices)]

    gp = {k: b.astype(np.float64) @ b.astype(np.float64).T for k, b in blocks.items()}
    gp_untrim_ms = average_energy_balanced_grams(
        [gp["untrim_c16_epi"], gp["untrim_c24_epi"], gp["untrim_c32_epi"]], fit_l
    )
    gp_open_ms = average_energy_balanced_grams(
        [gp["open_c16_epi"], gp["open_c24_epi"], gp["open_c32_epi"]], fit_l
    )

    arm_specs = (
        ("untrimmed_c24_epi", sub_gm_u, gp["untrim_c24_epi"]),
        ("untrimmed_ms16_24_32_epi", sub_gm_u, gp_untrim_ms),
        ("opened_c24_epi", sub_gm_o, gp["open_c24_epi"]),
        ("opened_c32_epi", sub_gm_o, gp["open_c32_epi"]),
        ("opened_ms16_24_32_epi", sub_gm_o, gp_open_ms),
        ("rand_drop_c24_epi", sub_gm_r, gp["rand_c24_epi"]),
    )
    preds: dict[str, np.ndarray] = {}
    betas: dict[str, dict[str, list[float]]] = {}
    for name, g_m, g_p in arm_specs:
        p_h1, p_lin, p_int, b = gram_ridge_with_fcos_modes(
            g_m, g_p, sub_y, sub_logd, sub_fam, sub_folds, fit_l, held_l
        )
        preds[name] = p_h1
        preds[f"{name}_plus_fcos_lin"] = p_lin
        preds[f"{name}_plus_fcos_inter"] = p_int
        betas[name] = b
    return preds, betas


def summarize_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    scores: dict[str, np.ndarray],
    witness: dict,
) -> dict:
    metrics = {arm: arm_metrics(target, s) for arm, s in scores.items()}

    def _check_replay(
        arm: str, expected: dict[str, float], label: str, tol: float = TOL
    ) -> dict[str, float | bool]:
        diffs = {m: abs(metrics[arm][m] - expected[m]) for m in ("auroc", "index_mae")}
        if not all(d <= tol for d in diffs.values()):
            raise ValueError(
                f"{cohort} failed {label} replay ({arm}, tol={tol:.1e}): {diffs}"
            )
        return {**diffs, "within_exact_1e10": all(d <= TOL for d in diffs.values())}

    replays = {
        "e563": _check_replay(
            "uniform", witness["e563"][cohort]["arm_metrics"]["h1_residual90"], "E563", TOL
        ),
        "e565": _check_replay(
            "epithelial_weighted",
            witness["e565"][cohort]["arm_metrics"]["epithelial_weighted"],
            "E565",
            TOL,
        ),
        "e597_opened": _check_replay(
            "opened_uniform", witness["e597"][cohort]["arm_metrics"]["opened"], "E597", TOL
        ),
        "e636_c24_epi_inter": _check_replay(
            "untrimmed_c24_epi_plus_fcos_inter",
            witness["e636"][cohort]["arm_metrics"]["panther_c24_epi_plus_fcos_inter"],
            "E636 c24_epi_plus_fcos_inter",
            PANTHER_REPLAY_TOL,
        ),
        "e636_ms_epi_inter": _check_replay(
            "untrimmed_ms16_24_32_epi_plus_fcos_inter",
            witness["e636"][cohort]["arm_metrics"][
                "panther_ms_c16_24_32_epi_plus_fcos_inter"
            ],
            "E636 ms16_24_32_epi_plus_fcos_inter",
            PANTHER_REPLAY_TOL,
        ),
    }

    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    actual_draw_sha = draw_digest(draws)
    expected_draw_sha = witness["e563"][cohort].get("bootstrap_draw_sha256")
    if expected_draw_sha is not None and actual_draw_sha != expected_draw_sha:
        raise ValueError(f"{cohort} bootstrap draws differ from E563")

    high_risk = target <= -STRONG

    def _contrast(cand: str, base: str, role: str) -> dict:
        base_miss = scores[base] >= 0
        cand_miss = scores[cand] >= 0
        return paired_contrast(target, scores[cand], scores[base], draws) | {
            "role": role,
            "strong_high_risk_misses_corrected": int(
                (high_risk & base_miss & ~cand_miss).sum()
            ),
            "strong_high_risk_misses_introduced": int(
                (high_risk & ~base_miss & cand_miss).sum()
            ),
        }

    contrast_specs = (
        ("opened_uniform", "uniform", "e597_replay_vs_e563"),
        ("opened_epi", "epithelial_weighted", "opening_increment_on_e565_mean"),
        ("opened_c24_epi", "untrimmed_c24_epi", "opening_increment_on_c24_epi"),
        ("opened_c24_epi", "rand_drop_c24_epi", "opening_vs_random_drop_c24_epi"),
        ("opened_ms16_24_32_epi", "untrimmed_ms16_24_32_epi", "opening_increment_on_ms_epi"),
        (
            "opened_c24_epi_plus_fcos_inter",
            "untrimmed_c24_epi_plus_fcos_inter",
            "opening_increment_on_e636_c24_inter",
        ),
        (
            "opened_c24_epi_plus_fcos_inter",
            "rand_drop_c24_epi_plus_fcos_inter",
            "opening_vs_random_drop_c24_inter",
        ),
        (
            "opened_c24_epi_plus_fcos_inter",
            "uniform",
            "opened_c24_inter_vs_e563",
        ),
        (
            "opened_ms16_24_32_epi_plus_fcos_inter",
            "untrimmed_ms16_24_32_epi_plus_fcos_inter",
            "opening_increment_on_e636_ms_inter",
        ),
        (
            "opened_ms16_24_32_epi_plus_fcos_inter",
            "uniform",
            "opened_ms_inter_vs_e563",
        ),
        (
            "opened_c32_epi_plus_fcos_inter",
            "untrimmed_c24_epi_plus_fcos_inter",
            "opened_c32_inter_vs_e636_c24_inter",
        ),
    )
    return {
        "slides": len(target),
        "high_risk": int((target < 0.0).sum()),
        "strong_high_risk": int(high_risk.sum()),
        "bootstrap_draw_sha256": actual_draw_sha,
        "replays_max_abs_diff": replays,
        "arm_metrics": metrics,
        "contrasts": {
            f"{c}_minus_{b}": _contrast(c, b, role) for c, b, role in contrast_specs
        },
    }


def run(config: dict, scratch: Path, threads: int = 4) -> dict:
    started = perf_counter()
    _record_stage(scratch, "startup")
    refuse_unpublished({"h1_cm5_parent": config["archive"]})
    cohort = load_dev_cohort(config)
    ids = cohort.ids
    splits = cohort.splits
    folds = cohort.folds
    families = cohort.families
    target = cohort.target
    train = cohort.train_idx
    val = cohort.val_idx
    _record_stage(scratch, "cohort_loaded")

    train_density, val_density = fetch_fcos_densities(
        ids[train], ids[val], config["fcos"]
    )
    density = np.empty(len(ids), dtype=np.float64)
    density[train] = train_density
    density[val] = val_density
    log_density = np.log1p(density)
    _record_stage(scratch, "fcos_loaded")

    entries, cm5_cells, lattice_receipts = load_selection_and_cm5_lattice(
        config["selection"], cohort.roster, ids, scratch
    )
    _record_stage(scratch, "cm5_lattice_loaded")

    archives, archive_receipts = open_archives(config["archive"], cohort.roster)
    if archive_receipts != config["archive"]["inventory"]:
        raise ValueError("H1 CM5 parent archive inventory changed")

    def _pass1(idx: int):
        slide = str(ids[idx])
        sp = str(splits[idx])
        archive = archives[sp]
        vectors, w_epi, _, clean_xy, n_parent = extract_clean_bag(
            archive.table(slide, scratch, list(COLUMNS)), slide
        )
        e = entries[slide]
        origin = np.array([e["grid_origin_x"], e["grid_origin_y"]], dtype=np.int64)
        stride = np.array([e["stride_x"], e["stride_y"]], dtype=np.int64)
        m_open, fallback = opened_keep_mask(cm5_cells[idx], clean_xy, origin, stride)
        removed = int((~m_open).sum())
        m_rand = count_matched_random_mask(slide, len(vectors), removed)

        mu_u = vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
        mu_e = np.average(vectors, axis=0, weights=w_epi).astype(np.float32)
        mu_ou = vectors[m_open].mean(axis=0, dtype=np.float64).astype(np.float32)
        mu_oe = np.average(vectors[m_open], axis=0, weights=w_epi[m_open]).astype(
            np.float32
        )
        mu_re = np.average(vectors[m_rand], axis=0, weights=w_epi[m_rand]).astype(
            np.float32
        )
        samp_u = subsample_tiles(vectors, slide)
        samp_o = subsample_tiles(vectors[m_open], slide)
        samp_r = subsample_tiles(vectors[m_rand], slide)
        return (
            mu_u,
            mu_e,
            mu_ou,
            mu_oe,
            mu_re,
            samp_u,
            samp_o,
            samp_r,
            m_open,
            m_rand,
            clean_xy,
            n_parent,
            removed,
            fallback,
        )

    n_all = len(ids)
    mean_u = np.empty((n_all, WIDTH), dtype=np.float32)
    mean_e = np.empty((n_all, WIDTH), dtype=np.float32)
    mean_ou = np.empty((n_all, WIDTH), dtype=np.float32)
    mean_oe = np.empty((n_all, WIDTH), dtype=np.float32)
    mean_re = np.empty((n_all, WIDTH), dtype=np.float32)
    samples_u: list[np.ndarray] = []
    samples_o: list[np.ndarray] = []
    samples_r: list[np.ndarray] = []
    opened_masks: list[np.ndarray] = []
    rand_masks: list[np.ndarray] = []
    parent_counts = {"train": 0, "val": 0}
    clean_counts = {"train": 0, "val": 0}
    removed_counts = {"train": 0, "val": 0}
    fallback_slides = {"train": 0, "val": 0}
    coord_hashes = {"train": hashlib.sha256(), "val": hashlib.sha256()}

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, item in enumerate(pool.map(_pass1, range(n_all))):
            (
                mu_u,
                mu_e,
                mu_ou,
                mu_oe,
                mu_re,
                samp_u,
                samp_o,
                samp_r,
                m_open,
                m_rand,
                clean_xy,
                n_parent,
                removed,
                fallback,
            ) = item
            sp = str(splits[idx])
            mean_u[idx] = mu_u
            mean_e[idx] = mu_e
            mean_ou[idx] = mu_ou
            mean_oe[idx] = mu_oe
            mean_re[idx] = mu_re
            samples_u.append(samp_u)
            samples_o.append(samp_o)
            samples_r.append(samp_r)
            opened_masks.append(m_open)
            rand_masks.append(m_rand)
            parent_counts[sp] += n_parent
            clean_counts[sp] += len(clean_xy)
            removed_counts[sp] += removed
            fallback_slides[sp] += int(fallback)
            coord_hashes[sp].update(np.asarray((len(clean_xy),), dtype="<i8").tobytes())
            coord_hashes[sp].update(
                np.ascontiguousarray(clean_xy, dtype="<i8").tobytes()
            )

    if config.get("verify_parent_counts", True):
        if parent_counts != PARENT_TILES or clean_counts != RESIDUAL_TILES:
            raise ValueError(f"Tile counts mismatch: {parent_counts}, {clean_counts}")
        observed_coords = {sp: h.hexdigest() for sp, h in coord_hashes.items()}
        if observed_coords != RESIDUAL_COORDINATES:
            raise ValueError(f"Residual90 coordinate digest mismatch: {observed_coords}")
    _record_stage(scratch, "pass1_complete")

    with threadpool_limits(limits=threads, user_api="blas"):
        s_u = score_cohorts(mean_u, target, families, folds, train, val)
        s_e = score_cohorts(mean_e, target, families, folds, train, val)
        s_ou = score_cohorts(mean_ou, target, families, folds, train, val)
        s_oe = score_cohorts(mean_oe, target, families, folds, train, val)

    oof_scores: dict[str, np.ndarray] = {
        "uniform": s_u["grouped_oof_1428"],
        "epithelial_weighted": s_e["grouped_oof_1428"],
        "opened_uniform": s_ou["grouped_oof_1428"],
        "opened_epi": s_oe["grouped_oof_1428"],
    }
    val_scores: dict[str, np.ndarray] = {
        "uniform": s_u["validation_304"],
        "epithelial_weighted": s_e["validation_304"],
        "opened_uniform": s_ou["validation_304"],
        "opened_epi": s_oe["validation_304"],
    }

    gm_eu = mean_e.astype(np.float64) @ mean_e.astype(np.float64).T
    gm_eo = mean_oe.astype(np.float64) @ mean_oe.astype(np.float64).T
    gm_er = mean_re.astype(np.float64) @ mean_re.astype(np.float64).T

    outer_splits = cross_validation(train, folds, families, target)
    val_fit = purged_indices(families, train, val)

    oof_betas: list[dict] = []
    with threadpool_limits(limits=threads, user_api="blas"):
        for fold_id, fit_idx, held_idx in outer_splits:
            _record_stage(scratch, f"oof_fold_{int(fold_id)}")
            m_u = fit_multiscale_prototypes(
                np.concatenate([samples_u[int(i)] for i in fit_idx], axis=0),
                SCALES,
                PCA_DIM,
                PROTO_SEED,
            )
            m_o = fit_multiscale_prototypes(
                np.concatenate([samples_o[int(i)] for i in fit_idx], axis=0),
                SCALES,
                PCA_DIM,
                PROTO_SEED,
            )
            m_r = fit_multiscale_prototypes(
                np.concatenate([samples_r[int(i)] for i in fit_idx], axis=0),
                (SCALES[1],),
                PCA_DIM,
                PROTO_SEED,
            )
            blocks = _encode_fold_arms(
                train, ids, splits, archives, opened_masks, rand_masks, m_u, m_o, m_r, scratch
            )
            fold_preds, fold_betas = _score_split(
                train, fit_idx, held_idx, blocks, gm_eu, gm_eo, gm_er, target, log_density, families, folds
            )
            oof_betas.append({"fold": int(fold_id), "betas": fold_betas})
            held_pos = np.searchsorted(train, held_idx)
            for arm, vals in fold_preds.items():
                if arm not in oof_scores:
                    oof_scores[arm] = np.full(len(train), np.nan, dtype=np.float64)
                oof_scores[arm][held_pos] = vals

        _record_stage(scratch, "val_refit")
        vm_u = fit_multiscale_prototypes(
            np.concatenate([samples_u[int(i)] for i in val_fit], axis=0),
            SCALES,
            PCA_DIM,
            PROTO_SEED,
        )
        vm_o = fit_multiscale_prototypes(
            np.concatenate([samples_o[int(i)] for i in val_fit], axis=0),
            SCALES,
            PCA_DIM,
            PROTO_SEED,
        )
        vm_r = fit_multiscale_prototypes(
            np.concatenate([samples_r[int(i)] for i in val_fit], axis=0),
            (SCALES[1],),
            PCA_DIM,
            PROTO_SEED,
        )
        all_val_idx = np.concatenate([val_fit, val])
        val_blocks = _encode_fold_arms(
            all_val_idx, ids, splits, archives, opened_masks, rand_masks, vm_u, vm_o, vm_r, scratch
        )
        val_preds, val_betas = _score_split(
            all_val_idx, val_fit, val, val_blocks, gm_eu, gm_eo, gm_er, target, log_density, families, folds
        )
        val_scores.update(val_preds)

    _record_stage(scratch, "summarize_oof")
    oof_summary = summarize_cohort(
        "grouped_oof_1428", target[train], families[train], oof_scores, config["witness"]
    )
    _record_stage(scratch, "summarize_val")
    val_summary = summarize_cohort(
        "validation_304", target[val], families[val], val_scores, config["witness"]
    )
    cohorts_out = {
        "grouped_oof_1428": oof_summary,
        "validation_304": val_summary,
    }
    _record_stage(scratch, "done")
    return {
        "experiment": EXPERIMENT,
        "scales": list(SCALES),
        "primary_cohort": "grouped_oof_1428",
        "archive_inputs": archive_receipts,
        "lattice_inputs": lattice_receipts,
        "opening_coverage": {
            sp: {
                "clean_tiles": clean_counts[sp],
                "removed_tiles": removed_counts[sp],
                "removed_fraction": removed_counts[sp] / float(clean_counts[sp]),
                "fallback_slides": fallback_slides[sp],
            }
            for sp in ("train", "val")
        },
        "fcos_betas": {"grouped_oof_1428": oof_betas, "validation_304": val_betas},
        "test_inputs": [],
        "cohorts": cohorts_out,
        "elapsed_seconds": round(perf_counter() - started, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=args.threads):
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        result = run(config, Path(args.scratch), threads=args.threads)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
