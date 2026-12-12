"""E633: Exact PANTHER C=24 per-prototype attribution and pyramidal OME-TIFF xOpat viewer maps.

Replays E621's leading H-optimus-1 L1 CM5 residual90 PANTHER C=24 + mean ridge model on
the 1,428 training slides (training/OOF slides only; test split is never opened), then:

1. Recovers exact primal weights (w_mean, w_pi, w_shift_c for c=0..23) inside every fold
   and verifies the exact additive decomposition identity
       intercept + mean_contrib + sum_c proto_contrib[c] == dual_pred
   to <= 1e-10.
2. Fits a full-training C=24 reference dictionary (all 1,428 training slides, PROTO_SEED)
   for consistent global prototype indexing across the xOpat gallery and computes exact
   per-prototype additive contributions and E621-vs-E563 sign-rescue attributions.
3. Selects 24 representative training slides (8 strongest high-risk, 8 strongest low-risk,
   and up to 8 slides where PANTHER C=24 corrected an E563 wrong sign — 1 slide/family).
4. Renders per-slide pyramidal OME-TIFF overlays on the native L1 WSI coordinate frame:
   - Per-slide 99th-percentile normalized High-Risk and Low-Risk exact prototype-shift
     tile contribution heatmaps (eliminating cohort-wide uint8 clipping).
   - Continuous [0, 255] spatial responsibility maps for the top-3 High-Risk and top-3
     Low-Risk prototypes.
5. Logs all OME-TIFFs and an interactive HTML gallery with live xOpat v3 multi-layer
   viewer URLs (build_xopat_viewer_url) to MLflow experiment 3, and writes a slide-ID-free
   aggregate prototype summary JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import tifffile
from threadpoolctl import threadpool_limits

from ml.explainability.tile_removal_viewer import SlideGeometry, tile_rectangles
from ml.explainability.xopat_links import build_xopat_viewer_url, viewer_data
from preprocessing.slide_statistics import _matrix, _staged_file
from scripts.ml.e595_ridge_core import (
    ALPHA,
    BLOCK_ROWS,
    POOL_WORKERS,
    TOL,
    WIDTH,
    arm_metrics,
    check_embedding_schema,
    cross_validation,
    dual_predictions,
    open_archives,
    refuse_unpublished,
)
from scripts.ml.panther_core import (
    PCA_DIM,
    PROTO_SEED,
    SAMPLE_PER_SLIDE,
    PrototypeModel,
    fit_prototype_models,
    load_dev_cohort,
    panther_blocks,
    sample_slide_mean_and_tiles,
)


EXPERIMENT = "E633"
PROTO_C = 24
NOMINAL_L1_MPP = 0.485
DEFAULT_XOPAT_URL = "https://xopat.rationai.cloud.trusted.e-infra.cz"
ARTIFACT_MOUNT = "secure_mlflow"
ARTIFACT_ROOT = "panther_c24_xopat"
GALLERY_PER_GROUP = 8
TOP_PROTOS_PER_SIGN = 3
HIGH_RISK_COLORS = ("#d62828", "#f77f00", "#9d4edd")
LOW_RISK_COLORS = ("#1d70b8", "#2a9d8f", "#00b4d8")
CM5_SELECTION_RUN = "6d2c5bc4b2de4f2b9ef5987a163f2518"
CM5_SELECTION_MANIFEST_SHA256 = (
    "5c38b300b83646240d56c2de61ddc2d8971624566c65e6961af3fc505f955f5b"
)
CM5_SELECTION_DIGEST = (
    "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
)
WSI_ROOTS = (
    Path("/mnt/data/MOU/breast/mammaprint"),
    Path("/mnt/projects/quality_control/resampled_mammaprint"),
)


@dataclass(frozen=True)
class PrimalPantherHead:
    """Exact primal decomposition of alpha-1 normalized dual ridge on [mean, pi, shift]."""

    intercept: float
    center_mean: np.ndarray  # (D,)
    center_pi: np.ndarray  # (C,)
    center_shift: np.ndarray  # (C, D)
    w_mean: np.ndarray  # (D,)
    w_pi: np.ndarray  # (C,)
    w_shift: np.ndarray  # (C, D)
    components: int
    width: int


def recover_primal_panther_head(
    means: np.ndarray,
    pis: np.ndarray,
    shifts: np.ndarray,
    target: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
) -> tuple[PrimalPantherHead, np.ndarray]:
    """Fit exact dual ridge and recover exact primal weights verified to <= 1e-10."""
    c = pis.shape[1]
    d = means.shape[1]
    x = np.concatenate(
        [
            means.astype(np.float64, copy=False),
            pis.astype(np.float64, copy=False),
            shifts.reshape(len(means), c * d).astype(np.float64, copy=False),
        ],
        axis=1,
    )
    gram = x @ x.T
    pred, coefficients, intercept, variance = dual_predictions(
        gram, target, fit_idx, held_idx, ALPHA
    )
    pred = pred[:, 0]
    center = x[fit_idx].mean(axis=0)
    w = ((x[fit_idx] - center).T @ coefficients[:, 0]) / variance

    head = PrimalPantherHead(
        intercept=float(intercept),
        center_mean=center[:d],
        center_pi=center[d : d + c],
        center_shift=center[d + c :].reshape(c, d),
        w_mean=w[:d],
        w_pi=w[d : d + c],
        w_shift=w[d + c :].reshape(c, d),
        components=c,
        width=d,
    )

    mean_c, proto_c = decompose_slide_contributions(
        head, means[held_idx], pis[held_idx], shifts[held_idx]
    )
    reconstructed = head.intercept + mean_c + proto_c.sum(axis=1)
    if not np.allclose(reconstructed, pred, rtol=0.0, atol=1e-10):
        max_err = float(np.max(np.abs(reconstructed - pred)))
        raise RuntimeError(
            f"Primal PANTHER decomposition disagreed with dual ridge by {max_err:.3e}"
        )
    return head, pred


def decompose_slide_contributions(
    head: PrimalPantherHead,
    means: np.ndarray,
    pis: np.ndarray,
    shifts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean_contrib (N,), proto_contrib (N, C)) summing + intercept to pred."""
    m = means.astype(np.float64, copy=False)
    p = pis.astype(np.float64, copy=False)
    s = shifts.reshape(len(m), head.components, head.width).astype(
        np.float64, copy=False
    )
    mean_contrib = (m - head.center_mean[None, :]) @ head.w_mean
    pi_contrib = (p - head.center_pi[None, :]) * head.w_pi[None, :]
    shift_contrib = np.einsum(
        "ncd,cd->nc", s - head.center_shift[None, :, :], head.w_shift
    )
    return mean_contrib, pi_contrib + shift_contrib


def tile_prototype_attributions(
    matrix: np.ndarray,
    model: PrototypeModel,
    head: PrimalPantherHead,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (resp (N, C), tile_shift_contrib (N,)) with exact shift-sum identity.

    The sum of ``tile_shift_contrib`` across all N tiles equals
    ``sum_c <w_shift[c], sqrt(pi_c) * (mu_c - bag_mean)>`` exactly.
    Negative values push MammaPrint index lower (High-Risk direction);
    positive values push MammaPrint index higher (Low-Risk direction).
    """
    x = matrix.astype(np.float64, copy=False)
    projected = model.pca.transform(matrix.astype(np.float32, copy=False))
    resp = model.gmm.predict_proba(projected).astype(np.float64, copy=False)
    n = float(len(x))
    pi = resp.sum(axis=0) / n
    bag_mean = x.mean(axis=0)
    centered = x - bag_mean[None, :]
    dots = centered @ head.w_shift.T
    inv_scale = np.where(pi > 1e-12, 1.0 / (n * np.sqrt(np.maximum(pi, 1e-12))), 0.0)
    tile_contrib = (resp * dots) @ inv_scale
    return resp, tile_contrib


def normalize_signed_channel(values: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    """Per-slide robust [0, 255] uint8 normalization for non-negative intensities."""
    arr = np.maximum(0.0, values.astype(np.float64, copy=False))
    positive = arr[arr > 0.0]
    if len(positive) == 0:
        return np.zeros(len(arr), dtype=np.uint8)
    scale = float(np.percentile(positive, percentile))
    if not math.isfinite(scale) or scale <= 0.0:
        scale = float(positive.max())
    if scale <= 0.0:
        return np.zeros(len(arr), dtype=np.uint8)
    clipped = np.clip(arr / scale, 0.0, 1.0)
    return np.rint(clipped * 255.0).astype(np.uint8)


def write_value_overlay(
    path: Path,
    rectangles: np.ndarray,
    values: np.ndarray,
    geometry: SlideGeometry,
) -> None:
    """Stream a grayscale uint8 pyramidal OME-TIFF on the selected level's WSI frame."""
    if len(rectangles) != len(values):
        raise ValueError("Rectangles and uint8 tile values must have equal length")
    tile = 256
    factors = [1]
    while math.ceil(max(geometry.width, geometry.height) / factors[-1]) > tile:
        factors.append(factors[-1] * 2)

    u8 = values.astype(np.uint8, copy=False)
    nonzero_idx = np.flatnonzero(u8 > 0)
    active_rects = rectangles[nonzero_idx]
    active_vals = u8[nonzero_idx]

    def tiles(factor: int, width: int, height: int):
        intersections: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = {}
        for (x0, y0, x1, y1), val in zip(
            active_rects.tolist(), active_vals.tolist(), strict=True
        ):
            fx0, fy0 = x0 // factor, y0 // factor
            fx1, fy1 = math.ceil(x1 / factor), math.ceil(y1 / factor)
            for tx in range(fx0 // tile, (fx1 - 1) // tile + 1):
                for ty in range(fy0 // tile, (fy1 - 1) // tile + 1):
                    intersections.setdefault((tx, ty), []).append(
                        (fx0, fy0, fx1, fy1, val)
                    )
        for y in range(0, height, tile):
            for x in range(0, width, tile):
                pixels = np.zeros((tile, tile), dtype=np.uint8)
                for fx0, fy0, fx1, fy1, val in intersections.get(
                    (x // tile, y // tile), ()
                ):
                    ys = slice(max(0, fy0 - y), fy1 - y)
                    xs = slice(max(0, fx0 - x), fx1 - x)
                    pixels[ys, xs] = np.maximum(pixels[ys, xs], val)
                yield pixels

    path.parent.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffWriter(path, bigtiff=True, ome=True) as writer:
        for i, factor in enumerate(factors):
            width = math.ceil(geometry.width / factor)
            height = math.ceil(geometry.height / factor)
            metadata = {
                "axes": "YX",
                "UUID": str(uuid5(NAMESPACE_URL, "mammaprint:" + path.name)),
                "PhysicalSizeX": geometry.mpp_x,
                "PhysicalSizeY": geometry.mpp_y,
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeYUnit": "µm",
            }
            writer.write(
                tiles(factor, width, height),
                shape=(height, width),
                dtype=np.uint8,
                photometric="minisblack",
                tile=(tile, tile),
                compression="deflate",
                resolution=(
                    10000 / (geometry.mpp_x * factor),
                    10000 / (geometry.mpp_y * factor),
                ),
                resolutionunit="CENTIMETER",
                metadata=None if i else metadata,
                subifds=None if i else len(factors) - 1,
                subfiletype=1 if i else 0,
            )


def build_panther_xopat_url(
    xopat_url: str,
    wsi_path: str,
    experiment_id: str,
    run_id: str,
    layers: list[dict[str, str | float | bool]],
    *,
    artifact_mount: str = ARTIFACT_MOUNT,
    artifact_root: str = ARTIFACT_ROOT,
) -> str:
    """Build a multi-layer xOpat v3 viewer URL for PANTHER prototype & shift overlays."""
    bg = PurePosixPath(wsi_path)
    if bg.is_absolute():
        if bg.parts[1:2] != ("mnt",):
            raise ValueError(f"WSI path must lie under /mnt: {wsi_path}")
        bg = PurePosixPath(*bg.parts[2:])

    data_entries = [viewer_data(bg.as_posix())]
    shaders: dict[str, dict] = {}
    for idx, layer in enumerate(layers, start=1):
        artifact = (
            PurePosixPath(artifact_mount)
            / str(experiment_id)
            / str(run_id)
            / "artifacts"
            / artifact_root
            / PurePosixPath(str(layer["relpath"]))
        )
        data_entries.append(viewer_data(artifact.as_posix(), lossless=True))
        shaders[str(layer["key"])] = {
            "name": str(layer["name"]),
            "type": "heatmap",
            "dataReferences": [idx],
            "fixed": False,
            "visible": bool(layer["visible"]),
            "params": {
                "color": str(layer["color"]),
                "opacity": float(layer["opacity"]),
            },
        }

    session = {
        "params": {},
        "data": data_entries,
        "background": [
            {"dataReference": 0, "name": "H&E Slide", "visualizationIndex": 0}
        ],
        "visualizations": [
            {
                "name": "PANTHER C=24 Prototype & Shift Maps",
                "shaders": shaders,
            }
        ],
    }
    return build_xopat_viewer_url(xopat_url, session)


def select_gallery_slides(
    train_ids: np.ndarray,
    families: np.ndarray,
    target: np.ndarray,
    e563_oof: np.ndarray,
    e621_oof: np.ndarray,
    per_group: int = GALLERY_PER_GROUP,
) -> list[dict]:
    """Select up to 3*per_group representative slides (1 per family): HR, LR, E621-rescued."""
    used_families: set[str] = set()
    chosen: list[dict] = []

    def take_indices(indices: list[int], group: str) -> None:
        count = 0
        for idx in indices:
            fam = str(families[idx])
            if fam in used_families:
                continue
            used_families.add(fam)
            chosen.append(
                {
                    "row": int(idx),
                    "slide_id": str(train_ids[idx]),
                    "group": group,
                    "assay_index": float(target[idx]),
                    "e563_oof": float(e563_oof[idx]),
                    "e621_oof": float(e621_oof[idx]),
                }
            )
            count += 1
            if count >= per_group:
                break

    true_hr = target < 0.0
    rescued = np.flatnonzero(
        ((e563_oof < 0.0) != true_hr) & ((e621_oof < 0.0) == true_hr)
    )
    rescued_order = rescued[np.argsort(-np.abs(e621_oof[rescued] - e563_oof[rescued]))]
    take_indices(rescued_order.tolist(), "e621_sign_rescued")
    take_indices(np.argsort(e621_oof).tolist(), "predicted_high_risk")
    take_indices(np.argsort(-e621_oof).tolist(), "predicted_low_risk")
    return chosen


def render_gallery_html(
    proto_rows: list[dict],
    gallery_entries: list[dict],
    run_id: str,
    experiment_id: str,
) -> str:
    """Render a self-contained HTML report with prototype statistics and live xOpat links."""
    p_rows_html = "\n".join(
        f"<tr><td>P{r['prototype']:02d}</td>"
        f"<td>{r['mean_pi']:.4f}</td>"
        f"<td>{r['mean_contrib']:+.5f}</td>"
        f"<td>{r['sd_contrib']:.5f}</td>"
        f"<td>{r['hr_minus_lr_contrib']:+.5f}</td>"
        f"<td>{html.escape(r['direction'])}</td></tr>"
        for r in proto_rows
    )
    g_rows_html = "\n".join(
        f"<tr><td>{html.escape(g['code'])}</td>"
        f"<td>{html.escape(g['group'])}</td>"
        f"<td>{g['assay_index']:+.3f}</td>"
        f"<td>{g['e563_oof']:+.3f}</td>"
        f"<td>{g['e621_oof']:+.3f}</td>"
        f"<td>{html.escape(g['top_prototypes'])}</td>"
        f"<td><a href=\"{html.escape(g['xopat_url'])}\" target=\"_blank\" rel=\"noopener\">Open in xOpat</a></td></tr>"
        for g in gallery_entries
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>E633 PANTHER C=24 Spatial Prototype Maps (xOpat Gallery)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #1b1f23; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0 32px; font-size: 13px; }}
  th, td {{ border: 1px solid #d0d7de; padding: 6px 10px; text-align: left; }}
  th {{ background: #f6f8fa; }}
  a {{ color: #0969da; font-weight: 600; }}
</style>
</head>
<body>
<h1>E633 — PANTHER C=24 Prototype Attribution &amp; xOpat Spatial Gallery</h1>
<p>MLflow Experiment {html.escape(str(experiment_id))}, Run <code>{html.escape(run_id)}</code>.
Each xOpat link opens the H&amp;E WSI with per-slide 99th-percentile normalized High-Risk (red) and
Low-Risk (blue) exact prototype-shift tile heatmaps plus toggleable spatial responsibility maps
for the top-3 High-Risk and top-3 Low-Risk morphological prototypes.</p>

<h2>Gallery Slides ({len(gallery_entries)} Training Slides, 1 per Family)</h2>
<table>
<thead><tr><th>Code</th><th>Group</th><th>Assay Index</th><th>E563 OOF</th><th>E621 OOF</th><th>Top Active Prototypes</th><th>xOpat Viewer</th></tr></thead>
<tbody>
{g_rows_html}
</tbody>
</table>

<h2>Prototype Attribution Ranking (C=24 Global Training Dictionary)</h2>
<table>
<thead><tr><th>Prototype</th><th>Mean &pi;<sub>c</sub></th><th>Mean Contrib</th><th>SD Contrib</th><th>True HR &minus; LR</th><th>Direction</th></tr></thead>
<tbody>
{p_rows_html}
</tbody>
</table>
</body>
</html>
"""


def verify_cm5_selection_manifest(
    manifest_path: Path,
    slides: set[str],
    *,
    expected_file_sha256: str | None = CM5_SELECTION_MANIFEST_SHA256,
    expected_digest: str = CM5_SELECTION_DIGEST,
    wsi_roots: tuple[Path, ...] = WSI_ROOTS,
) -> dict[str, dict]:
    """Verify pinned CM5 selection manifest (file SHA-256 + canonical body digest)."""
    raw = manifest_path.read_bytes()
    if (
        expected_file_sha256 is not None
        and hashlib.sha256(raw).hexdigest() != expected_file_sha256
    ):
        raise ValueError("CM5 selection manifest file SHA-256 mismatch")
    manifest = json.loads(raw.decode("utf-8"))
    body = {k: v for k, v in manifest.items() if k != "digest"}
    recomputed = hashlib.sha256(
        json.dumps(body, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    if manifest.get("digest") != recomputed or recomputed != expected_digest:
        raise ValueError("CM5 selection manifest canonical digest mismatch")
    if manifest.get("level") != 1:
        raise ValueError("Expected level-1 CM5 selection manifest")
    rows = {r["slide_id"]: r for r in manifest["slides"] if r["slide_id"] in slides}
    if set(rows) != slides:
        raise ValueError("Pinned CM5 selection manifest lacks gallery slides")
    geometry: dict[str, dict] = {}
    for slide, row in rows.items():
        path = Path(row["path"])
        if (
            not any(path.is_relative_to(root) for root in wsi_roots)
            or ".." in path.parts
        ):
            raise ValueError("Gallery WSI lies outside mounted read-only WSI roots")
        if row["split"] != "train":
            raise ValueError("Only training slides are allowed in gallery")
        if row["tile_extent_x"] != row["tile_extent_y"]:
            raise ValueError("Expected square tiles")
        geometry[slide] = {
            "path": str(path),
            "level": int(row["level"]),
            "extent": int(row["tile_extent_x"]),
        }
    return geometry


def _load_verified_cm5_geometry(work: Path, slides: set[str]) -> dict[str, dict]:
    """Fetch pinned CM5 selection manifest and resolve read-only WSI paths."""
    from mlflow.artifacts import download_artifacts

    work.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(
        download_artifacts(
            run_id=CM5_SELECTION_RUN,
            artifact_path="selection/manifest.json",
            dst_path=str(work),
        )
    )
    return verify_cm5_selection_manifest(manifest_path, slides)


def _record_stage(scratch: Path, stage: str) -> None:
    """Write a non-identifying pipeline stage name for privacy-safe error reporting."""
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "e633.stage").write_text(stage, encoding="utf-8")


def run(config: dict, scratch: Path, output_dir: Path) -> dict:
    import mlflow

    started = perf_counter()
    _record_stage(scratch, "startup")
    refuse_unpublished({"h1": config["archive"]})
    cohort = load_dev_cohort(config)
    _record_stage(scratch, "cohort_loaded")
    roster = cohort.roster
    ids = cohort.ids
    target = cohort.target
    families = cohort.families
    folds = cohort.folds
    train_idx = cohort.train_idx

    cv_splits = list(cross_validation(train_idx, folds, families, target))
    archives, receipts = open_archives(config["archive"], roster)
    if (
        receipts["train"]["inventory_sha256"]
        != config["archive"]["inventory"]["train"]["inventory_sha256"]
    ):
        raise ValueError("H1 residual90 train archive inventory SHA-256 mismatch")

    n_train = len(train_idx)
    train_ids = ids[train_idx]
    train_target = target[train_idx]
    train_families = families[train_idx]
    train_archive = archives["train"]
    stage_dir = scratch / "h1_train"
    stage_dir.mkdir(parents=True, exist_ok=True)

    means = np.empty((n_train, WIDTH), dtype=np.float32)
    samples: list[np.ndarray | None] = [None] * n_train

    def load_one(local_i: int) -> tuple[int, np.ndarray, np.ndarray]:
        slide = str(train_ids[local_i])
        info = train_archive.files[slide]
        with _staged_file(
            train_archive.uri,
            train_archive.directory,
            info["name"],
            info["bytes"],
            stage_dir,
        ) as path:
            m, s, _ = sample_slide_mean_and_tiles(path, slide, WIDTH, SAMPLE_PER_SLIDE)
        return local_i, m, s

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for local_i, m, s in pool.map(load_one, range(n_train)):
            means[local_i] = m
            samples[local_i] = s
    sample_list = [s for s in samples if s is not None]

    g_mean = means.astype(np.float64) @ means.astype(np.float64).T
    e563_oof = np.full(n_train, np.nan, dtype=np.float64)
    e621_oof = np.full(n_train, np.nan, dtype=np.float64)
    global_to_local = {int(g): i for i, g in enumerate(train_idx)}

    for _, fit_g, held_g in cv_splits:
        fit_l = np.array([global_to_local[int(g)] for g in fit_g], dtype=np.int64)
        held_l = np.array([global_to_local[int(g)] for g in held_g], dtype=np.int64)
        e563_oof[held_l] = dual_predictions(g_mean, train_target, fit_l, held_l, ALPHA)[
            0
        ][:, 0]

        fit_tiles = np.concatenate([sample_list[int(i)] for i in fit_l], axis=0)
        fold_model = fit_prototype_models(fit_tiles, (PROTO_C,), PCA_DIM, PROTO_SEED)[
            PROTO_C
        ]
        pis = np.empty((n_train, PROTO_C), dtype=np.float32)
        shifts = np.empty((n_train, PROTO_C, WIDTH), dtype=np.float32)

        def enc_fold(
            local_i: int, model: PrototypeModel = fold_model
        ) -> tuple[int, np.ndarray, np.ndarray]:
            slide = str(train_ids[local_i])
            info = train_archive.files[slide]
            chunks = []
            with _staged_file(
                train_archive.uri,
                train_archive.directory,
                info["name"],
                info["bytes"],
                stage_dir,
            ) as path, pq.ParquetFile(path) as source:
                check_embedding_schema(source.schema_arrow, WIDTH)
                for batch in source.iter_batches(
                    batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
                ):
                    chunks.append(_matrix(batch["embedding"], WIDTH))
            blk = panther_blocks(np.concatenate(chunks, axis=0), model, include_sd=False)
            return local_i, blk["pi"], blk["shift"].reshape(PROTO_C, WIDTH)

        with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
            for local_i, pi, sh in pool.map(enc_fold, range(n_train)):
                pis[local_i] = pi
                shifts[local_i] = sh

        _, fold_pred = recover_primal_panther_head(
            means, pis, shifts, train_target, fit_l, held_l
        )
        e621_oof[held_l] = fold_pred

    e563_m = arm_metrics(train_target, e563_oof)
    e563_diff = {
        k: abs(float(e563_m[k]) - float(config["baseline"]["grouped_oof_1428"][k]))
        for k in ("auroc", "index_mae")
    }
    if max(e563_diff.values()) > TOL:
        raise ValueError(f"E563 replay failed: {e563_diff}")
    _record_stage(scratch, "oof_complete")

    # Global training C=24 dictionary + primal head for unified gallery prototype indices.
    all_tiles = np.concatenate(sample_list, axis=0)
    global_model = fit_prototype_models(all_tiles, (PROTO_C,), PCA_DIM, PROTO_SEED)[
        PROTO_C
    ]
    g_pis = np.empty((n_train, PROTO_C), dtype=np.float32)
    g_shifts = np.empty((n_train, PROTO_C, WIDTH), dtype=np.float32)

    def enc_global(local_i: int) -> tuple[int, np.ndarray, np.ndarray]:
        slide = str(train_ids[local_i])
        info = train_archive.files[slide]
        chunks = []
        with _staged_file(
            train_archive.uri,
            train_archive.directory,
            info["name"],
            info["bytes"],
            stage_dir,
        ) as path, pq.ParquetFile(path) as source:
            for batch in source.iter_batches(
                batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
            ):
                chunks.append(_matrix(batch["embedding"], WIDTH))
        blk = panther_blocks(
            np.concatenate(chunks, axis=0), global_model, include_sd=False
        )
        return local_i, blk["pi"], blk["shift"].reshape(PROTO_C, WIDTH)

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for local_i, pi, sh in pool.map(enc_global, range(n_train)):
            g_pis[local_i] = pi
            g_shifts[local_i] = sh

    all_idx = np.arange(n_train, dtype=np.int64)
    global_head, _ = recover_primal_panther_head(
        means, g_pis, g_shifts, train_target, all_idx, all_idx
    )
    _, proto_contribs = decompose_slide_contributions(
        global_head, means, g_pis, g_shifts
    )

    hr_mask = train_target < 0.0
    lr_mask = ~hr_mask
    proto_rows = []
    for c in range(PROTO_C):
        hr_lr_gap = float(
            proto_contribs[hr_mask, c].mean() - proto_contribs[lr_mask, c].mean()
        )
        proto_rows.append(
            {
                "prototype": c,
                "mean_pi": float(g_pis[:, c].mean()),
                "mean_contrib": float(proto_contribs[:, c].mean()),
                "sd_contrib": float(proto_contribs[:, c].std()),
                "hr_minus_lr_contrib": hr_lr_gap,
                "direction": "high_risk" if hr_lr_gap < 0.0 else "low_risk",
            }
        )
    proto_rows.sort(key=lambda r: r["hr_minus_lr_contrib"])
    top_hr_protos = [r["prototype"] for r in proto_rows[:TOP_PROTOS_PER_SIGN]]
    top_lr_protos = [r["prototype"] for r in proto_rows[-TOP_PROTOS_PER_SIGN:][::-1]]
    _record_stage(scratch, "global_c24_complete")

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", "http://mlflow-s3.rationai-mlflow"
    )
    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = str(config.get("mlflow_experiment_id", "3"))
    xopat_url = str(config.get("xopat_url", DEFAULT_XOPAT_URL))

    gallery = select_gallery_slides(
        train_ids, train_families, train_target, e563_oof, e621_oof
    )
    _record_stage(scratch, "cm5_geometry_fetch")
    geom_map = _load_verified_cm5_geometry(
        scratch / "cm5_selection", {g["slide_id"] for g in gallery}
    )
    _record_stage(scratch, "cm5_geometry_verified")

    output_dir.mkdir(parents=True, exist_ok=True)
    overlays_root = output_dir / "overlays"
    overlays_root.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(
        experiment_id=experiment_id, run_name="E633-panther-c24-xopat-maps"
    ) as active_run:
        _record_stage(scratch, "overlays_rendering")
        run_id = active_run.info.run_id
        mlflow.set_tags(
            {
                "experiment_code": EXPERIMENT,
                "parent_experiment": "E621",
                "proto_c": str(PROTO_C),
                "cm5_selection_run": CM5_SELECTION_RUN,
            }
        )
        gallery_entries = []
        for idx, g in enumerate(gallery, start=1):
            slide = g["slide_id"]
            code = f"S{idx:02d}"
            g_info = geom_map[slide]
            wsi = Path(g_info["path"])
            wsi_geom = SlideGeometry.from_wsi(wsi, NOMINAL_L1_MPP)

            info = train_archive.files[slide]
            xs_list, ys_list, emb_list = [], [], []
            with _staged_file(
                train_archive.uri,
                train_archive.directory,
                info["name"],
                info["bytes"],
                stage_dir,
            ) as bag_path, pq.ParquetFile(bag_path) as source:
                check_embedding_schema(source.schema_arrow, WIDTH)
                for batch in source.iter_batches(
                    batch_size=BLOCK_ROWS,
                    columns=["x", "y", "embedding"],
                    use_threads=False,
                ):
                    xs_list.append(batch["x"].to_numpy())
                    ys_list.append(batch["y"].to_numpy())
                    emb_list.append(_matrix(batch["embedding"], WIDTH))
            frame = pd.DataFrame(
                {
                    "x": np.concatenate(xs_list, axis=0),
                    "y": np.concatenate(ys_list, axis=0),
                }
            )
            rects = tile_rectangles(frame, int(g_info["extent"]), wsi_geom)
            matrix = np.concatenate(emb_list, axis=0)
            resp, tile_contrib = tile_prototype_attributions(
                matrix, global_model, global_head
            )

            slide_dir = overlays_root / code
            write_value_overlay(
                slide_dir / "panther_hr_shift.ome.tif",
                rects,
                normalize_signed_channel(-tile_contrib),
                wsi_geom,
            )
            write_value_overlay(
                slide_dir / "panther_lr_shift.ome.tif",
                rects,
                normalize_signed_channel(tile_contrib),
                wsi_geom,
            )

            layers: list[dict[str, str | float | bool]] = [
                {
                    "key": "panther_hr_shift",
                    "name": "PANTHER High-Risk Shift",
                    "relpath": f"overlays/{code}/panther_hr_shift.ome.tif",
                    "color": "#e63946",
                    "opacity": 0.55,
                    "visible": True,
                },
                {
                    "key": "panther_lr_shift",
                    "name": "PANTHER Low-Risk Shift",
                    "relpath": f"overlays/{code}/panther_lr_shift.ome.tif",
                    "color": "#1d70b8",
                    "opacity": 0.55,
                    "visible": True,
                },
            ]
            for c_idx, proto in enumerate(top_hr_protos):
                p_path = slide_dir / f"proto_hr_p{proto:02d}.ome.tif"
                vals = np.rint(np.clip(resp[:, proto], 0.0, 1.0) * 255.0).astype(
                    np.uint8
                )
                write_value_overlay(p_path, rects, vals, wsi_geom)
                layers.append(
                    {
                        "key": f"proto_hr_p{proto:02d}",
                        "name": f"Proto P{proto:02d} (HR)",
                        "relpath": f"overlays/{code}/proto_hr_p{proto:02d}.ome.tif",
                        "color": HIGH_RISK_COLORS[c_idx],
                        "opacity": 0.45,
                        "visible": False,
                    }
                )
            for c_idx, proto in enumerate(top_lr_protos):
                p_path = slide_dir / f"proto_lr_p{proto:02d}.ome.tif"
                vals = np.rint(np.clip(resp[:, proto], 0.0, 1.0) * 255.0).astype(
                    np.uint8
                )
                write_value_overlay(p_path, rects, vals, wsi_geom)
                layers.append(
                    {
                        "key": f"proto_lr_p{proto:02d}",
                        "name": f"Proto P{proto:02d} (LR)",
                        "relpath": f"overlays/{code}/proto_lr_p{proto:02d}.ome.tif",
                        "color": LOW_RISK_COLORS[c_idx],
                        "opacity": 0.45,
                        "visible": False,
                    }
                )

            url = build_panther_xopat_url(
                xopat_url, str(wsi), experiment_id, run_id, layers
            )
            row_i = g["row"]
            top3 = np.argsort(-np.abs(proto_contribs[row_i]))[:3]
            top_str = ", ".join(
                f"P{int(c):02d} ({proto_contribs[row_i, int(c)]:+.3f}, pi={g_pis[row_i, int(c)]:.2f})"
                for c in top3
            )
            gallery_entries.append(
                {
                    "code": code,
                    "group": g["group"],
                    "assay_index": g["assay_index"],
                    "e563_oof": g["e563_oof"],
                    "e621_oof": g["e621_oof"],
                    "top_prototypes": top_str,
                    "xopat_url": url,
                }
            )

        report_html = render_gallery_html(
            proto_rows, gallery_entries, run_id, experiment_id
        )
        report_path = output_dir / "panther_c24_xopat_report.html"
        report_path.write_text(report_html, encoding="utf-8")

        _record_stage(scratch, "mlflow_logging")
        mlflow.log_artifacts(str(overlays_root), artifact_path=f"{ARTIFACT_ROOT}/overlays")
        mlflow.log_artifact(str(report_path), artifact_path=f"{ARTIFACT_ROOT}/report")
        mlflow.set_tag(
            "report.artifact", f"{ARTIFACT_ROOT}/report/panther_c24_xopat_report.html"
        )
        _record_stage(scratch, "done")

    summary = {
        "experiment": EXPERIMENT,
        "mlflow_experiment_id": experiment_id,
        "mlflow_run_id": run_id,
        "report_artifact": f"{ARTIFACT_ROOT}/report/panther_c24_xopat_report.html",
        "proto_c": PROTO_C,
        "gallery_slides": len(gallery_entries),
        "top_high_risk_prototypes": top_hr_protos,
        "top_low_risk_prototypes": top_lr_protos,
        "e563_replay_max_abs_diff": e563_diff,
        "e621_oof_auroc": float(arm_metrics(train_target, e621_oof)["auroc"]),
        "prototype_ranking": proto_rows,
        "test_inputs": [],
        "elapsed_seconds": round(perf_counter() - started, 2),
    }
    (output_dir / "prototype-attribution-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=int(os.environ.get("OMP_NUM_THREADS", "4"))):
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        summary = run(config, Path(args.scratch), Path(args.output))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
