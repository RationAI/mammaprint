"""Filter stored FCOS-x101 mitosis candidates with P24 rules + L0 sharpness (E574 stage 1).

One round-robin shard of the 1,732 development slides per CPU Job (train + val
only; test is never listed, referenced or opened; no assay labels are mounted
or read).

For every slide in the shard:
1. Downloads and verifies the slide's original FCOS ``fields.parquet`` and
   ``detections.parquet`` from MLflow (exact reproduction of ``summary.parquet``).
2. Opens the source WSI at level 0 (with FreshReader reopen-on-decode-error
   recovery), the frozen CM5 cancer heatmap, the production residual QC mask
   (``ResidualArtifactsAndCoverage_coverage_mask_<tiff>``), and the production
   epithelium mask (``<tiff>``), verifying aspect/pitch registration explicitly.
3. For every readable FCOS field (both ``sample`` and ``block`` fields):
   - Computes ``residual_clean_fraction`` (fraction of 0 pixels in residual mask),
     clean tumour mm2 (``CM5 >= 128 & residual == 0``), and clean epithelial tumour
     mm2 (``CM5 >= 128 & residual == 0 & epithelium >= 128`` and ``!= 0``).
   - Computes exact L0 field Laplacian variance (OpenCV BT.601 grayscale +
     ksize-1 reflect-101 Laplacian) and grayscale mean on the 1024 x 1024 crop.
4. For every stored candidate (``score >= 0.2``) in readable fields:
   - Extracts its 30 x 30 px L0 RGB ROI (reusing the already-read field crop
     whenever interior) and computes P24 carbon-dust RGB sums, exact Otsu dark-
     object contour size, residual-clean status, and epithelium ROI overlap.
5. Exports a blinded deterministic subset of training positive candidates
   (128 x 128 px L0 crops stratified across kept vs each drop reason) to the
   PVC state folder so a blinded human precision check can run before Stage 2.
6. Publishes per-slide ``fields/<slide_id>.parquet``,
   ``candidates/<slide_id>.parquet``, ``summary.parquet``, and
   ``metadata/shard_manifest.json`` to MLflow experiment 3, with resumable
   progress journaling on PVC.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from scipy import ndimage

from preprocessing.slide_statistics import (
    _local_dir,
    _staged_file,
    file_digest,
    write_json,
)
from scripts.ml.magnification_mask_policies import load_reference_roster


EXPERIMENT = "E574"
EXPERIMENT_ID = "3"
WORKFLOW = "e574-fcos-p24-filtered-mitosis"
SPLITS = ("train", "val")
ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
SELECTION_RUN = "6d2c5bc4b2de4f2b9ef5987a163f2518"
SELECTION_URI = f"mlflow-artifacts:/{EXPERIMENT_ID}/{SELECTION_RUN}/artifacts/selection"
SELECTION_DIGEST = "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
MANIFEST_SHA256 = "5c38b300b83646240d56c2de61ddc2d8971624566c65e6961af3fc505f955f5b"
HEATMAP_EXPERIMENT_ID = "2"
HEATMAP_RUN = "70b1c915966d43e3b5be46668075bd93"
HEATMAP_URI = f"mlflow-artifacts:/{HEATMAP_EXPERIMENT_ID}/{HEATMAP_RUN}/artifacts/heatmaps"
VAL_FCOS_RUN = "2bac62f47e094d08872806075c6f7074"
VAL_FCOS_SUMMARY_BYTES = 21848
VAL_FCOS_SUMMARY_SHA256 = (
    "db2eba4ab2d6af0a02d6280bbca3c059523faae18acf0d45e88ad689f6f36410"
)
FORBIDDEN_TEST_FCOS_RUN = "3a6ae288a51a4a438e0c0b524074d594"
SOURCE_ROOTS = (
    "/mnt/data/MOU/breast/mammaprint",
    "/mnt/projects/quality_control/resampled_mammaprint",
)
EPITHELIUM_ROOT = "/mnt/projects/mammaprint/epithelium_onnx_masks"
QC_MASKS_ROOT = "/mnt/projects/mammaprint/qc_masks"

FIELD = 1024
ROI_SIZE = 30
REVIEW_CROP = 128
SCORE_POSITIVE = 0.548
CM5_PIXEL = 128
EPI_PIXEL = 128
RESIDUAL_FIELD_CUTOFF = 0.90  # strictly greater (> 0.90)
DUST_RGB_SUM_CUTOFF = 40.0
OTSU_MIN_CONTOUR_PX = 3
SUBGRID = 64  # 16 L0 px per cell inside 1024-px field (matches native CM5 grid)
MAX_MASK_PIXELS = 64_000_000
ASPECT_TOL = 0.02
REVIEW_MAX_PER_BUCKET_PER_SLIDE = 1  # spread review crops broadly across slides
REVIEW_SLIDE_MOD = 6  # ~1/6 of training slides contribute crops (~80-120 per bucket total)

# OpenCV 4 cvtColor RGB2GRAY fixed-point BT.601 weights (exact E584 parity)
GRAY_WEIGHTS = np.array((9798, 19235, 3735), dtype=np.int64)
GRAY_SHIFT = 15

FIELDS_SCHEMA = pa.schema(
    [
        ("gx", pa.int64()),
        ("gy", pa.int64()),
        ("x0", pa.int64()),
        ("y0", pa.int64()),
        ("sample", pa.bool_()),
        ("block", pa.int64()),
        ("read_ok", pa.bool_()),
        ("cancer_mm2", pa.float64()),
        ("residual_clean_fraction", pa.float64()),
        ("clean_cancer_mm2", pa.float64()),
        ("epi_gt127_clean_cancer_mm2", pa.float64()),
        ("epi_nonzero_clean_cancer_mm2", pa.float64()),
        ("laplacian_variance_l0", pa.float64()),
        ("gray_mean_l0", pa.float64()),
        ("l0_read_ok", pa.bool_()),
    ]
)

CANDIDATES_SCHEMA = pa.schema(
    [
        ("field", pa.int64()),
        ("x", pa.float64()),
        ("y", pa.float64()),
        ("score", pa.float64()),
        ("in_cancer", pa.bool_()),
        ("cancer_value", pa.int64()),
        ("roi_mean_rgb_sum", pa.float64()),
        ("roi_p05_rgb_sum", pa.float64()),
        ("roi_min_rgb_sum", pa.float64()),
        ("otsu_threshold", pa.int64()),
        ("otsu_largest_area_px", pa.int64()),
        ("otsu_center_area_px", pa.int64()),
        ("otsu_total_fg_px", pa.int64()),
        ("otsu_fg_mean_rgb_sum", pa.float64()),
        ("residual_clean_center", pa.bool_()),
        ("residual_clean_roi_frac", pa.float64()),
        ("epithelium_value_center", pa.int64()),
        ("epithelium_roi_frac_gt127", pa.float64()),
        ("epithelium_roi_frac_nonzero", pa.float64()),
        ("pass_residual", pa.bool_()),
        ("pass_dust", pa.bool_()),
        ("pass_contour", pa.bool_()),
        ("pass_epithelium_gt127", pa.bool_()),
        ("pass_epithelium_nonzero", pa.bool_()),
    ]
)


# ------------------------------------------------------------------ image & P24 pixel rules


def grayscale(rgb: np.ndarray) -> np.ndarray:
    """OpenCV ``COLOR_RGB2GRAY`` on uint8: rounded fixed-point BT.601."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an 8-bit RGB image")
    weighted = rgb.astype(np.int64) @ GRAY_WEIGHTS
    return ((weighted + (1 << (GRAY_SHIFT - 1))) >> GRAY_SHIFT).astype(np.uint8)


def laplacian(gray: np.ndarray) -> np.ndarray:
    """``cv2.Laplacian(gray, cv2.CV_64F, ksize=1)``: 4-neighbour kernel, reflect-101."""
    g = gray.astype(np.float64)
    p = np.pad(g, 1, mode="reflect")
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * g


def field_sharpness(rgb: np.ndarray) -> tuple[float, float]:
    """Population variance of ksize-1 Laplacian and mean of BT.601 grayscale."""
    gray = grayscale(rgb)
    return float(laplacian(gray).var()), float(gray.mean(dtype=np.float64))


def composite_white(region) -> np.ndarray:
    """Composite an RGBA/RGB PIL region onto opaque white."""
    rgba = region.convert("RGBA") if region.mode != "RGBA" else region
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, rgba).convert("RGB"))


def otsu_threshold(gray: np.ndarray) -> int:
    """Exact 8-bit Otsu threshold maximizing between-class variance.

    Returns ``t`` in ``0..255`` matching ``cv2.threshold(..., THRESH_OTSU)``
    where dark foreground pixels satisfy ``gray <= t``.
    """
    if gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError("Expected a non-empty uint8 grayscale array")
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(gray.size)
    if hist.max() == total:
        # Uniform image: return the sole intensity value
        return int(gray.ravel()[0])
    bins = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist)
    w1 = total - w0
    sum_total = float((hist * bins).sum())
    sum0 = np.cumsum(hist * bins)
    valid = (w0 > 0) & (w1 > 0)
    mu0 = np.zeros(256, dtype=np.float64)
    mu1 = np.zeros(256, dtype=np.float64)
    mu0[valid] = sum0[valid] / w0[valid]
    mu1[valid] = (sum_total - sum0[valid]) / w1[valid]
    between = w0 * w1 * (mu0 - mu1) ** 2
    return int(np.argmax(between))


def analyze_candidate_roi(rgb: np.ndarray) -> dict:
    """Compute P24 carbon-dust RGB sums and Otsu dark-object contour area on a 30x30 ROI."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        raise ValueError("Expected non-empty uint8 RGB ROI")
    rgb_sum = rgb.astype(np.int32).sum(axis=2)
    roi_mean = float(rgb_sum.mean())
    roi_p05 = float(np.quantile(rgb_sum, 0.05))
    roi_min = float(rgb_sum.min())

    gray = grayscale(rgb)
    if int(gray.min()) == int(gray.max()):
        # Flat ROI (no edge / contrast -> no contour)
        thresh = int(gray.flat[0])
        largest = center_area = total_fg = 0
        fg_mean_rgb_sum = roi_mean
    else:
        thresh = otsu_threshold(gray)
        fg = gray <= thresh
        total_fg = int(fg.sum())
        labeled, n_comp = ndimage.label(fg, structure=np.ones((3, 3), dtype=int))
        if n_comp == 0:
            largest = center_area = 0
            fg_mean_rgb_sum = roi_mean
        else:
            sizes = np.bincount(labeled.ravel())[1:]  # skip label 0
            best_label = int(np.argmax(sizes)) + 1
            largest = int(sizes[best_label - 1])
            fg_mean_rgb_sum = float(rgb_sum[labeled == best_label].mean())
            h, w = gray.shape
            cy0, cy1 = max(0, h // 2 - 3), min(h, h // 2 + 3)
            cx0, cx1 = max(0, w // 2 - 3), min(w, w // 2 + 3)
            center_labels = np.unique(labeled[cy0:cy1, cx0:cx1])
            center_labels = center_labels[center_labels > 0]
            center_area = (
                int(max(sizes[lbl - 1] for lbl in center_labels))
                if len(center_labels)
                else 0
            )

    pass_dust = bool(roi_mean > DUST_RGB_SUM_CUTOFF and fg_mean_rgb_sum > DUST_RGB_SUM_CUTOFF)
    pass_contour = bool(largest >= OTSU_MIN_CONTOUR_PX)
    return {
        "roi_mean_rgb_sum": roi_mean,
        "roi_p05_rgb_sum": roi_p05,
        "roi_min_rgb_sum": roi_min,
        "otsu_threshold": int(thresh),
        "otsu_largest_area_px": int(largest),
        "otsu_center_area_px": int(center_area),
        "otsu_total_fg_px": int(total_fg),
        "otsu_fg_mean_rgb_sum": float(fg_mean_rgb_sum),
        "pass_dust": pass_dust,
        "pass_contour": pass_contour,
    }


# ------------------------------------------------------------------ OpenSlide & masks


def _read_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [OSError, RuntimeError]
    try:
        import openslide

        errors.append(openslide.OpenSlideError)
    except ImportError:
        pass
    return tuple(errors)


def open_openslide(path: str):
    import openslide

    return openslide.OpenSlide(path)


class FreshReader:
    """OpenSlide handle that reopens after any tile decode error (E613 r2 pattern)."""

    def __init__(self, path: str, opener=open_openslide):
        self.path, self.opener = path, opener
        self.handle = opener(path)
        self.dimensions = tuple(int(v) for v in self.handle.dimensions)
        self.properties = dict(getattr(self.handle, "properties", {}))
        self.reopens = 0

    def read_region(self, location: tuple[int, int], level: int, size: tuple[int, int]):
        try:
            return self.handle.read_region(location, level, size)
        except _read_errors():
            self.close()
            self.handle = self.opener(self.path)
            self.reopens += 1
            raise

    def close(self) -> None:
        close = getattr(self.handle, "close", None)
        if close is not None:
            close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


def _mpp_from_props(props: dict) -> tuple[float, float] | None:
    try:
        mx = float(props.get("openslide.mpp-x", ""))
        my = float(props.get("openslide.mpp-y", ""))
    except (TypeError, ValueError):
        return None
    if math.isfinite(mx) and math.isfinite(my) and mx > 0 and my > 0:
        return mx, my
    return None


def read_mask_raster(
    mask_path: Path,
    wsi_dims: tuple[int, int],
    wsi_mpp: tuple[float, float] | None,
    opener=open_openslide,
) -> tuple[np.ndarray, tuple[float, float], dict]:
    """Read a uint8 mask TIFF via OpenSlide and certify its L0 coordinate mapping."""
    if not mask_path.is_file():
        raise FileNotFoundError(f"Mask file missing: {mask_path}")
    handle = opener(str(mask_path))
    try:
        level = len(handle.level_dimensions) - 1
        for idx, dims in enumerate(handle.level_dimensions):
            if dims[0] * dims[1] <= MAX_MASK_PIXELS:
                level = idx
                break
        dims = tuple(int(v) for v in handle.level_dimensions[level])
        props = dict(getattr(handle, "properties", {}))
        downsample = float(handle.level_downsamples[level])
        region = handle.read_region((0, 0), level, dims)
        arr = np.asarray(region)
        raster = np.ascontiguousarray(arr[..., 0] if arr.ndim == 3 else arr, dtype=np.uint8)
    finally:
        handle.close()

    sx_canvas = dims[0] / wsi_dims[0]
    sy_canvas = dims[1] / wsi_dims[1]
    aspect_err = abs(sx_canvas / sy_canvas - 1.0)
    mask_mpp = _mpp_from_props(props)
    mode = "canvas_scale"
    scale_x, scale_y = sx_canvas, sy_canvas
    if aspect_err > ASPECT_TOL and wsi_mpp is not None and mask_mpp is not None:
        # Fallback to physical pitch registration (downsampled by level) when canvas aspect skews
        scale_x = wsi_mpp[0] / (mask_mpp[0] * downsample)
        scale_y = wsi_mpp[1] / (mask_mpp[1] * downsample)
        mode = "physical_mpp"
    meta = {
        "dims": list(dims),
        "level": level,
        "scale_x": float(scale_x),
        "scale_y": float(scale_y),
        "aspect_error": float(aspect_err),
        "aspect_ok": bool(aspect_err <= ASPECT_TOL),
        "registration_mode": mode,
    }
    return raster, (float(scale_x), float(scale_y)), meta


def sample_mask_grid(
    raster: np.ndarray,
    scale: tuple[float, float],
    x0: int,
    y0: int,
    span: int = FIELD,
    n: int = SUBGRID,
) -> np.ndarray:
    """Sample a ``n x n`` cell-centered grid of a mask over L0 box ``[x0, x0+span) x [y0, y0+span)``."""
    h, w = raster.shape
    xs = x0 + (np.arange(n, dtype=np.float64) + 0.5) * (span / n)
    ys = y0 + (np.arange(n, dtype=np.float64) + 0.5) * (span / n)
    ix = np.clip(np.floor(xs * scale[0]).astype(np.intp), 0, w - 1)
    iy = np.clip(np.floor(ys * scale[1]).astype(np.intp), 0, h - 1)
    return raster[np.ix_(iy, ix)]


def sample_mask_roi(
    raster: np.ndarray,
    scale: tuple[float, float],
    cx: float,
    cy: float,
    roi_size: int = ROI_SIZE,
) -> tuple[int, np.ndarray]:
    """Return ``(center_value, roi_values_grid)`` for a 30x30 L0 box centered at ``(cx, cy)``."""
    h, w = raster.shape
    icx = int(np.clip(math.floor(cx * scale[0]), 0, w - 1))
    icy = int(np.clip(math.floor(cy * scale[1]), 0, h - 1))
    center_val = int(raster[icy, icx])

    half = roi_size / 2.0
    xs = np.linspace(cx - half + 0.5, cx + half - 0.5, 5)
    ys = np.linspace(cy - half + 0.5, cy + half - 0.5, 5)
    ix = np.clip(np.floor(xs * scale[0]).astype(np.intp), 0, w - 1)
    iy = np.clip(np.floor(ys * scale[1]).astype(np.intp), 0, h - 1)
    return center_val, raster[np.ix_(iy, ix)]


# ------------------------------------------------------------------ per-slide processing


def _candidate_bucket(
    pass_residual: bool, pass_dust: bool, pass_contour: bool, pass_epi: bool
) -> str:
    if pass_residual and pass_dust and pass_contour and pass_epi:
        return "kept_all"
    if not pass_residual:
        return "dropped_residual"
    if not pass_dust or not pass_contour:
        return "dropped_dust_or_contour"
    return "dropped_epithelium_only"


def process_slide(
    task: dict,
    *,
    opener=open_openslide,
    mask_opener=open_openslide,
) -> dict:
    """Process one slide: filter fields & candidates, compute L0 sharpness, export review crops."""
    started = perf_counter()
    slide_id: str = task["slide_id"]
    split: str = task["split"]
    wsi_path = Path(task["wsi_path"])
    if stat := task.get("source_stat"):
        found = os.stat(wsi_path)
        if [found.st_size, found.st_mtime_ns] != list(stat):
            raise ValueError(f"Source WSI changed after selection freeze: {slide_id}")

    ft = pq.read_table(task["fields_path"])
    dt = pq.read_table(task["detections_path"])

    n_fields = ft.num_rows
    gx = ft["gx"].to_numpy().astype(np.int64, copy=False)
    gy = ft["gy"].to_numpy().astype(np.int64, copy=False)
    x0 = ft["x0"].to_numpy().astype(np.int64, copy=False)
    y0 = ft["y0"].to_numpy().astype(np.int64, copy=False)
    sample = ft["sample"].to_numpy().astype(bool, copy=False)
    block = ft["block"].to_numpy().astype(np.int64, copy=False)
    read_ok = ft["read_ok"].to_numpy().astype(bool, copy=False)
    cancer_mm2 = ft["cancer_mm2"].to_numpy().astype(np.float64, copy=False)

    det_field = dt["field"].to_numpy().astype(np.int64, copy=False)
    det_x = dt["x"].to_numpy().astype(np.float64, copy=False)
    det_y = dt["y"].to_numpy().astype(np.float64, copy=False)
    det_score = dt["score"].to_numpy().astype(np.float64, copy=False)
    det_in_cancer = dt["in_cancer"].to_numpy().astype(bool, copy=False)
    det_cancer_val = dt["cancer_value"].to_numpy().astype(np.int64, copy=False)

    # Verify per-slide recount reproduces original summary.parquet
    sample_ok = sample & read_ok
    pos_orig = (det_score > SCORE_POSITIVE) & det_in_cancer
    orig_counts = (
        np.bincount(det_field[pos_orig], minlength=n_fields)
        if len(det_field)
        else np.zeros(n_fields, dtype=np.int64)
    )
    if int(orig_counts[sample_ok].sum()) != int(task["expected_positives"]) or not math.isclose(
        float(cancer_mm2[sample_ok].sum()),
        float(task["expected_cancer_mm2"]),
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError(f"Original FCOS summary mismatch on {slide_id}")

    # Group detection indices by field so each 1024x1024 L0 field is read ONCE
    dets_by_field: list[list[int]] = [[] for _ in range(n_fields)]
    for idx, f_idx in enumerate(det_field.tolist()):
        if not (0 <= f_idx < n_fields):
            raise ValueError(f"Detection references out-of-range field {f_idx} on {slide_id}")
        dets_by_field[f_idx].append(idx)

    # Output field arrays
    res_clean_frac = np.full(n_fields, np.nan, dtype=np.float64)
    clean_cancer_mm2 = np.zeros(n_fields, dtype=np.float64)
    epi127_clean_mm2 = np.zeros(n_fields, dtype=np.float64)
    epinz_clean_mm2 = np.zeros(n_fields, dtype=np.float64)
    lap_l0 = np.full(n_fields, np.nan, dtype=np.float64)
    gray_l0 = np.full(n_fields, np.nan, dtype=np.float64)
    l0_ok = np.zeros(n_fields, dtype=bool)

    # Candidate output rows (kept in original detection order)
    n_det = len(det_field)
    cand_cols: dict[str, np.ndarray] = {
        "field": det_field,
        "x": det_x,
        "y": det_y,
        "score": det_score,
        "in_cancer": det_in_cancer,
        "cancer_value": det_cancer_val,
        "roi_mean_rgb_sum": np.full(n_det, np.nan, dtype=np.float64),
        "roi_p05_rgb_sum": np.full(n_det, np.nan, dtype=np.float64),
        "roi_min_rgb_sum": np.full(n_det, np.nan, dtype=np.float64),
        "otsu_threshold": np.full(n_det, -1, dtype=np.int64),
        "otsu_largest_area_px": np.zeros(n_det, dtype=np.int64),
        "otsu_center_area_px": np.zeros(n_det, dtype=np.int64),
        "otsu_total_fg_px": np.zeros(n_det, dtype=np.int64),
        "otsu_fg_mean_rgb_sum": np.full(n_det, np.nan, dtype=np.float64),
        "residual_clean_center": np.zeros(n_det, dtype=bool),
        "residual_clean_roi_frac": np.full(n_det, np.nan, dtype=np.float64),
        "epithelium_value_center": np.full(n_det, -1, dtype=np.int64),
        "epithelium_roi_frac_gt127": np.full(n_det, np.nan, dtype=np.float64),
        "epithelium_roi_frac_nonzero": np.full(n_det, np.nan, dtype=np.float64),
        "pass_residual": np.zeros(n_det, dtype=bool),
        "pass_dust": np.zeros(n_det, dtype=bool),
        "pass_contour": np.zeros(n_det, dtype=bool),
        "pass_epithelium_gt127": np.zeros(n_det, dtype=bool),
        "pass_epithelium_nonzero": np.zeros(n_det, dtype=bool),
    }

    review_records: list[dict] = []
    review_dir = Path(task["review_dir"]) if task.get("review_dir") else None
    take_review = bool(
        review_dir is not None
        and split == "train"
        and int(hashlib.sha256(f"e574-rev-slide:{slide_id}".encode()).hexdigest()[:8], 16)
        % REVIEW_SLIDE_MOD
        == 0
    )
    bucket_taken: dict[str, int] = {}

    read_errs = _read_errors()
    with FreshReader(str(wsi_path), opener=opener) as reader:
        wsi_dims = reader.dimensions
        wsi_mpp = _mpp_from_props(reader.properties)
        cm5_raster, cm5_scale, cm5_meta = read_mask_raster(
            Path(task["cm5_path"]), wsi_dims, wsi_mpp, opener=mask_opener
        )
        res_raster, res_scale, res_meta = read_mask_raster(
            Path(task["residual_path"]), wsi_dims, wsi_mpp, opener=mask_opener
        )
        epi_raster, epi_scale, epi_meta = read_mask_raster(
            Path(task["epithelium_path"]), wsi_dims, wsi_mpp, opener=mask_opener
        )

        for fi in range(n_fields):
            if not read_ok[fi]:
                continue
            fx0, fy0 = int(x0[fi]), int(y0[fi])
            # 1. Mask intersections over this 1024x1024 field
            cm5_grid = sample_mask_grid(cm5_raster, cm5_scale, fx0, fy0) >= CM5_PIXEL
            res_grid = sample_mask_grid(res_raster, res_scale, fx0, fy0) == 0
            epi_raw = sample_mask_grid(epi_raster, epi_scale, fx0, fy0)
            epi127_grid = epi_raw >= EPI_PIXEL
            epinz_grid = epi_raw != 0

            rcf = float(res_grid.mean())
            res_clean_frac[fi] = rcf
            field_res_pass = rcf > RESIDUAL_FIELD_CUTOFF
            cm5_n = int(cm5_grid.sum())
            if field_res_pass and cm5_n > 0:
                clean_tum = cm5_grid & res_grid
                clean_cancer_mm2[fi] = float(cancer_mm2[fi]) * (int(clean_tum.sum()) / cm5_n)
                epi127_clean_mm2[fi] = float(cancer_mm2[fi]) * (
                    int((clean_tum & epi127_grid).sum()) / cm5_n
                )
                epinz_clean_mm2[fi] = float(cancer_mm2[fi]) * (
                    int((clean_tum & epinz_grid).sum()) / cm5_n
                )

            # 2. Read native L0 1024x1024 RGB crop ONCE for L0 sharpness + candidate ROIs
            try:
                region = reader.read_region((fx0, fy0), 0, (FIELD, FIELD))
                field_rgb = composite_white(region)
                vl, gm = field_sharpness(field_rgb)
                lap_l0[fi] = vl
                gray_l0[fi] = gm
                l0_ok[fi] = True
            except read_errs:
                field_rgb = None
                l0_ok[fi] = False

            # 3. Analyze every candidate inside this field
            half = ROI_SIZE // 2
            for di in dets_by_field[fi]:
                cx, cy = float(det_x[di]), float(det_y[di])
                # Mask queries at candidate center & 30x30 ROI
                r_c, r_grid = sample_mask_roi(res_raster, res_scale, cx, cy)
                e_c, e_grid = sample_mask_roi(epi_raster, epi_scale, cx, cy)
                res_center_clean = bool(r_c == 0)
                res_roi_frac = float((r_grid == 0).mean())
                epi_roi_127 = float((e_grid >= EPI_PIXEL).mean())
                epi_roi_nz = float((e_grid != 0).mean())

                cand_cols["residual_clean_center"][di] = res_center_clean
                cand_cols["residual_clean_roi_frac"][di] = res_roi_frac
                cand_cols["epithelium_value_center"][di] = e_c
                cand_cols["epithelium_roi_frac_gt127"][di] = epi_roi_127
                cand_cols["epithelium_roi_frac_nonzero"][di] = epi_roi_nz

                p_res = bool(field_res_pass and res_center_clean)
                p_epi127 = bool(epi_roi_127 > 0.0)
                p_epinz = bool(epi_roi_nz > 0.0)
                cand_cols["pass_residual"][di] = p_res
                cand_cols["pass_epithelium_gt127"][di] = p_epi127
                cand_cols["pass_epithelium_nonzero"][di] = p_epinz

                # Extract 30x30 RGB ROI
                rx0 = int(round(cx)) - half
                ry0 = int(round(cy)) - half
                roi_rgb = None
                if (
                    field_rgb is not None
                    and fx0 <= rx0
                    and rx0 + ROI_SIZE <= fx0 + FIELD
                    and fy0 <= ry0
                    and ry0 + ROI_SIZE <= fy0 + FIELD
                ):
                    lx, ly = rx0 - fx0, ry0 - fy0
                    roi_rgb = field_rgb[ly : ly + ROI_SIZE, lx : lx + ROI_SIZE]
                else:
                    try:
                        cx_clamped = max(0, min(rx0, wsi_dims[0] - ROI_SIZE))
                        cy_clamped = max(0, min(ry0, wsi_dims[1] - ROI_SIZE))
                        roi_rgb = composite_white(
                            reader.read_region((cx_clamped, cy_clamped), 0, (ROI_SIZE, ROI_SIZE))
                        )
                    except read_errs:
                        roi_rgb = None

                if roi_rgb is not None:
                    roi_stats = analyze_candidate_roi(roi_rgb)
                    for k, v in roi_stats.items():
                        cand_cols[k][di] = v
                    p_dust = bool(roi_stats["pass_dust"])
                    p_cont = bool(roi_stats["pass_contour"])
                else:
                    p_dust = False
                    p_cont = False

                # Optional blinded precision review crop (train positive in_cancer only)
                if (
                    take_review
                    and sample[fi]
                    and det_score[di] > SCORE_POSITIVE
                    and det_in_cancer[di]
                    and roi_rgb is not None
                ):
                    bucket = _candidate_bucket(p_res, p_dust, p_cont, p_epi127)
                    if bucket_taken.get(bucket, 0) < REVIEW_MAX_PER_BUCKET_PER_SLIDE:
                        code = hashlib.sha256(
                            f"e574-crop:{slide_id}:{fi}:{di}:{cx:.1f}:{cy:.1f}".encode()
                        ).hexdigest()[:12]
                        crop_half = REVIEW_CROP // 2
                        bx0 = max(0, min(int(round(cx)) - crop_half, wsi_dims[0] - REVIEW_CROP))
                        by0 = max(0, min(int(round(cy)) - crop_half, wsi_dims[1] - REVIEW_CROP))
                        crop_rgb = None
                        if (
                            field_rgb is not None
                            and fx0 <= bx0
                            and bx0 + REVIEW_CROP <= fx0 + FIELD
                            and fy0 <= by0
                            and by0 + REVIEW_CROP <= fy0 + FIELD
                        ):
                            lx, ly = bx0 - fx0, by0 - fy0
                            crop_rgb = field_rgb[ly : ly + REVIEW_CROP, lx : lx + REVIEW_CROP]
                        else:
                            try:
                                crop_rgb = composite_white(
                                    reader.read_region((bx0, by0), 0, (REVIEW_CROP, REVIEW_CROP))
                                )
                            except read_errs:
                                crop_rgb = None
                        if crop_rgb is not None and review_dir is not None:
                            crops_out = review_dir / "crops"
                            crops_out.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(crop_rgb, "RGB").save(crops_out / f"{code}.png")
                            bucket_taken[bucket] = bucket_taken.get(bucket, 0) + 1
                            review_records.append(
                                {
                                    "code": code,
                                    "slide_id": slide_id,
                                    "bucket": bucket,
                                    "score": float(det_score[di]),
                                    "pass_residual": p_res,
                                    "pass_dust": p_dust,
                                    "pass_contour": p_cont,
                                    "pass_epithelium_gt127": p_epi127,
                                    "roi_mean_rgb_sum": float(cand_cols["roi_mean_rgb_sum"][di]),
                                    "otsu_fg_mean_rgb_sum": float(cand_cols["otsu_fg_mean_rgb_sum"][di]),
                                    "otsu_largest_area_px": int(cand_cols["otsu_largest_area_px"][di]),
                                    "epithelium_roi_frac_gt127": float(epi_roi_127),
                                    "residual_clean_fraction": float(rcf),
                                }
                            )
        reopens = reader.reopens

    fields_table = pa.table(
        {
            "gx": pa.array(gx, pa.int64()),
            "gy": pa.array(gy, pa.int64()),
            "x0": pa.array(x0, pa.int64()),
            "y0": pa.array(y0, pa.int64()),
            "sample": pa.array(sample, pa.bool_()),
            "block": pa.array(block, pa.int64()),
            "read_ok": pa.array(read_ok, pa.bool_()),
            "cancer_mm2": pa.array(cancer_mm2, pa.float64()),
            "residual_clean_fraction": pa.array(res_clean_frac, pa.float64()),
            "clean_cancer_mm2": pa.array(clean_cancer_mm2, pa.float64()),
            "epi_gt127_clean_cancer_mm2": pa.array(epi127_clean_mm2, pa.float64()),
            "epi_nonzero_clean_cancer_mm2": pa.array(epinz_clean_mm2, pa.float64()),
            "laplacian_variance_l0": pa.array(lap_l0, pa.float64()),
            "gray_mean_l0": pa.array(gray_l0, pa.float64()),
            "l0_read_ok": pa.array(l0_ok, pa.bool_()),
        },
        schema=FIELDS_SCHEMA,
    )
    candidates_table = pa.table(
        {
            field.name: pa.array(cand_cols[field.name], field.type)
            for field in CANDIDATES_SCHEMA
        },
        schema=CANDIDATES_SCHEMA,
    )

    out_fields = Path(task["out_fields"])
    out_cands = Path(task["out_candidates"])
    out_fields.parent.mkdir(parents=True, exist_ok=True)
    out_cands.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(fields_table, out_fields)
    pq.write_table(candidates_table, out_cands)

    # Slide summary counts on sample fields (score > 0.548 & in_cancer)
    in_sample_pos = (
        np.array([sample[fi] and read_ok[fi] for fi in det_field], dtype=bool)
        & pos_orig
        if n_det
        else np.zeros(0, dtype=bool)
    )
    p_res_a = cand_cols["pass_residual"]
    p_art_a = p_res_a & cand_cols["pass_dust"] & cand_cols["pass_contour"]
    p_full127 = p_art_a & cand_cols["pass_epithelium_gt127"]
    p_fullnz = p_art_a & cand_cols["pass_epithelium_nonzero"]

    orig_area = float(cancer_mm2[sample_ok].sum())
    clean_area = float(clean_cancer_mm2[sample_ok].sum())
    epi127_area = float(epi127_clean_mm2[sample_ok].sum())
    epinz_area = float(epinz_clean_mm2[sample_ok].sum())

    orig_pos_n = int(in_sample_pos.sum())
    res_pos_n = int((in_sample_pos & p_res_a).sum())
    art_pos_n = int((in_sample_pos & p_art_a).sum())
    full127_pos_n = int((in_sample_pos & p_full127).sum())
    fullnz_pos_n = int((in_sample_pos & p_fullnz).sum())

    valid_lap = lap_l0[sample_ok & l0_ok]
    summary = {
        "slide_id": slide_id,
        "split": split,
        "source_format": wsi_path.suffix.lstrip(".").lower(),
        "fields_total": int(n_fields),
        "fields_sample_ok": int(sample_ok.sum()),
        "fields_l0_read_ok": int(l0_ok.sum()),
        "wsi_reopens": int(reopens),
        "orig_positives": orig_pos_n,
        "orig_cancer_mm2": orig_area,
        "res90_positives": res_pos_n,
        "res90_cancer_mm2": clean_area,
        "artefact_positives": art_pos_n,
        "p24_full_positives": full127_pos_n,
        "p24_full_epi_cancer_mm2": epi127_area,
        "p24_full_nz_positives": fullnz_pos_n,
        "p24_full_nz_epi_cancer_mm2": epinz_area,
        "density_orig_per_mm2": orig_pos_n / orig_area if orig_area > 0 else 0.0,
        "density_res90_per_mm2": res_pos_n / clean_area if clean_area > 0 else 0.0,
        "density_artefact_per_mm2": art_pos_n / clean_area if clean_area > 0 else 0.0,
        "density_p24_full_per_mm2": full127_pos_n / epi127_area if epi127_area > 0 else 0.0,
        "density_p24_full_on_clean_tumour_per_mm2": (
            full127_pos_n / clean_area if clean_area > 0 else 0.0
        ),
        "density_p24_full_nz_per_mm2": fullnz_pos_n / epinz_area if epinz_area > 0 else 0.0,
        "median_laplacian_l0": float(np.median(valid_lap)) if len(valid_lap) else float("nan"),
        "fields_sha256": file_digest(out_fields),
        "fields_bytes": out_fields.stat().st_size,
        "candidates_sha256": file_digest(out_cands),
        "candidates_bytes": out_cands.stat().st_size,
        "masks": {
            "cm5": cm5_meta,
            "residual": res_meta,
            "epithelium": epi_meta,
        },
        "seconds": perf_counter() - started,
    }
    return {"summary": summary, "review_records": review_records}


# ------------------------------------------------------------------ shard orchestration


def shard_slides(roster: dict, shard: int, shards: int) -> list[str]:
    if not 0 <= shard < shards:
        raise ValueError("Shard index out of range")
    if any(row["split"] not in SPLITS for row in roster.values()):
        raise ValueError("Roster must hold only training and validation slides")
    return sorted(roster)[shard::shards]


def load_selection_manifest(path: Path) -> dict:
    if file_digest(path) != MANIFEST_SHA256:
        raise ValueError("Selection manifest SHA-256 differs from pin")
    manifest = json.loads(path.read_bytes())
    body = {k: v for k, v in manifest.items() if k != "digest"}
    recomputed = hashlib.sha256(
        json.dumps(body, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if manifest.get("digest") != recomputed or recomputed != SELECTION_DIGEST:
        raise ValueError("Selection manifest digest differs from pin")
    return manifest


def resolve_wsi_path(raw: str, roots: tuple[str, ...] = SOURCE_ROOTS) -> str:
    path = PurePosixPath(raw)
    if ".." in path.parts or not any(
        path.is_relative_to(PurePosixPath(root)) for root in roots
    ):
        raise ValueError(f"WSI path outside permitted roots: {raw}")
    return str(path)


@contextmanager
def _open_artifact(base_uri: str, rel_path: str, scratch: Path, expected_bytes: int | None = None):
    rel = rel_path.lstrip("/")
    parent_uri = (
        f"{base_uri.rstrip('/')}/{Path(rel).parent.as_posix()}"
        if "/" in rel
        else base_uri.rstrip("/")
    )
    name = Path(rel).name
    with _staged_file(parent_uri, _local_dir(parent_uri), name, expected_bytes, scratch) as staged:
        yield staged


def _stage_copy(base_uri: str, rel_path: str, dest: Path, scratch: Path, expected_bytes: int | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _open_artifact(base_uri, rel_path, scratch, expected_bytes) as src:
        dest.write_bytes(src.read_bytes())
    return dest


def stage_and_process_slide(
    task: dict,
    *,
    opener=open_openslide,
    mask_opener=open_openslide,
) -> dict:
    """Stage one slide's MLflow artifacts into a temp dir, process it, and clean up inputs."""
    stage_spec = task.get("stage_spec")
    if stage_spec is None:
        return process_slide(task, opener=opener, mask_opener=mask_opener)
    sid = task["slide_id"]
    scratch_root = Path(stage_spec["scratch"])
    scratch_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f"e574-{sid}-", dir=scratch_root) as stage_str:
        stage_dir = Path(stage_str)
        f_local = _stage_copy(
            stage_spec["fcos_base"],
            f"slides/{sid}/fields.parquet",
            stage_dir / "fields.parquet",
            stage_dir,
        )
        d_local = _stage_copy(
            stage_spec["fcos_base"],
            f"slides/{sid}/detections.parquet",
            stage_dir / "detections.parquet",
            stage_dir,
        )
        cm5_local = _stage_copy(
            stage_spec["heatmap_uri"],
            stage_spec["tiff_name"],
            stage_dir / "cm5" / stage_spec["tiff_name"],
            stage_dir,
        )
        local_task = {
            **task,
            "fields_path": str(f_local),
            "detections_path": str(d_local),
            "cm5_path": str(cm5_local),
        }
        return process_slide(local_task, opener=opener, mask_opener=mask_opener)


def run(
    config: dict,
    shard: int,
    shards: int,
    state: Path,
    scratch: Path,
    workers: int,
    *,
    client=None,
    opener=open_openslide,
    mask_opener=open_openslide,
) -> dict:
    """Run or resume one E574 stage-1 shard Job."""
    if FORBIDDEN_TEST_FCOS_RUN in json.dumps(config, sort_keys=True):
        raise ValueError("Test FCOS run ID is forbidden in development stage-1 shards")
    started = perf_counter()
    roster = load_reference_roster(config)
    if roster is None or config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Supply the pinned development roster")
    assigned = shard_slides(roster, shard, shards)

    state.mkdir(parents=True, exist_ok=True)
    lock_file = (state / ".lock").open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise ValueError("Another worker already holds this shard lock") from exc

    try:
        run_state_path = state / "run.json"
        progress_path = state / "progress.jsonl"
        review_dir = state / "review_packet"

        if client is None:
            from mlflow.tracking import MlflowClient

            client = MlflowClient()

        done: dict[str, dict] = {}
        if progress_path.is_file():
            for line in progress_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done[rec["slide_id"]] = rec

        tags = {
            "experiment": EXPERIMENT,
            "workflow": WORKFLOW,
            "shard": str(shard),
            "shards": str(shards),
            "selection_digest": SELECTION_DIGEST,
            "roster_sha256": ROSTER_SHA256,
        }
        reuse_run_id: str | None = None
        if run_state_path.is_file():
            saved = json.loads(run_state_path.read_bytes())
            if saved.get("finished"):
                raise ValueError(f"Shard {shard} is already finished")
            prior_id = saved["run_id"]
            if done:
                # Resume mid-shard inside the same MLflow run that already holds completed slides.
                reuse_run_id = prior_id
            else:
                # Zero slides logged so far: if prior run is already FAILED, open a fresh run.
                prior_status = None
                get_run = getattr(client, "get_run", None)
                if callable(get_run):
                    try:
                        prior_status = get_run(prior_id).info.status
                    except Exception:
                        prior_status = None
                if prior_status != "FAILED":
                    reuse_run_id = prior_id
        if reuse_run_id is not None:
            run_id = reuse_run_id
        else:
            created = client.create_run(
                experiment_id=EXPERIMENT_ID,
                tags=tags,
                run_name=f"e574-p24-mitosis-shard-{shard:02d}-of-{shards:02d}",
            )
            run_id = created.info.run_id
            write_json(run_state_path, {"run_id": run_id, "finished": False, "tags": tags})

        # Load frozen selection manifest for verified WSI paths
        sel_cfg = config["selection"]
        with _open_artifact(sel_cfg["uri"], "manifest.json", scratch) as mf_path:
            sel_manifest = load_selection_manifest(mf_path)
        entries_by_id = {row["slide_id"]: row for row in sel_manifest["slides"]}

        # Locate each assigned slide's FCOS MLflow run and expected summary
        fcos_cfg = config["fcos"]
        uri_tpl = fcos_cfg.get("uri_template", "mlflow-artifacts:/3/{run_id}/artifacts")
        fcos_owners: dict[str, tuple[str, dict]] = {}
        for sh_key, f_run in sorted(fcos_cfg["train_shard_runs"].items(), key=lambda kv: int(kv[0])):
            base = uri_tpl.format(run_id=f_run)
            exp_b = fcos_cfg.get("train_summary_bytes", {}).get(str(sh_key))
            with _open_artifact(base, "summary.parquet", scratch, exp_b) as sp:
                for row in pq.read_table(
                    sp,
                    columns=["slide_id", "split", "sample_mitoses", "sample_cancer_mm2"],
                ).to_pylist():
                    sid = str(row["slide_id"])
                    if row["split"] == "train" and sid in roster and roster[sid]["split"] == "train":
                        fcos_owners[sid] = (base, row)
        val_base = uri_tpl.format(run_id=fcos_cfg["val_run_id"])
        val_exp_b = fcos_cfg.get("val_summary_bytes", VAL_FCOS_SUMMARY_BYTES)
        val_exp_sha = fcos_cfg.get("val_summary_sha256", VAL_FCOS_SUMMARY_SHA256)
        with _open_artifact(val_base, "summary.parquet", scratch, val_exp_b) as sp:
            if val_exp_sha and file_digest(sp) != val_exp_sha:
                raise ValueError("Validation FCOS summary SHA-256 mismatch")
            for row in pq.read_table(
                sp,
                columns=["slide_id", "split", "sample_mitoses", "sample_cancer_mm2"],
            ).to_pylist():
                sid = str(row["slide_id"])
                if row["split"] == "val" and sid in roster and roster[sid]["split"] == "val":
                    fcos_owners[sid] = (val_base, row)

        if not set(assigned) <= set(fcos_owners):
            raise ValueError("Some assigned shard slides are missing from FCOS runs")

        heatmap_uri = config.get("heatmap_uri", HEATMAP_URI)
        epi_root = Path(config.get("epithelium_root", EPITHELIUM_ROOT))
        qc_root = Path(config.get("qc_masks_root", QC_MASKS_ROOT))
        source_roots = tuple(config.get("source_roots", SOURCE_ROOTS))

        todo = [sid for sid in assigned if sid not in done]
        review_all: list[dict] = []
        review_key_path = review_dir / "review_key.private.jsonl"
        if review_key_path.is_file():
            for line in review_key_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    review_all.append(json.loads(line))

        try:
            with TemporaryDirectory(prefix="e574-work-", dir=scratch) as work_str:
                work = Path(work_str)
                stage_root = work / "stage"
                stage_root.mkdir(parents=True, exist_ok=True)
                tasks = []
                for sid in todo:
                    entry = entries_by_id[sid]
                    wsi_path = resolve_wsi_path(entry["path"], source_roots)
                    tiff_name = Path(wsi_path).with_suffix(".tiff").name
                    base, srow = fcos_owners[sid]
                    tasks.append(
                        {
                            "slide_id": sid,
                            "split": roster[sid]["split"],
                            "wsi_path": wsi_path,
                            "source_stat": entry.get("source_stat"),
                            "stage_spec": {
                                "fcos_base": base,
                                "heatmap_uri": heatmap_uri,
                                "tiff_name": tiff_name,
                                "scratch": str(stage_root),
                            },
                            "residual_path": str(
                                qc_root / f"ResidualArtifactsAndCoverage_coverage_mask_{tiff_name}"
                            ),
                            "epithelium_path": str(epi_root / tiff_name),
                            "expected_positives": int(srow["sample_mitoses"]),
                            "expected_cancer_mm2": float(srow["sample_cancer_mm2"]),
                            "out_fields": str(work / "out" / "fields" / f"{sid}.parquet"),
                            "out_candidates": str(work / "out" / "candidates" / f"{sid}.parquet"),
                            "review_dir": str(review_dir),
                        }
                    )

                completed_count = len(done)
                total_assigned = len(assigned)

                def _handle_result(res: dict) -> None:
                    nonlocal completed_count
                    summary = res["summary"]
                    sid = summary["slide_id"]
                    out_f = work / "out" / "fields" / f"{sid}.parquet"
                    out_c = work / "out" / "candidates" / f"{sid}.parquet"
                    client.log_artifact(run_id, str(out_f), "fields")
                    client.log_artifact(run_id, str(out_c), "candidates")
                    out_f.unlink(missing_ok=True)
                    out_c.unlink(missing_ok=True)
                    done[sid] = summary
                    with progress_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(summary, sort_keys=True) + "\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                    if res["review_records"]:
                        review_dir.mkdir(parents=True, exist_ok=True)
                        with review_key_path.open("a", encoding="utf-8") as rstream:
                            for rec in res["review_records"]:
                                review_all.append(rec)
                                rstream.write(json.dumps(rec, sort_keys=True) + "\n")
                            rstream.flush()
                            os.fsync(rstream.fileno())
                    completed_count += 1
                    if completed_count % 10 == 0 or completed_count == total_assigned:
                        print(
                            f"E574 shard {shard:02d}/{shards:02d}: "
                            f"{completed_count}/{total_assigned} slides completed "
                            f"({perf_counter() - started:.1f}s)",
                            flush=True,
                        )

                if workers <= 1 or opener is not open_openslide or mask_opener is not open_openslide:
                    for task in tasks:
                        _handle_result(
                            stage_and_process_slide(
                                task, opener=opener, mask_opener=mask_opener
                            )
                        )
                else:
                    worker_fn = importlib.import_module(
                        "scripts.ml.run_e574_fcos_p24_filter_shards"
                    ).stage_and_process_slide
                    ctx = get_context("spawn")
                    pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx)
                    try:
                        futures = [pool.submit(worker_fn, t) for t in tasks]
                        for fut in as_completed(futures):
                            _handle_result(fut.result())
                    except BaseException:
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise
                    else:
                        pool.shutdown(wait=True)

                # Publish shard summary.parquet and shard_manifest.json
                ordered_rows = [done[sid] for sid in assigned]
                scalar_keys = [
                    k for k in ordered_rows[0] if k != "masks"
                ]
                summary_table = pa.table(
                    {k: [row[k] for row in ordered_rows] for k in scalar_keys}
                )
                summary_path = work / "summary.parquet"
                pq.write_table(summary_table, summary_path)
                client.log_artifact(run_id, str(summary_path), None)

                manifest_obj = {
                    "tags": tags,
                    "run_id": run_id,
                    "summary_sha256": file_digest(summary_path),
                    "slides": ordered_rows,
                }
                manifest_path = work / "shard_manifest.json"
                write_json(manifest_path, manifest_obj)
                client.log_artifact(run_id, str(manifest_path), "metadata")
                client.set_terminated(run_id, "FINISHED")
                write_json(run_state_path, {"run_id": run_id, "finished": True, "tags": tags})
        except BaseException:
            client.set_terminated(run_id, "FAILED")
            raise

        # Build ID-free aggregate report
        ordered_rows = [done[sid] for sid in assigned]
        splits_summary = {}
        for sp_name in SPLITS:
            sub = [r for r in ordered_rows if r["split"] == sp_name]
            splits_summary[sp_name] = {
                "slides": len(sub),
                "orig_positives": sum(int(r["orig_positives"]) for r in sub),
                "res90_positives": sum(int(r["res90_positives"]) for r in sub),
                "artefact_positives": sum(int(r["artefact_positives"]) for r in sub),
                "p24_full_positives": sum(int(r["p24_full_positives"]) for r in sub),
                "p24_full_nz_positives": sum(int(r["p24_full_nz_positives"]) for r in sub),
                "orig_cancer_mm2": float(sum(r["orig_cancer_mm2"] for r in sub)),
                "res90_cancer_mm2": float(sum(r["res90_cancer_mm2"] for r in sub)),
                "p24_full_epi_cancer_mm2": float(sum(r["p24_full_epi_cancer_mm2"] for r in sub)),
                "wsi_reopens": sum(int(r["wsi_reopens"]) for r in sub),
                "mask_aspect_failures": {
                    m: sum(not r["masks"][m]["aspect_ok"] for r in sub)
                    for m in ("cm5", "residual", "epithelium")
                },
            }
        aggregate = {
            "experiment": EXPERIMENT,
            "workflow": WORKFLOW,
            "shard": shard,
            "shards": shards,
            "run_id": run_id,
            "test_inputs": [],
            "slides": len(ordered_rows),
            "review_crops_exported": len(review_all),
            "splits": splits_summary,
            "elapsed_seconds": perf_counter() - started,
        }
        write_json(state / "aggregate.json", aggregate)
        return aggregate
    finally:
        fcntl.flock(lock_file, fcntl.LOCK_UN)
        lock_file.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(
        json.loads(args.config.read_bytes()),
        args.shard,
        args.shards,
        args.state,
        args.scratch,
        args.workers,
    )
    print(json.dumps(aggregate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
