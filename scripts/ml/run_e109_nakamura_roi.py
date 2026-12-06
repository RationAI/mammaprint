"""Run pinned Nakamura FP32 inference on the two full public MIDOG++ ROIs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from scripts.ml.run_e107_nakamura_cpu import (
    EXPECTED_ORT,
    MODEL_BYTES,
    MODEL_REVISION,
    MODEL_SHA256,
    NMS_RADIUS_PX,
    THRESHOLD,
    TILE_SIZE,
    cpu_session,
    locked_json,
    sha256,
)


AUTHOR_SOURCE_REVISION = "20d062697a5ee9ba26747018bbdf001f36608225"
PREPARE_SOURCE_SHA256 = "494d66a2dc2ef052623baa47758f31bb9c526021091d9d2a05bdd4313f64b967"
EVAL_SOURCE_SHA256 = "1dfb020f68d90c8be3f34f10e2d97cfd5540b5fb021ddcbecf894e613dcc7fe0"
COORDINATE_FRAME = "native_roi_pixel_edge_xy"
CANDIDATE_THRESHOLD = 0.01
ROI_SIZES = {"006": (7215, 5412), "100": (7084, 5311)}


def patch_starts(length: int) -> list[int]:
    """Use the author's preparation grid and flush the last crop to the edge."""
    starts = list(range(0, max(length - TILE_SIZE, 0) + 1, TILE_SIZE))
    if starts[-1] + TILE_SIZE < length:
        starts.append(length - TILE_SIZE)
    return starts


def patch_tensor(image: Image.Image, x: int, y: int) -> np.ndarray:
    crop = image.crop((x, y, x + TILE_SIZE, y + TILE_SIZE))
    rgb = np.asarray(crop, dtype=np.uint8)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255)


def patch_centers(raw: np.ndarray, x: int, y: int) -> np.ndarray:
    if raw.shape != (1, 300, 6) or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError("Unexpected frozen detector output tensor")
    boxes = raw[0].astype(np.float64)
    selected = boxes[(boxes[:, 5] == 0) & (boxes[:, 4] > CANDIDATE_THRESHOLD)]
    if (selected[:, :2] > selected[:, 2:4]).any() or (selected[:, 4] > 1).any():
        raise ValueError("Invalid mitosis bounding box or confidence")
    centers = (selected[:, :2] + selected[:, 2:4]) / 2 + np.asarray([x, y])
    return np.column_stack((centers, selected[:, 4]))


def suppress(points: np.ndarray) -> np.ndarray:
    """Repeat the author's global confidence-first distance NMS."""
    if not len(points):
        return points
    order = np.argsort(-points[:, 2])
    near = cKDTree(points[:, :2]).query_ball_point(points[:, :2], r=NMS_RADIUS_PX)
    alive = np.ones(len(points), dtype=bool)
    keep = []
    for index in order:
        if alive[index]:
            keep.append(index)
            alive[near[index]] = False
    return points[keep]


def load_assets(args) -> list[tuple[dict, Path]]:
    manifest = locked_json(args.asset_manifest, args.asset_manifest_sha256)
    rows = manifest["rois"]
    if (
        manifest["schema_version"] != 1
        or manifest["coordinate_frame"] != COORDINATE_FRAME
        or [row["roi_id"] for row in rows] != list(ROI_SIZES)
    ):
        raise ValueError("Expected the locked full native ROI roster and coordinate frame")
    folder = args.asset_manifest.resolve(strict=True).parent
    assets = []
    for row in rows:
        roi_id = row["roi_id"]
        filename = row["rgb_basename"]
        if (
            tuple(row["size_xy_px"]) != ROI_SIZES[roi_id]
            or row["native_origin_xy"] != [0, 0]
            or filename != f"{roi_id}.png"
        ):
            raise ValueError("Raster differs from the original native ROI dimensions or origin")
        image = (folder / filename).resolve(strict=True)
        if image.parent != folder or not image.is_file() or sha256(image) != row["rgb_sha256"]:
            raise ValueError("Local raster differs from its pinned asset")
        assets.append((row, image))
    return assets


def infer_roi(session, row: dict, path: Path) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    roi_id = row["roi_id"]
    width, height = row["size_xy_px"]
    xs, ys = patch_starts(width), patch_starts(height)
    patch_count = len(xs) * len(ys)
    px_padding = 0
    candidates = []
    start = perf_counter()
    with Image.open(path, formats=["PNG"]) as image:
        if image.mode != "RGB" or image.size != (width, height):
            raise ValueError("Expected the pinned original-size RGB PNG mosaic")
        for y in ys:
            for x in xs:
                tensor = patch_tensor(image, x, y)
                raw = session.run(["output0"], {"images": tensor})[0]
                points = patch_centers(raw, x, y)
                candidates.append(np.column_stack((points, np.broadcast_to((x, y), (len(points), 2)))))
                px_padding += TILE_SIZE**2 - min(TILE_SIZE, width - x) * min(TILE_SIZE, height - y)
                completed = len(candidates)
                if completed % 18 == 0 or completed == patch_count:
                    print(
                        f"public ROI {roi_id}: {completed}/{patch_count} patches in {perf_counter() - start:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
    if px_padding != 0:
        raise ValueError("The two frozen native ROIs must require no padding")
    assembled = np.concatenate(candidates)
    suppressed = suppress(assembled)
    above_cutoff = suppressed[suppressed[:, 2] > THRESHOLD]
    inside = ((above_cutoff[:, :2] >= 0) & (above_cutoff[:, :2] < (width, height))).all(axis=1)
    points = above_cutoff[inside, :3]
    return points, {
        "roi_id": roi_id,
        "size_xy_px": [width, height],
        "native_origin_xy": row["native_origin_xy"],
        "rgb_sha256": row["rgb_sha256"],
        "patch_starts_xy_px": {"x": xs, "y": ys},
        "patch_count": patch_count,
        "padding_pixels": px_padding,
        "class0_candidates_above_candidate_floor": len(assembled),
        "class0_candidates_above_cutoff_before_nms": int(np.count_nonzero(assembled[:, 2] > THRESHOLD)),
        "global_nms_kept_before_cutoff": len(suppressed),
        "above_cutoff_outside_original_roi": int(np.count_nonzero(~inside)),
        "out_of_roi_retained_points": 0,
        "retained_points": len(points),
        "roi_seconds": perf_counter() - start,
    }, assembled, suppressed


def write_candidates(path: Path, by_roi: list[tuple[str, np.ndarray]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("roi_id", "patch_x_px", "patch_y_px", "x_px", "y_px", "score"))
        for roi_id, points in by_roi:
            writer.writerows((roi_id, int(px), int(py), x, y, score) for x, y, score, px, py in points)


def run(args) -> None:
    if args.threads < 1 or args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Use positive CPU threads and a new output directory with an existing parent")
    start = perf_counter()
    assets = load_assets(args)
    if args.model.stat().st_size != MODEL_BYTES or sha256(args.model) != MODEL_SHA256:
        raise ValueError("Model must match the author's unmodified FP32 ONNX artifact")
    session_start = perf_counter()
    session = cpu_session(args.model, args.threads)
    session_elapsed = perf_counter() - session_start
    rows = []
    roi_receipts = []
    all_candidates = []
    kept_candidates = []
    for asset, path in assets:
        points, receipt, candidates, kept = infer_roi(session, asset, path)
        roi_receipts.append(receipt)
        roi_id = asset["roi_id"]
        all_candidates.append((roi_id, candidates))
        kept_candidates.append((roi_id, kept))
        rows.extend((roi_id, *point) for point in points)
        if not len(points):
            rows.append((roi_id, "", "", ""))
    with TemporaryDirectory(prefix=".e109-nakamura-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        csv_path = stage / "predictions.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("roi_id", "x_px", "y_px", "score"))
            writer.writerows(rows)
        candidates_pre_nms = stage / "candidates-pre-nms.csv"
        candidates_post_nms = stage / "candidates-post-nms.csv"
        write_candidates(candidates_pre_nms, all_candidates)
        write_candidates(candidates_post_nms, kept_candidates)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        manifest = {
            "schema_version": 1,
            "experiment": "E109",
            "model_revision": MODEL_REVISION,
            "model_sha256": MODEL_SHA256,
            "author_source_revision": AUTHOR_SOURCE_REVISION,
            "author_prepare_source_sha256": PREPARE_SOURCE_SHA256,
            "author_eval_source_sha256": EVAL_SOURCE_SHA256,
            "asset_manifest_sha256": args.asset_manifest_sha256,
            "worker_sha256": sha256(Path(__file__)),
            "runtime_contract_sha256": sha256(Path(__file__).with_name("run_e107_nakamura_cpu.py")),
            "engine": f"ONNX Runtime {EXPECTED_ORT}",
            "provider": "CPUExecutionProvider",
            "threads": args.threads,
            "native_input_xy_px": [TILE_SIZE, TILE_SIZE],
            "coordinate_frame": COORDINATE_FRAME,
            "source_pixel_representation": "lossless assembly of the author's public native-scale JPEG tiles",
            "mitosis_class": 0,
            "candidate_score_operator": ">",
            "candidate_score_floor": CANDIDATE_THRESHOLD,
            "score_operator": ">",
            "threshold": THRESHOLD,
            "nms_distance_native_px": NMS_RADIUS_PX,
            "nms_scope": "whole ROI, Euclidean distance inclusive, descending confidence",
            "rois": roi_receipts,
            "session_load_seconds": session_elapsed,
            "worker_elapsed_seconds": perf_counter() - start,
            "peak_process_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
            "predictions_sha256": sha256(csv_path),
            "pre_nms_candidates_sha256": sha256(candidates_pre_nms),
            "post_nms_candidates_sha256": sha256(candidates_post_nms),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if args.output.exists():
            raise FileExistsError(args.output)
        stage.rename(args.output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "asset-manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--asset-manifest-sha256", required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
