"""Replay the E109 public detector on two fixed physical Gaussian blur arms."""

import argparse
import csv
import json
import math
import os
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage

from scripts.ml import run_e109_nakamura_roi as e109


SOURCE_SHA256 = "31b4e20e9ca3f7948713740c94a453a492bb02878b0ea23e3b3d95065fd0131a"
HISTORICAL_SHA256 = "2929b8b5d41ec6033c67130a897850062a749245e0b44f6fd8ab1500c0e33eb2"
E109_WORKER_SHA256 = "7d968ffeb82bb38eb67be114e24849a267be3f0f946e169f1c0423e5e7b8f3c2"
FILES = {
    "predictions.csv": "predictions_sha256",
    "candidates-pre-nms.csv": "pre_nms_candidates_sha256",
    "candidates-post-nms.csv": "post_nms_candidates_sha256",
}
DOSES_UM = (0.5, 1.0)
THREADS = 2


def canonical_csv(path):
    with path.open(newline="") as source:
        rows = csv.reader(source)
        header = next(rows)
        return header, [
            (row[0], *(float(value) if value else None for value in row[1:]))
            for row in rows
        ]


def verify_parity(historical, baseline):
    archived = e109.locked_json(historical / "manifest.json", HISTORICAL_SHA256)
    replay = json.loads((baseline / "manifest.json").read_text())
    keys = (
        "worker_sha256",
        "runtime_contract_sha256",
        "asset_manifest_sha256",
        "model_sha256",
        "provider",
        "engine",
        "threads",
        "candidate_score_operator",
        "candidate_score_floor",
        "score_operator",
        "threshold",
        "nms_distance_native_px",
        "nms_scope",
    )
    if any(archived[key] != replay[key] for key in keys):
        raise ValueError("The replay changed the original detector contract")
    geometry = (
        "roi_id",
        "size_xy_px",
        "native_origin_xy",
        "rgb_sha256",
        "patch_starts_xy_px",
        "patch_count",
        "padding_pixels",
    )
    if [{k: row[k] for k in geometry} for row in archived["rois"]] != [
        {k: row[k] for k in geometry} for row in replay["rois"]
    ]:
        raise ValueError("The replay changed the original native windows")
    files = {}
    for filename, key in FILES.items():
        old, new = historical / filename, baseline / filename
        if e109.sha256(old) != archived[key] or e109.sha256(new) != replay[key]:
            raise ValueError(f"{filename} does not match the inference receipt")
        if canonical_csv(old) != canonical_csv(new):
            raise ValueError(
                f"{filename} differs numerically or in order from sealed E109"
            )
        files[filename] = {
            "reference_sha256": archived[key],
            "replay_sha256": replay[key],
        }
    return {
        "historical_manifest_sha256": HISTORICAL_SHA256,
        "original_replay_manifest_sha256": e109.sha256(baseline / "manifest.json"),
        "all_numeric_rows_and_order_exact": True,
        "files": files,
    }


def sigma_and_radius(mpp_xy, dose_um):
    sigma = tuple(dose_um / mpp for mpp in reversed(mpp_xy))
    radius = tuple(math.floor(4 * value + 0.5) for value in sigma)
    return sigma, radius


def blurred_box(source, box, sigma, radius):
    x0, y0, x1, y1 = box
    halo_y, halo_x = radius
    left = max(0, x0 - halo_x)
    top = max(0, y0 - halo_y)
    right = min(source.width, x1 + halo_x)
    bottom = min(source.height, y1 + halo_y)
    rgb = np.asarray(source.crop((left, top, right, bottom)), dtype=np.float64)
    filtered = ndimage.gaussian_filter(
        rgb, sigma, radius=radius, axes=(0, 1), mode="reflect"
    )
    tile = filtered[y0 - top : y1 - top, x0 - left : x1 - left]
    return np.floor(np.clip(tile, 0, 255) + 0.5).astype(np.uint8)


def build_blur_raster(source_path, output_path, size, sigma, radius):
    with Image.open(source_path, formats=["PNG"]) as source:
        if source.mode != "RGB" or source.size != tuple(size):
            raise ValueError(
                "Cached public RGB does not reproduce E109 source geometry"
            )
        output = Image.new("RGB", source.size)
        width, height = source.size
        for y in range(0, height, e109.TILE_SIZE):
            for x in range(0, width, e109.TILE_SIZE):
                box = (
                    x,
                    y,
                    min(x + e109.TILE_SIZE, width),
                    min(y + e109.TILE_SIZE, height),
                )
                tile = blurred_box(source, box, sigma, radius)
                output.paste(Image.fromarray(tile), (x, y))
        output.save(output_path, compress_level=1)


def write_predictions(path, points):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("roi_id", "x_px", "y_px", "score"))
        for case, rows in points:
            writer.writerows((case, *row) for row in rows)
            if not len(rows):
                writer.writerow((case, "", "", ""))


def arm(session, assets, dose_um, output_root, parity, lock_sha):
    started = perf_counter()
    all_points, all_pre, all_post, receipts = [], [], [], []
    with TemporaryDirectory(prefix=".e116-arm-", dir=output_root) as stage_name:
        stage = Path(stage_name)
        result = stage / "result"
        result.mkdir(mode=0o700)
        for source, path in assets:
            case = source["roi_id"]
            sigma, radius = sigma_and_radius(source["mpp_xy"], dose_um)
            raster = stage / "blur.png"
            build_blur_raster(path, raster, source["size_xy_px"], sigma, radius)
            transformed_sha = e109.sha256(raster)
            transformed = {**source, "rgb_sha256": transformed_sha}
            print(
                f"E116 sigma={dose_um} µm ROI {case} native blurred image ready",
                file=sys.stderr,
                flush=True,
            )
            points, receipt, pre, post = e109.infer_roi(session, transformed, raster)
            raster.unlink()
            all_points.append((case, points))
            all_pre.append((case, pre))
            all_post.append((case, post))
            receipts.append(
                receipt
                | {
                    "source_rgb_sha256": source["rgb_sha256"],
                    "sigma_yx_px": sigma,
                    "radius_yx_px": radius,
                }
            )
        write_predictions(result / "predictions.csv", all_points)
        e109.write_candidates(result / "candidates-pre-nms.csv", all_pre)
        e109.write_candidates(result / "candidates-post-nms.csv", all_post)
        manifest = {
            "experiment": "E116",
            "dose_um": dose_um,
            "prospective_lock_sha256": lock_sha,
            "parity": parity,
            "asset_manifest_sha256": SOURCE_SHA256,
            "model_sha256": e109.MODEL_SHA256,
            "model_revision": e109.MODEL_REVISION,
            "e109_worker_sha256": E109_WORKER_SHA256,
            "worker_sha256": e109.sha256(Path(__file__)),
            "model_runtime_contract_sha256": e109.sha256(
                Path(e109.__file__).with_name("run_e107_nakamura_cpu.py")
            ),
            "provider": "CPUExecutionProvider",
            "engine": f"ONNX Runtime {e109.EXPECTED_ORT}",
            "threads": THREADS,
            "coordinate_frame": e109.COORDINATE_FRAME,
            "candidate_score_operator": ">",
            "candidate_score_floor": e109.CANDIDATE_THRESHOLD,
            "score_operator": ">",
            "threshold": e109.THRESHOLD,
            "nms_distance_native_px": e109.NMS_RADIUS_PX,
            "nms_scope": "whole ROI, Euclidean distance inclusive, descending confidence",
            "transform": {
                "axes": ["native_y", "native_x"],
                "boundary": "reflect at native ROI edge",
                "truncation_sigma": 4,
                "quantization": "clip to [0,255] and round half up",
                "resized": False,
            },
            "rois": receipts,
            "wall_seconds": perf_counter() - started,
            "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
            **{key: e109.sha256(result / name) for name, key in FILES.items()},
        }
        (result / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        result.rename(output_root / f"blur-{dose_um:.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "model",
        "asset-manifest",
        "baseline",
        "historical",
        "prospective-lock",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prospective-lock-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if e109.sha256(args.prospective_lock) != args.prospective_lock_sha256:
        raise ValueError("Prospective E116 design lock changed")
    if e109.sha256(Path(e109.__file__)) != E109_WORKER_SHA256:
        raise ValueError("The frozen E109 detector worker changed")
    if (
        args.model.stat().st_size != e109.MODEL_BYTES
        or e109.sha256(args.model) != e109.MODEL_SHA256
    ):
        raise ValueError("The detector weights differ from E109")
    parity = verify_parity(args.historical, args.baseline)
    args.asset_manifest_sha256 = SOURCE_SHA256
    assets = e109.load_assets(args)
    args.output.mkdir(mode=0o700)
    (args.output / "parity.json").write_text(
        json.dumps(parity, indent=2, sort_keys=True) + "\n"
    )
    session = e109.cpu_session(args.model, THREADS)
    for dose in DOSES_UM:
        arm(session, assets, dose, args.output, parity, args.prospective_lock_sha256)


if __name__ == "__main__":
    main()
