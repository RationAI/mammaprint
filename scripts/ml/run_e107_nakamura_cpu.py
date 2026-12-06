"""Run the frozen Nakamura mitosis detector on pinned public 640px ROIs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image


MODEL_REVISION = "a7b9935fdb5d29376c729f9a430432cc3bc3172c"
MODEL_SHA256 = "7696023607910fa01743723c0fb75dd6130966f4cba2f398004cf79e7ef35e2e"
MODEL_BYTES = 222_848_177
EXPECTED_ORT = "1.23.2"
TILE_SIZE = 640
THRESHOLD = 0.39
NMS_RADIUS_PX = 25
CONTEXT = (TILE_SIZE, TILE_SIZE)
COORDINATE_FRAME = "native_crop_pixel_edge_xy"


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def locked_json(path: Path, checksum: str) -> dict:
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != checksum:
        raise ValueError(f"Pinned JSON differs: {path.name}")
    return json.loads(source)


def input_tensor(path: Path, checksum: str) -> np.ndarray:
    if sha256(path) != checksum:
        raise ValueError(f"Pinned public ROI raster differs: {path.name}")
    with Image.open(path, formats=["PNG"]) as image:
        if image.size != CONTEXT or image.mode != "RGB":
            raise ValueError("Expected an exact native RGB 640 by 640 PNG")
        rgb = np.asarray(image, dtype=np.uint8)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255)


def detections(raw: np.ndarray) -> np.ndarray:
    if raw.shape != (1, 300, 6) or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError("Unexpected frozen detector output tensor")
    boxes = raw[0].astype(np.float64)
    eligible = (boxes[:, 5] == 0) & (boxes[:, 4] > THRESHOLD)
    selected = boxes[eligible]
    if (selected[:, :2] > selected[:, 2:4]).any() or (selected[:, 4] > 1).any():
        raise ValueError("Invalid mitosis bounding box or confidence")
    centers = (selected[:, :2] + selected[:, 2:4]) / 2
    in_crop = ((centers >= 0) & (centers < TILE_SIZE)).all(axis=1)
    xy_score = np.column_stack((centers[in_crop], selected[in_crop, 4]))
    # Any detection below the fixed cutoff has lower priority than an eligible one.
    order = np.argsort(-xy_score[:, 2])
    alive = np.ones(len(xy_score), dtype=bool)
    keep = []
    for index in order:
        if alive[index]:
            keep.append(index)
            delta = xy_score[:, :2] - xy_score[index, :2]
            alive[np.sum(delta * delta, axis=1) <= NMS_RADIUS_PX ** 2] = False
    return xy_score[keep]


def cpu_session(path: Path, threads: int):
    import onnxruntime as ort

    if ort.__version__ != EXPECTED_ORT or "CPUExecutionProvider" not in ort.get_available_providers():
        raise ValueError(f"Expected ONNX Runtime {EXPECTED_ORT} with CPUExecutionProvider")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (
        session.get_providers() != ["CPUExecutionProvider"]
        or [(v.name, v.type, v.shape) for v in inputs] != [("images", "tensor(float)", [1, 3, 640, 640])]
        or [(v.name, v.type, v.shape) for v in outputs] != [("output0", "tensor(float)", [1, 300, 6])]
    ):
        raise ValueError("Model tensor metadata differs from the publisher's FP32 contract")
    return session


def load_fixture(args) -> list[tuple[str, Path, str]]:
    geometry = locked_json(args.geometry, args.geometry_sha256)
    manifest = locked_json(args.asset_manifest, args.asset_manifest_sha256)
    if (
        geometry["schema_version"] != 1
        or geometry["coordinate_frame"] != COORDINATE_FRAME
        or manifest["schema_version"] != 1
        or manifest["coordinate_frame"] != COORDINATE_FRAME
        or manifest["geometry_sha256"] != args.geometry_sha256
    ):
        raise ValueError("Expected the locked local native pixel-edge frame")
    roi_ids = []
    for roi in geometry["rois"]:
        if tuple(roi["size_xy_px"]) != CONTEXT or roi["role"] not in {"candidate", "matched_control"}:
            raise ValueError("The fixture must contain native 640px paired ROIs")
        roi_ids.append(roi["roi_id"])
    entries = manifest["rois"]
    by_id = {entry["roi_id"]: entry for entry in entries}
    if set(by_id) != set(roi_ids) or len(by_id) != len(entries) or len(roi_ids) != len(by_id):
        raise ValueError("The asset manifest differs from the frozen ROI roster")
    fixture_dir = (args.asset_manifest.parent / "rgb").resolve(strict=True)
    assets = []
    for roi_id in roi_ids:
        entry = by_id[roi_id]
        relative = Path(entry["rgb_basename"])
        image = (fixture_dir / relative).resolve(strict=True)
        if relative.name != entry["rgb_basename"] or image.parent != fixture_dir or not image.is_file():
            raise ValueError("Every asset must be a local raster inside the fixture")
        assets.append((roi_id, image, entry["rgb_sha256"]))
    return assets


def run(args) -> None:
    if args.threads < 1 or args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Use positive CPU threads and a new output directory with an existing parent")
    assets = load_fixture(args)
    if args.model.stat().st_size != MODEL_BYTES or sha256(args.model) != MODEL_SHA256:
        raise ValueError("Model must match the author's exact unmodified FP32 ONNX artifact")
    start = perf_counter()
    session = cpu_session(args.model, args.threads)
    load_seconds = perf_counter() - start
    begin = perf_counter()
    rows = []
    for roi_id, path, checksum in assets:
        tensor = input_tensor(path, checksum)
        raw = session.run(["output0"], {"images": tensor})[0]
        points = detections(raw)
        if len(points):
            rows.extend((roi_id, *point) for point in points)
        else:
            rows.append((roi_id, "", "", ""))
    elapsed = perf_counter() - begin
    with TemporaryDirectory(prefix=".e107-nakamura-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        csv_path = stage / "predictions.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("roi_id", "x_px", "y_px", "score"))
            writer.writerows(rows)
        receipt = {
            "experiment": "E107",
            "model_revision": MODEL_REVISION,
            "model_sha256": MODEL_SHA256,
            "asset_manifest_sha256": args.asset_manifest_sha256,
            "geometry_sha256": args.geometry_sha256,
            "engine": f"ONNX Runtime {EXPECTED_ORT}",
            "provider": "CPUExecutionProvider",
            "threads": args.threads,
            "native_input_xy_px": CONTEXT,
            "coordinate_frame": COORDINATE_FRAME,
            "mitosis_class": 0,
            "score_operator": ">",
            "threshold": THRESHOLD,
            "nms_distance_native_px": NMS_RADIUS_PX,
            "loaded_rois": len(assets),
            "detections": sum(1 for _, _, _, score in rows if score != ""),
            "session_load_seconds": load_seconds,
            "roi_inference_seconds_including_decode_and_checks": elapsed,
            "points_sha256": sha256(csv_path),
        }
        (stage / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        if args.output.exists():
            raise FileExistsError(args.output)
        stage.rename(args.output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "asset-manifest", "geometry", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--asset-manifest-sha256", required=True)
    parser.add_argument("--geometry-sha256", required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
