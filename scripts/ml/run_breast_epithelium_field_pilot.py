"""Score blinded, native 10x breast H&E fields on CPU with the released FAST ONNX model."""

import argparse
import csv
import hashlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image


MODEL_SHA256 = "731423532c03ad0ec9b2dd89c6d3c43cff44ed69983afe1f74270b73149ee06a"
PATCH_SIZE = 1024
CLASSES = ("background", "invasive", "benign", "in_situ")
PADDING = 255
FIELD_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
Box = tuple[int, int, int, int]


def _box(xyxy: list[int], name: str) -> Box:
    if not isinstance(xyxy, list) or len(xyxy) != 4 or any(type(v) is not int for v in xyxy):
        raise ValueError(f"{name} must be a four-integer rectangle")
    left, top, right, bottom = xyxy
    if not (0 <= left < right <= PATCH_SIZE and 0 <= top < bottom <= PATCH_SIZE):
        raise ValueError(f"{name} must be inside the model input")
    return left, top, right, bottom


def _pixels(box: Box) -> int:
    left, top, right, bottom = box
    return (right - left) * (bottom - top)


def _slice(box: Box) -> tuple[slice, slice]:
    left, top, right, bottom = box
    return slice(top, bottom), slice(left, right)


def _prepare_field(field: dict, directory: Path) -> tuple[np.ndarray, Box, Box, Box]:
    if set(field) != {"id", "sha256", "central_xyxy", "valid_xyxy"}:
        raise ValueError("Field requires only a blind ID, crop digest and the two image-space rectangles")
    field_id = field["id"]
    if not isinstance(field_id, str) or not FIELD_ID.fullmatch(field_id):
        raise ValueError("Field ID must use ASCII letters, numbers, hyphens or underscores")
    central = _box(field["central_xyxy"], "central_xyxy")
    valid = _box(field["valid_xyxy"], "valid_xyxy")
    intersection = _box(
        [
            max(central[0], valid[0]),
            max(central[1], valid[1]),
            min(central[2], valid[2]),
            min(central[3], valid[3]),
        ],
        "central/valid intersection",
    )
    crop = (directory / f"{field_id}.png").read_bytes()
    if hashlib.sha256(crop).hexdigest() != field["sha256"]:
        raise ValueError(f"Crop digest mismatch for {field_id}")
    with Image.open(io.BytesIO(crop)) as source:
        if source.format != "PNG" or source.mode != "RGB" or source.size != (PATCH_SIZE, PATCH_SIZE):
            raise ValueError(f"{field_id} must have a 1024 by 1024 RGB PNG crop")
        image = np.array(source)
    if _pixels(valid) < PATCH_SIZE**2:
        pad = np.ones((PATCH_SIZE, PATCH_SIZE), dtype=bool)
        pad[_slice(valid)] = False
        if np.any(image[pad] != PADDING):
            raise ValueError(f"Crop padding for {field_id} must be white")
    return image, central, valid, intersection


def _session(ort, model: Path, threads: int):
    source = model.read_bytes()
    if hashlib.sha256(source).hexdigest() != MODEL_SHA256:
        raise ValueError("FAST model digest mismatch")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(source, sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Expected a CPU-only session, got {session.get_providers()}")
    (model_input,) = session.get_inputs()
    (model_output,) = session.get_outputs()
    if (
        model_input.shape[1:] != [PATCH_SIZE, PATCH_SIZE, 3]
        or model_output.shape[1:] != [PATCH_SIZE, PATCH_SIZE, len(CLASSES)]
        or model_input.type != "tensor(float)"
        or model_output.type != "tensor(float)"
    ):
        raise ValueError("Unexpected FAST model input or output signature")
    return session, model_input.name, model_output.name


def run(model: Path, manifest: Path, output: Path, threads: int) -> None:
    import onnxruntime as ort

    start = time.perf_counter()
    if threads < 1:
        raise ValueError("Threads must be positive")
    blind_payload = manifest.read_bytes()
    config = json.loads(blind_payload)
    if set(config) != {"schema_version", "fields"} or config["schema_version"] != 1:
        raise ValueError("Expected the version 1 blind field manifest")
    fields = config["fields"]
    if not isinstance(fields, list) or not fields:
        raise ValueError("Manifest must contain at least one field")
    if len({field["id"] for field in fields}) != len(fields):
        raise ValueError("Field IDs must be unique")

    session, input_name, output_name = _session(ort, model, threads)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output / "masks").mkdir(mode=0o700)
    (output / "blind-input.json").write_bytes(blind_payload)
    rows = []
    for field in fields:
        image, central, valid, intersection = _prepare_field(field, manifest.parent)
        field_id = field["id"]
        input_rgb = image[np.newaxis].astype(np.float32) * np.float32(1.0 / 255.0)
        inference_start = time.perf_counter()
        (probabilities,) = session.run([output_name], {input_name: input_rgb})
        inference_seconds = time.perf_counter() - inference_start
        probabilities = probabilities[0]
        expected_shape = (PATCH_SIZE, PATCH_SIZE, len(CLASSES))
        if (
            probabilities.shape != expected_shape
            or not np.isfinite(probabilities).all()
            or probabilities.min() < 0
            or probabilities.max() > 1
            or not np.allclose(probabilities.sum(axis=-1), 1.0, atol=1e-5, rtol=0)
        ):
            raise ValueError(f"Invalid FAST class probabilities for {field_id}")
        labels = probabilities.argmax(axis=-1).astype(np.uint8)
        central_probabilities = probabilities[_slice(intersection)]
        central_labels = labels[_slice(intersection)]
        counts = np.bincount(central_labels.ravel(), minlength=len(CLASSES))
        soft_means = central_probabilities.mean(axis=(0, 1), dtype=np.float64)
        valid_pixels = _pixels(intersection)
        central_pixels = _pixels(central)
        row = {
            "id": field_id,
            "central_pixels": central_pixels,
            "valid_central_pixels": valid_pixels,
            "valid_fraction": valid_pixels / central_pixels,
            "inference_seconds": inference_seconds,
        }
        for i, name in enumerate(CLASSES):
            row[f"{name}_argmax_fraction"] = float(counts[i] / valid_pixels)
            row[f"{name}_mean_probability"] = float(soft_means[i])
        mask = np.full((PATCH_SIZE, PATCH_SIZE), PADDING, dtype=np.uint8)
        mask[_slice(valid)] = labels[_slice(valid)]
        mask_path = output / "masks" / f"{field_id}.png"
        Image.fromarray(mask).save(mask_path)
        row["mask_sha256"] = hashlib.sha256(mask_path.read_bytes()).hexdigest()
        rows.append(row)
    with (output / "field-scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "model_sha256": MODEL_SHA256,
        "blind_manifest_sha256": hashlib.sha256(blind_payload).hexdigest(),
        "onnxruntime": ort.__version__,
        "providers": session.get_providers(),
        "intra_op_threads": threads,
        "inter_op_threads": 1,
        "classes": list(CLASSES),
        "invalid_pixel_value": PADDING,
        "fields": len(rows),
        "wall_seconds": time.perf_counter() - start,
    }
    (output / "run.json").write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.model, args.manifest, args.output, args.threads)


if __name__ == "__main__":
    main()
