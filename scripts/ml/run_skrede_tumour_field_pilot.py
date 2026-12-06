"""Run the frozen Skrede tumour model on paired native H&E contexts on CPU."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from scipy.special import log_softmax

from preprocessing.slide_statistics import file_digest, write_json


MODEL_SHA256 = "9f6d55b237a87aadc4e60b159e4ea262176c95714754bf40021596cf78c6ace9"
SOURCE_REVISION = "b639df931cea85bbcccbef3924af4a492bb5c0d3"
SOURCE_HASHES = {
    "encoders_init.py": "85a633e12952d0f63eeee0d994bdd702afb41a01b1d36748af152fa51352524a",
    "timm_nfnet_encoder.py": "b273f5d4f0590deded378fc44c84eb856ca747025971dd822aa71293b124fa02",
    "deeplabv3plus_gn/__init__.py": "57c31421c5bb3c0d8b125bd5f6fb2b6195fa93c336c579527fff220f05150c88",
    "deeplabv3plus_gn/model.py": "a9d7cbc357aca9ef11531adf677d5041adcc88e84d65acc69d7b6442fb7e0753",
    "deeplabv3plus_gn/decoder.py": "ca90fc71ca0d8e4ba9b97d3945dfd91cbeb38a5e13ed97e94ed3012f4b3ff7f9",
}
ENCODER = "timm-eca-nfnet-l3"
NORMALIZATION = {
    "input_space": "RGB",
    "input_range": (0, 1),
    "mean": (0.8297992, 0.7106879, 0.8241846),
    "std": (0.1051075, 0.1543867, 0.09917571),
}
CONTEXTS = (672, 1344)
FOOTPRINT = 224
CLASSES = ("background", "nontumour", "tumour")


def load_model(author: Path, checkpoint: Path):
    for name, digest in SOURCE_HASHES.items():
        if file_digest(author / name) != digest:
            raise ValueError(f"Pinned author source differs for {name}")
    if file_digest(checkpoint) != MODEL_SHA256:
        raise ValueError("Skrede checkpoint does not match the verified publisher file")
    for name, version in (("timm", "0.4.12"), ("segmentation-models-pytorch", "0.2.1")):
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Use the pinned {name} {version} from the author setup")

    sys.path.insert(0, str(author.resolve()))
    from deeplabv3plus_gn import DeepLabV3PlusGN
    from encoders_init import get_preprocessing_fn

    start = perf_counter()
    snapshot = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if snapshot["step"] != 500_000:
        raise ValueError("Unexpected recorded checkpoint step")
    state = snapshot["network_state"]
    if all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    if not all(
        isinstance(value, torch.Tensor)
        and (not value.is_floating_point() or value.dtype == torch.float32)
        for value in state.values()
    ):
        raise ValueError(
            "The published network state must contain the original FP32 weights"
        )
    model = DeepLabV3PlusGN(
        encoder_name=ENCODER,
        encoder_depth=5,
        encoder_weights=None,
        encoder_output_stride=16,
        decoder_channels=256,
        decoder_atrous_rates=(12, 24, 36),
        in_channels=3,
        classes=len(CLASSES),
        activation=None,
        upsampling=4,
        aux_params=None,
    ).eval()
    model.load_state_dict(state, strict=True)
    normalizer = get_preprocessing_fn(ENCODER, pretrained=None, **NORMALIZATION)
    receipt = {
        "checkpoint_step": int(snapshot["step"]),
        "strict_network_state": True,
        "parameters": sum(p.numel() for p in model.parameters()),
        "state_tensors": len(state),
        "checkpoint_load_and_model_setup_seconds": perf_counter() - start,
    }
    return model, normalizer, receipt


def predict(model, normalizer, rgb, roi):
    tensor = torch.from_numpy(
        np.ascontiguousarray(normalizer(rgb).transpose(2, 0, 1), dtype=np.float32)
    )
    start = perf_counter()
    with torch.inference_mode():
        logits = model(tensor[None]).numpy()
    forward_seconds = perf_counter() - start
    if (
        logits.shape != (1, len(CLASSES), *rgb.shape[:2])
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Unexpected model logits")
    left, top, right, bottom = roi
    probabilities = np.exp(log_softmax(logits[0, :, top:bottom, left:right], axis=0))
    return probabilities, forward_seconds


def read_context(folder: Path, alias: str, spec: dict, size: int):
    name = f"{alias}-{size}.png"
    roi_start = (size - FOOTPRINT) // 2
    expected_roi = [roi_start, roi_start, roi_start + FOOTPRINT, roi_start + FOOTPRINT]
    if (
        spec["path"] != name
        or spec["context_pixels"] != size
        or spec["roi_xyxy"] != expected_roi
        or file_digest(folder / name) != spec["sha256"]
    ):
        raise ValueError(f"Context geometry or checksum changed for {name}")
    with Image.open(folder / name) as image:
        if image.mode != "RGB" or image.size != (size, size):
            raise ValueError(f"Expected native RGB dimensions for {name}")
        return np.asarray(image), expected_roi


def summarize_one(alias, size, probabilities, seconds):
    classes = probabilities.argmax(axis=0)
    row = {"alias": alias, "context_pixels": size, "forward_seconds": seconds}
    for i, label in enumerate(CLASSES):
        row[f"mean_{label}_probability"] = float(
            probabilities[i].mean(dtype=np.float64)
        )
        row[f"argmax_{label}_area"] = float(np.mean(classes == i))
    return row


def pilot(model, normalizer, folder: Path, digest: str):
    manifest_path = folder / "manifest.json"
    if file_digest(manifest_path) != digest:
        raise ValueError("The paired native scope changed after the context lock")
    fields = json.loads(manifest_path.read_bytes())["fields"]
    aliases = [field["alias"] for field in fields]
    if len(aliases) != 6 or set(aliases) != {
        f"V{i:02d}-{j}" for i in range(1, 4) for j in (1, 2)
    }:
        raise ValueError("Expected the locked six alias-only footprints")
    measured, rows = [], []
    for field in fields:
        alias = field["alias"]
        contexts = [
            read_context(folder, alias, field["size"][str(size)], size)
            for size in CONTEXTS
        ]
        start = (CONTEXTS[1] - CONTEXTS[0]) // 2
        end = start + CONTEXTS[0]
        if not np.array_equal(contexts[0][0], contexts[1][0][start:end, start:end]):
            raise ValueError(
                f"Context images disagree on original H&E pixels for {alias}"
            )
        predictions = []
        for size, (image, roi) in zip(CONTEXTS, contexts, strict=True):
            probabilities, seconds = predict(model, normalizer, image, roi)
            predictions.append(probabilities)
            rows.append(summarize_one(alias, size, probabilities, seconds))
        measured.append(predictions)
        print(f"Scored both contexts for {alias}", flush=True)
    return rows, np.asarray(aliases), np.asarray(measured)


def max_rss_mib():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (2**20 if sys.platform == "darwin" else 2**10)


def run(
    author: Path,
    checkpoint: Path,
    contexts: Path,
    context_sha256: str,
    output: Path,
    threads: int,
):
    start = perf_counter()
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(threads)
    model, normalizer, receipt = load_model(author, checkpoint)
    smoke = np.random.default_rng(59).integers(0, 256, (160, 160, 3), dtype=np.uint8)
    first, first_seconds = predict(model, normalizer, smoke, (0, 0, 160, 160))
    second, second_seconds = predict(model, normalizer, smoke, (0, 0, 160, 160))
    if not np.array_equal(first, second):
        raise ValueError("The synthetic CPU replay differed on identical input")
    rows, aliases, probabilities = pilot(model, normalizer, contexts, context_sha256)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".skrede-field-pilot-", dir=output.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir(mode=0o700)
        with (result / "field-scores.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(
            result / "footprint-probabilities.npz",
            aliases=aliases,
            context_pixels=CONTEXTS,
            classes=CLASSES,
            probabilities=probabilities,
        )
        write_json(
            result / "manifest.json",
            receipt
            | {
                "checkpoint_sha256": MODEL_SHA256,
                "source_revision": SOURCE_REVISION,
                "author_file_hashes": SOURCE_HASHES,
                "runner_sha256": file_digest(Path(__file__)),
                "normalization": NORMALIZATION,
                "native_context_manifest_sha256": context_sha256,
                "context_pixel_sizes": CONTEXTS,
                "footprint_pixels": FOOTPRINT,
                "field_count": len(aliases),
                "device": "cpu",
                "precision": "float32",
                "torch_threads": threads,
                "synthetic_replay_exact": True,
                "synthetic_forward_seconds": [first_seconds, second_seconds],
                "rss_peak_mib": max_rss_mib(),
                "elapsed_seconds": perf_counter() - start,
                "versions": {
                    name: importlib.metadata.version(name)
                    for name in (
                        "torch",
                        "torchvision",
                        "timm",
                        "segmentation-models-pytorch",
                        "numpy",
                        "scipy",
                        "pillow",
                    )
                },
                "artifacts": {p.name: file_digest(p) for p in result.iterdir()},
            },
        )
        result.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("author", "checkpoint", "contexts", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--context-sha256", required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    os.umask(0o077)
    run(
        args.author,
        args.checkpoint,
        args.contexts,
        args.context_sha256,
        args.output,
        args.threads,
    )


if __name__ == "__main__":
    main()
