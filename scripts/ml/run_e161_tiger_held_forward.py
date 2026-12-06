"""Replay the exact E155 TMEseg CPU model on three geometry-qualified E161 RGBs."""

import argparse
import json
import os
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from scripts.preprocessing.acquire_e161_tiger_roi_pairs import LOCK_SHA, load_pinned


FIELD_CHANNELS = ["tumor", "stroma", "inflam"]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def project(rgb, owner, starts, callback, channel_indices=(1, 2, 3)):
    if (
        rgb.shape != (*owner.shape, 3)
        or rgb.dtype != np.uint8
        or owner.dtype != np.int16
    ):
        raise ValueError("RGB and native owner have different axes or dtype")
    if (
        not channel_indices
        or len(set(channel_indices)) != len(channel_indices)
        or not all(0 <= i < 9 for i in channel_indices)
    ):
        raise ValueError("Invalid subset of the original nine model channels")
    maps = np.full((len(channel_indices), *owner.shape), np.nan, dtype=np.float32)
    if np.min(owner) != -1 or np.max(owner) != len(starts) - 1:
        raise ValueError("Native owner footprint is not the fixed support")
    for i, (x, y) in enumerate(starts):
        tile = rgb[y : y + 512, x : x + 512]
        if tile.shape != (512, 512, 3):
            raise ValueError("Incomplete native context cannot be resized or padded")
        prob = callback(tile)
        if prob.shape != (9, 448, 448) or prob.dtype != np.float32:
            raise ValueError("Unexpected original adapter output")
        target = np.s_[y + 32 : y + 480, x + 32 : x + 480]
        use = owner[target] == i
        if not np.any(use):
            raise ValueError("Fixed projection window has no native owner")
        maps[:, target[0], target[1]][:, use] = prob[list(channel_indices)][:, use]
    valid = owner >= 0
    learned = maps[:, valid]
    if (
        not np.isnan(maps[:, ~valid]).all()
        or not np.isfinite(learned).all()
        or np.any((learned < 0) | (learned > 1))
        or np.any(learned.sum(axis=0) > 1 + 1e-6)
    ):
        raise ValueError("Frozen-output posterior support or values changed")
    return maps


def run(args):
    lock = load_pinned(args.lock, LOCK_SHA)
    e155 = load_pinned(args.e155_protocol, lock["e155_acquisition_protocol_sha256"])
    load_pinned(args.e158_parity, lock["e158_exact_aggregate_sha256"])
    prepared = load_pinned(args.prepared / "manifest.json", args.prepared_sha256)
    if (
        prepared["lock_sha256"] != LOCK_SHA
        or prepared["scope_sha256"] != lock["e160_selected_scope_sha256"]
        or list(prepared["fields"]) != lock["field_aliases"]
        or digest(args.acquired / "acquisition.json") != prepared["acquisition_sha256"]
    ):
        raise ValueError("Exact model inputs do not bind the authorized scope")
    timing = {"timing": {}}
    aliases = lock["field_aliases"]
    pins = e155["model"]
    for alias in aliases:
        record = prepared["fields"][alias]
        path = args.acquired / alias / "image.png"
        if (
            path.is_symlink()
            or path.stat().st_mode & 0o077
            or digest(path) != record["image_sha256"]
            or digest(args.prepared / alias / "owner.npy") != record["owner_sha256"]
        ):
            raise ValueError(f"Native forward inputs changed for {alias}")
    if args.output.exists() or args.output.parent.stat().st_mode & 0o077:
        raise ValueError("Expected new forward destination in owner-private parent")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from scripts.ml import run_tmeseg_breast_cpu as model_adapter

    forward = lock["forward"]
    if (
        digest(Path(model_adapter.__file__)) != pins["adapter_sha256"]
        or model_adapter.tf.__version__ != pins["version"]
        or forward["tensorflow_version"] != pins["version"]
        or forward["cpu_threads"] != pins["cpu_threads"]
        or pins["channels"] != {"tumor": 1, "stroma": 2, "inflam": 3}
        or pins["files_sha256"]
        != {name: data[1] for name, data in model_adapter.RECORDS.items()}
    ):
        raise ValueError("E155 adapter, runtime or pinned weight identities changed")
    start = perf_counter()
    model_adapter.configure(pins["cpu_threads"])
    model, _ = model_adapter.load_model(args.checkpoint)
    if [model.config.id2label[i] for i in (1, 2, 3)] != FIELD_CHANNELS:
        raise ValueError("Original posterior channel labels changed")
    model_adapter.predict(model, np.zeros((512, 512, 3), dtype=np.uint8))
    fields = {}
    with TemporaryDirectory(prefix=".e161-forward-", dir=args.output.parent) as temp:
        stage = Path(temp) / "forward"
        stage.mkdir()
        for alias in aliases:
            tick = perf_counter()
            record = prepared["fields"][alias]
            with Image.open(args.acquired / alias / "image.png") as image:
                if image.mode != "RGB" or list(image.size) != record["size_xy"]:
                    raise ValueError("Native inference image has changed frame")
                rgb = np.array(image)
            if sha256(rgb.tobytes()).hexdigest() != record["native_rgb_sha256"]:
                raise ValueError("Native inference differs from pre-score verified RGB")
            owner = np.load(args.prepared / alias / "owner.npy", allow_pickle=False)
            starts = record["patch_starts_xy"]
            maps = project(
                rgb, owner, starts, lambda tile: model_adapter.predict(model, tile)
            )
            output = stage / alias / "posteriors.npz"
            output.parent.mkdir()
            np.savez(output, probabilities=maps, channels=FIELD_CHANNELS)
            fields[alias] = {
                "image_sha256": record["image_sha256"],
                "owner_sha256": record["owner_sha256"],
                "posterior_sha256": digest(output),
                "passes": len(starts),
            }
            timing["timing"][alias] = perf_counter() - tick
            print(
                f"{alias} verified {len(starts)} native CPU forward windows.",
                flush=True,
            )
        timing["elapsed_seconds_including_model_load"] = perf_counter() - start
        manifest = {
            "schema_version": 1,
            "lock_sha256": LOCK_SHA,
            "prepared_sha256": args.prepared_sha256,
            "e158_reference_parity_sha256": lock["e158_exact_aggregate_sha256"],
            "e155_protocol_sha256": lock["e155_acquisition_protocol_sha256"],
            "runtime": {
                "tensorflow_version": pins["version"],
                "threads": pins["cpu_threads"],
                "input_scale_nominal_um": 0.5,
                "channels": FIELD_CHANNELS,
                "model_revision": pins["revision"],
            },
            "fields": fields,
        }
        write_json(stage / "manifest.json", manifest)
        write_json(stage / "timing.private.json", timing)
        stage.rename(args.output)
    print(digest(args.output / "manifest.json"))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e155-protocol",
        "e158-parity",
        "prepared",
        "acquired",
        "checkpoint",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    run(parser.parse_args())
