"""Replay the three sealed public E161 inputs with all original model channels."""

import argparse
import os
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from scripts.ml import run_e161_tiger_held_forward as native
from scripts.preprocessing.acquire_e161_tiger_roi_pairs import load_pinned


LOCK_SHA = "770b58722e71628d3b15fc6a6eb9c9cd6968bc8627563ba85b801821b743603b"


def original_npz(root, alias, expected):
    source = root / alias / "posteriors.npz"
    if source.is_symlink() or source.stat().st_mode & 0o077:
        raise ValueError("Expected protected original native probabilities")
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Original frozen E161 posterior checksum diverged")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        if (
            set(data.files) != {"probabilities", "channels"}
            or data["channels"].tolist() != native.FIELD_CHANNELS
        ):
            raise ValueError("Original E161 posterior archive schema differs")
        return data["probabilities"]


def load_replay_inputs(args, lock):
    pins = lock["pins"]
    e161 = load_pinned(args.e161_lock, pins["e161_protocol_sha256"])
    old_prep = load_pinned(
        args.e161 / "prepared/manifest.json", pins["e161_prepared_sha256"]
    )
    old_forward = load_pinned(
        args.e161 / "forward/manifest.json", pins["e161_original_forward_sha256"]
    )
    e155 = load_pinned(args.e155_protocol, pins["e155_native_cpu_protocol_sha256"])
    load_pinned(args.e158_parity, pins["e158_exact_baseline_aggregate_sha256"])
    if (
        native.digest(Path(native.__file__))
        != pins["e161_native_projection_extension_sha256"]
        or native.digest(args.e161 / "acquired/acquisition.json")
        != pins["e161_original_acquisition_sha256"]
        or old_prep["acquisition_sha256"] != pins["e161_original_acquisition_sha256"]
        or old_prep["lock_sha256"] != pins["e161_protocol_sha256"]
        or old_forward["lock_sha256"] != pins["e161_protocol_sha256"]
        or old_forward["prepared_sha256"] != pins["e161_prepared_sha256"]
        or old_forward["e155_protocol_sha256"]
        != pins["e155_native_cpu_protocol_sha256"]
        or old_forward["e158_reference_parity_sha256"]
        != pins["e158_exact_baseline_aggregate_sha256"]
        or e161["e155_acquisition_protocol_sha256"]
        != pins["e155_native_cpu_protocol_sha256"]
        or list(old_prep["fields"]) != lock["replay"]["field_aliases"]
        or list(old_forward["fields"]) != lock["replay"]["field_aliases"]
        or args.e161.is_symlink()
        or args.e161.stat().st_mode & 0o077
    ):
        raise ValueError("Prior E161 replay provenance differs from E168 lock")
    return old_prep, old_forward, e155["model"]


def run(args):
    lock = load_pinned(args.lock, LOCK_SHA)
    prep, prior, model_pins = load_replay_inputs(args, lock)
    if args.output.exists() or args.output.parent.stat().st_mode & 0o077:
        raise ValueError("Expect a fresh output in owner-only scratch")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from scripts.ml import run_tmeseg_breast_cpu as model

    labels = lock["replay"]["channel_labels_in_checkpoint_index_order"]
    if (
        native.digest(Path(model.__file__)) != model_pins["adapter_sha256"]
        or model.tf.__version__ != model_pins["version"]
        or prior["runtime"]["tensorflow_version"] != model_pins["version"]
        or prior["runtime"]["model_revision"] != model_pins["revision"]
        or prior["runtime"]["threads"] != 4
        or model_pins["cpu_threads"] != 4
        or {name: v[1] for name, v in model.RECORDS.items()}
        != model_pins["files_sha256"]
    ):
        raise ValueError("Frozen adapter, CPU runtime or weight identity differs")
    start = perf_counter()
    model.configure(model_pins["cpu_threads"])
    net, _ = model.load_model(args.checkpoint)
    if [net.config.id2label[i] for i in range(9)] != labels:
        raise ValueError("Frozen checkpoint class names changed")
    model.predict(net, np.zeros((512, 512, 3), dtype=np.uint8))
    fields = {}
    with TemporaryDirectory(prefix=".e168-forward-", dir=args.output.parent) as temp:
        stage = Path(temp) / "forward"
        stage.mkdir()
        for alias in lock["replay"]["field_aliases"]:
            prepared, before = prep["fields"][alias], prior["fields"][alias]
            rgb_path = args.e161 / "acquired" / alias / "image.png"
            owner_path = args.e161 / "prepared" / alias / "owner.npy"
            for path, key in ((rgb_path, "image_sha256"), (owner_path, "owner_sha256")):
                if (
                    path.is_symlink()
                    or path.stat().st_mode & 0o077
                    or prepared[key] != before[key]
                    or native.digest(path) != before[key]
                ):
                    raise ValueError(f"Original E161 native input diverged for {alias}")
            with Image.open(rgb_path) as image:
                if (
                    image.format != "PNG"
                    or image.mode != "RGB"
                    or list(image.size) != prepared["size_xy"]
                ):
                    raise ValueError("Original native E161 RGB geometry differs")
                rgb = np.array(image)
            if sha256(rgb.tobytes()).hexdigest() != prepared["native_rgb_sha256"]:
                raise ValueError(
                    "Decoded pixels differ from E161's independently verified RGB"
                )
            owner = np.load(owner_path, allow_pickle=False)
            schedule = prepared["patch_starts_xy"]
            if before["passes"] != 9 or len(schedule) != before["passes"]:
                raise ValueError("Exact nine-window geometry differs")
            mapped = native.project(
                rgb,
                owner,
                schedule,
                lambda tile: model.predict(net, tile),
                channel_indices=tuple(range(9)),
            )
            previous = original_npz(
                args.e161 / "forward", alias, before["posterior_sha256"]
            )
            valid = owner >= 0
            if not np.array_equal(
                mapped[1:4].view(np.uint32), previous.view(np.uint32)
            ) or not np.all(
                np.abs(mapped[:, valid].sum(axis=0, dtype=np.float64) - 1) <= 1e-6
            ):
                raise ValueError(
                    f"Existing three channels failed bitwise parity in {alias}"
                )
            out = stage / alias / "posteriors.npz"
            out.parent.mkdir()
            np.savez(out, probabilities=mapped, channels=labels)
            fields[alias] = {
                "owner_sha256": before["owner_sha256"],
                "image_sha256": before["image_sha256"],
                "original_three_channel_sha256": before["posterior_sha256"],
                "new_nine_channel_sha256": native.digest(out),
                "three_channels_bitwise_equal_including_missing_border": True,
                "valid_native_pixels": np.count_nonzero(valid),
                "original_native_cpu_windows": len(schedule),
            }
            print(
                f"{alias} verified nine channels and bitwise parity on all three original channels.",
                flush=True,
            )
        manifest = {
            "schema_version": 1,
            "analysis_lock_sha256": LOCK_SHA,
            "e161_prepared_sha256": lock["pins"]["e161_prepared_sha256"],
            "e161_original_forward_sha256": lock["pins"][
                "e161_original_forward_sha256"
            ],
            "channels": labels,
            "fields": fields,
            "threads": model_pins["cpu_threads"],
            "tensorflow_version": model_pins["version"],
        }
        native.write_json(stage / "manifest.json", manifest)
        native.write_json(
            stage / "timing.private.json",
            {"seconds_including_model_load": perf_counter() - start},
        )
        stage.rename(args.output)
    print(native.digest(args.output / "manifest.json"))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "lock",
        "e161",
        "e161-lock",
        "e155-protocol",
        "e158-parity",
        "checkpoint",
        "output",
    ):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    run(parser.parse_args())
