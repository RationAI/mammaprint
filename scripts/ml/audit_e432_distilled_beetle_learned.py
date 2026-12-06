"""Verify the frozen public BEETLE checkpoint on synthetic-only author CPU inputs."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import stat
import sys
import time
import zipfile
from collections import OrderedDict
from pathlib import Path, PurePosixPath

from scripts.ml import audit_e431_distilled_beetle_author_runtime as runtime
from scripts.ml.audit_e427_distilled_beetle_cpu import (
    NAME,
    WEIGHT_BYTES,
    WEIGHT_SHA,
    peak_rss_bytes,
    synthetic_rgb,
)


LOCK_SHA = "51840ba1aaeedfbe5b02cf2bbb3c02a3353fee3080c868c38a496415e7e6a87f"
REQUIRE = runtime.require
STRUCTURAL_MEMBERS = {
    "data.pkl",
    "byteorder",
    "version",
    ".format_version",
    ".storage_alignment",
    ".data/serialization_id",
}


def pinned_json(path, digest):
    REQUIRE(
        not path.is_symlink() and runtime.sha(path) == digest,
        "Reviewed input digest changed",
    )
    return json.loads(path.read_bytes())


def private_stage(path):
    runtime.private_root(path)
    REQUIRE(
        path.is_absolute()
        and path.resolve() == path
        and path.parent == Path("/private/tmp"),
        "Expected an exact owner-only local scratch stage",
    )


def identity(path, expected_bytes, expected_sha):
    info = path.stat(follow_symlinks=False)
    REQUIRE(
        stat.S_ISREG(info.st_mode)
        and stat.S_IMODE(info.st_mode) == 0o600
        and info.st_uid == os.getuid()
        and info.st_size == expected_bytes
        and runtime.sha(path) == expected_sha,
        "Expected exact verified owner-only checkpoint bytes",
    )
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def static_archive(path, expected_bytes):
    import torch

    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = [entry.filename for entry in members]
        REQUIRE(
            0 < len(names) <= 10_000
            and len(set(names)) == len(names)
            and all("/" in name for name in names),
            "Checkpoint ZIP archive has unexpected member scope",
        )
        roots, local = set(), {}
        for entry in members:
            raw = entry.filename.split("/")
            parts = PurePosixPath(entry.filename)
            kind = stat.S_IFMT(entry.external_attr >> 16)
            REQUIRE(
                all(part not in ("", ".", "..") for part in raw)
                and not parts.is_absolute()
                and "\\" not in entry.filename
                and kind in (0, stat.S_IFREG)
                and not entry.flag_bits & 1
                and entry.compress_type == zipfile.ZIP_STORED
                and entry.file_size == entry.compress_size,
                "Invalid or unsupported PyTorch ZIP member path or storage",
            )
            root, member = entry.filename.split("/", 1)
            roots.add(root)
            REQUIRE(
                member in STRUCTURAL_MEMBERS
                or re.fullmatch(r"data/(0|[1-9][0-9]*)", member),
                "PyTorch ZIP contains an unsupported member",
            )
            REQUIRE(member not in local, "PyTorch archive has competing member paths")
            local[member] = entry
        REQUIRE(
            len(roots) == 1
            and {"data.pkl", "version"} <= local.keys()
            and any(key.startswith("data/") for key in local)
            and local["data.pkl"].file_size <= 16_000_000
            and sum(entry.file_size for entry in members) <= expected_bytes,
            "The exact PyTorch ZIP storage scope was not met",
        )
        if "byteorder" in local:
            REQUIRE(
                local["byteorder"].file_size <= 8
                and archive.read(local["byteorder"]).decode() == sys.byteorder,
                "Unsupported archive byte order",
            )
        storage_count = sum(key.startswith("data/") for key in local)
        pickle_bytes = local["data.pkl"].file_size
    torch.serialization.clear_safe_globals()
    unknown = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    REQUIRE(not unknown, "Checkpoint contains unapproved pickle globals")
    return {
        "zip_entries": len(members),
        "storage_entries": storage_count,
        "pickle_member_declared_bytes": pickle_bytes,
        "unapproved_pickle_globals": 0,
        "checkpoint_deserialized": False,
        "explicit_additional_pickle_globals": len(
            torch.serialization.get_safe_globals()
        ),
    }


def static_record(root):
    path = root / NAME
    before = identity(path, WEIGHT_BYTES, WEIGHT_SHA)
    proof = static_archive(path, WEIGHT_BYTES)
    after = path.stat(follow_symlinks=False)
    REQUIRE(
        before == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
        "Checkpoint changed during the static audit",
    )
    return {
        "experiment": "E432",
        "mode": "static",
        "lock_sha256": LOCK_SHA,
        "checkpoint_sha256": WEIGHT_SHA,
        "checkpoint_bytes": WEIGHT_BYTES,
        **proof,
    }


def model_state(checkpoint):
    import torch

    REQUIRE(
        type(checkpoint) in (dict, OrderedDict)
        and checkpoint
        and all(type(key) is str for key in checkpoint),
        "Restricted checkpoint must be a named direct or author-supported nested model state",
    )
    nested = type(checkpoint.get("model")) in (dict, OrderedDict)
    state = checkpoint["model"] if nested else checkpoint
    REQUIRE(
        0 < len(state) <= 20_000
        and all(
            type(key) is str
            and 0 < len(key) <= 512
            and type(value) is torch.Tensor
            and value.device.type == "cpu"
            and value.layout == torch.strided
            and value.is_contiguous()
            for key, value in state.items()
        ),
        "Model state must have contiguous dense CPU tensors and string keys only",
    )
    return state, nested, len(checkpoint) - 1 if nested else 0


def author_mapped_state(state, is_smp, remap):
    mapped = dict(state)
    if is_smp(mapped):
        mapped = remap(mapped)
        extra = sum(
            bool(re.fullmatch(r"encoder\.block\d+\.\d+\.attn\.kv\.(weight|bias)", key))
            for key in state
        )
        REQUIRE(
            len(mapped) == len(state) + extra,
            "Known author mapping lost or collided tensors",
        )
    if not any(key.startswith("model.") for key in mapped) and any(
        key.startswith(("segformer.", "decode_head.")) for key in mapped
    ):
        mapped = {f"model.{key}": value for key, value in mapped.items()}
    return mapped


def exact_schema(state, expected):
    import torch

    REQUIRE(
        set(state) == set(expected),
        "Author mapping did not give precisely the graph state keys",
    )
    REQUIRE(
        all(
            value.shape == expected[key].shape
            and value.dtype == expected[key].dtype
            and value.device.type == "cpu"
            and value.layout == torch.strided
            and value.is_contiguous()
            and (not value.is_floating_point() or bool(torch.isfinite(value).all()))
            for key, value in state.items()
        ),
        "Author tensor shape, dtype, device or finite-value contract differs",
    )


def tensor_digest(state):
    result = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        descriptor = json.dumps([key, list(value.shape), str(value.dtype)]).encode()
        result.update(len(descriptor).to_bytes(4, "big"))
        result.update(descriptor)
        result.update(memoryview(value.detach().numpy()).cast("B"))
    return result.hexdigest()


def verify_overlay(stage, runtime_root, seal):
    private_stage(runtime_root)
    runtime.verify_source(
        runtime_root,
        runtime.read_lock(
            Path(
                "outputs/mask-error-driven-loop-20261205/e431-distilled-beetle-author-runtime-lock.json"
            )
        ),
    )
    manifest = pinned_json(
        stage / "runtime-overlay-manifest.private.json",
        seal["source_pins"]["e431_owner_only_runtime_overlay_manifest_sha256"],
    )
    overlay = runtime_root / "import-overlay"
    runtime.private_root(overlay)
    seen = set()
    for p in overlay.rglob("*"):
        REQUIRE(
            not p.is_symlink(), "Isolated wheel overlay includes an unexpected link"
        )
        if p.is_file():
            name = p.relative_to(overlay).as_posix()
            REQUIRE(
                name in manifest and runtime.sha(p) == manifest[name],
                "Isolated wheel content changed",
            )
            seen.add(name)
    REQUIRE(
        seen == set(manifest)
        and len(seen) == seal["source_pins"]["e431_overlay_file_count"],
        "Exact isolated wheel overlay coverage changed",
    )
    return overlay


def setup_author(stage, runtime_root, seal):
    import torch
    import yaml

    report_dir = Path("outputs/mask-error-driven-loop-20261205")
    pins = seal["source_pins"]
    e431 = runtime.read_lock(
        report_dir / "e431-distilled-beetle-author-runtime-lock.json"
    )
    REQUIRE(
        runtime.sha(Path(runtime.__file__)) == pins["e431_runtime_worker_sha256"]
        and pins["e431_runtime_lock_sha256"] == runtime.LOCK_SHA,
        "Verified E431 runtime worker changed",
    )
    runtime.verify_platform(e431)
    overlay = verify_overlay(stage, runtime_root, seal)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HOME"] = str(stage / "unused-hf-cache")
    sys.path.insert(0, str(overlay))
    for row in e431["wheels"]:
        revision = importlib.metadata.distribution(row["project"])
        REQUIRE(
            revision.version == row["version"]
            and Path(revision.locate_file("")).resolve() == overlay.resolve(),
            "Verified isolated author runtime package changed",
        )
    runtime.author_namespace(runtime_root)
    from tiatoolbox.models.architecture.segformer import Segformer
    from tiatoolbox.models.architecture.segformer_hf import (
        is_smp_segformer_state_dict,
        remap_smp_segformer_state_dict,
    )

    config = yaml.safe_load(
        (
            runtime_root / "author-source/tiatoolbox/data/pretrained_model.yaml"
        ).read_bytes()
    )[runtime.MODEL_KEY]["architecture"]["kwargs"]
    control = e431["control"]
    REQUIRE(
        config["encoder_name"] == "mit_b5"
        and config["decoder_segmentation_channels"] == 768
        and config["in_channels"] == 3
        and config["classes"] == 5
        and list(config["class_dict"].values()) == control["discrete_channel_order"],
        "Verified author output ordering or graph changed",
    )
    torch.set_num_threads(control["threads"])
    torch.set_num_interop_threads(control["inter_op_threads"])
    torch.manual_seed(control["seed"])
    return (
        Segformer(**config).cpu().eval(),
        is_smp_segformer_state_dict,
        remap_smp_segformer_state_dict,
    )


def probability_receipt(model, rgb):
    import numpy as np
    import torch

    data = torch.from_numpy(model.preproc(rgb)[None])
    result = model.infer_batch(model, data, device="cpu")
    max_error = float(np.max(np.abs(result.sum(axis=-1, dtype=np.float64) - 1)))
    REQUIRE(
        result.shape == (1, 448, 448, 5)
        and result.dtype == np.float32
        and np.isfinite(result).all()
        and ((result >= 0) & (result <= 1)).all()
        and max_error < 1e-6,
        "Author synthetic output did not meet the five-channel probability contract",
    )
    return {
        "input_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "raw_output_sha256": hashlib.sha256(result.tobytes()).hexdigest(),
        "probabilities_nhwc": list(result.shape),
        "max_probability_sum_error": max_error,
    }


def learned(root, runtime_root, seal):
    import numpy as np
    import torch

    require_static = root / "checkpoint-static.json"
    REQUIRE(
        require_static.is_file()
        and not require_static.is_symlink()
        and stat.S_IMODE(require_static.stat().st_mode) == 0o600
        and json.loads(require_static.read_bytes()) == static_record(root),
        "A matching owner-only static receipt is required before restricted loading",
    )
    start = time.perf_counter()
    model, detector, remap = setup_author(root, runtime_root, seal)
    init = time.perf_counter() - start
    fixtures = {
        "e431_registered_synthetic": synthetic_rgb(),
        "seeded_random_rgb": np.random.default_rng(4322026).integers(
            0, 256, (448, 448, 3), dtype=np.uint8
        ),
    }
    untrained = {
        name: probability_receipt(model, rgb) for name, rgb in fixtures.items()
    }
    REQUIRE(
        untrained["e431_registered_synthetic"]["raw_output_sha256"]
        == seal["source_pins"]["e431_random_weight_primary_fixture_sha256"],
        "The E431 untrained author fixture did not reproduce",
    )
    reference = model.state_dict()
    REQUIRE(
        sum(p.numel() for p in model.parameters()) == 84_597_189
        and list(reference["model.decode_head.classifier.weight"].shape)
        == [5, 768, 1, 1]
        and list(reference["model.decode_head.classifier.bias"].shape) == [5],
        "The exact E431 five-output classifier has changed",
    )
    path = root / NAME
    before = identity(path, WEIGHT_BYTES, WEIGHT_SHA)
    torch.serialization.clear_safe_globals()
    start = time.perf_counter()
    loaded = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    state, nested, metadata_count = model_state(loaded)
    mapped = author_mapped_state(state, detector, remap)
    exact_schema(mapped, reference)
    expected_sha = tensor_digest(mapped)
    outcome = model.load_state_dict({"model": state} if nested else state, strict=True)
    REQUIRE(
        not outcome.missing_keys
        and not outcome.unexpected_keys
        and tensor_digest(model.state_dict()) == expected_sha,
        "Strict authored model weight load did not assign the exact expected bytes",
    )
    load_seconds = time.perf_counter() - start
    mapped_count, source_count = len(mapped), len(state)
    was_smp = detector(state)
    del loaded, state, mapped, reference
    verified = {}
    timings = {}
    for name, rgb in fixtures.items():
        started = time.perf_counter()
        first = probability_receipt(model, rgb)
        timings[name] = time.perf_counter() - started
        second = probability_receipt(model, rgb)
        REQUIRE(
            first == second
            and first["raw_output_sha256"] != untrained[name]["raw_output_sha256"],
            "Learned raw synthetic fixture failed exact replay or remained at initialization",
        )
        verified[name] = first
    after = path.stat(follow_symlinks=False)
    REQUIRE(
        before == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
        "Checkpoint changed during restricted learned verification",
    )
    return {
        "experiment": "E432",
        "mode": "learned_synthetic_only",
        "lock_sha256": LOCK_SHA,
        "worker_sha256": runtime.sha(Path(__file__)),
        "checkpoint_sha256": WEIGHT_SHA,
        "static_receipt_sha256": runtime.sha(require_static),
        "nested_author_model_dictionary": nested,
        "ignored_safely_decoded_training_metadata_entries": metadata_count,
        "author_smp_to_hf_state_mapping_used": was_smp,
        "source_tensor_count": source_count,
        "exact_mapped_tensor_count": mapped_count,
        "exact_loaded_tensor_bytes_sha256": expected_sha,
        "untrained_fixtures": untrained,
        "learned_fixtures": verified,
        "time_initialization_seconds": init,
        "time_restricted_load_and_strict_validation_seconds": load_seconds,
        "time_first_learned_forward_seconds": timings,
        "process_peak_rss_bytes": peak_rss_bytes(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("static", "learned"))
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.stage_root
    private_stage(root)
    seal = pinned_json(args.lock, LOCK_SHA)
    REQUIRE(
        args.out.parent == root,
        "Write these receipts only inside the reviewed private stage",
    )
    REQUIRE(
        args.out.name == "checkpoint-static.json"
        if args.step == "static"
        else args.runtime_root is not None,
        "Required local stage path or receipt is missing",
    )
    result = (
        static_record(root)
        if args.step == "static"
        else learned(root, args.runtime_root, seal)
    )
    runtime.output(args.out, result)


if __name__ == "__main__":
    os.umask(0o077)
    main()
