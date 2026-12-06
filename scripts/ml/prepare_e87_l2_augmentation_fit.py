"""Verify the fixed published E87 pool bundle and create a local ridge config."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
from pathlib import Path

from scripts.ml.render_e87_l2_augmentation_pool_job import CONFIG, PROJECT_ROOT


VIEWS = ("rotation", "stain", "stain-rotation")
CLEAN_NPZ = "clean/clean.npz"
CLEAN_RECEIPT = "clean/manifest.json"
AUGMENTED_RECEIPT = "augmentations/manifest.json"
AUGMENTED_NPZS = {view: f"augmentations/{view}.npz" for view in VIEWS}
FILES = {CLEAN_NPZ, CLEAN_RECEIPT, AUGMENTED_RECEIPT, *AUGMENTED_NPZS.values()}
POOL_WORKER_SHA256 = "88ce78011c0d025b6ec4602e4af4033f6bdeb59e1799e6bf0a91a25cad807f69"
SHA256 = re.compile("[0-9a-f]{64}")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_path(path: Path, *, private: bool, directory: bool = False) -> None:
    mode = path.lstat().st_mode
    correct_type = stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)
    require(
        correct_type and path.resolve(strict=True) == path,
        f"Unexpected path type: {path.name}",
    )
    require(not private or mode & 0o077 == 0, f"Expected owner-only path: {path.name}")


def load_receipt(path: Path, expected_digest: str) -> dict:
    verify_path(path, private=True)
    content = path.read_bytes()
    require(
        hashlib.sha256(content).hexdigest() == expected_digest,
        "Pool receipt hash mismatch",
    )
    report = json.loads(content)
    require(isinstance(report, dict), "Pool receipt must be a JSON object")
    return report


def file_pin(path: Path, expected_digest: str, *, private: bool = True) -> dict:
    verify_path(path, private=private)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(digest == expected_digest, f"Fit input hash mismatch: {path.name}")
    return {"path": str(path), "sha256": digest}


def require_fields(report: dict, expected: dict, label: str) -> None:
    for key, value in expected.items():
        require(report.get(key) == value, f"{label} does not match fixed field {key}")


def build_config(
    project_root: Path, bundle_digest: str, *, scope: dict = CONFIG
) -> dict:
    require(
        SHA256.fullmatch(bundle_digest) is not None,
        "Supply the published bundle manifest SHA-256",
    )
    root = project_root.resolve(strict=True)
    bundle = root / "magnification-mask-screen" / Path(scope["output"]).name
    verify_path(bundle, private=True, directory=True)
    report = load_receipt(bundle / "manifest.json", bundle_digest)
    shared = {
        "experiment": "E87",
        "e84_receipt_sha256": scope["e84_receipt"]["sha256"],
        "roster_sha256": scope["reference_roster"]["sha256"],
        "encoder_parity": "unresolved",
        "test_inputs": [],
    }
    require_fields(
        report,
        {
            **shared,
            "stage": "verified_development_pools",
            "slides": scope["expected_slides"],
            "clean_tile_counts": scope["expected_tiles"],
            "source_parquet_bytes": scope["source_parquet_bytes"],
            "clean_and_augmented_train_counts_match": True,
        },
        "E87 bundle",
    )
    checksums = report["files"]
    require(
        isinstance(checksums, dict)
        and checksums.keys() == FILES
        and all(isinstance(s, str) and SHA256.fullmatch(s) for s in checksums.values()),
        "E87 bundle has an unexpected file list or hash",
    )
    for directory in ("clean", "augmentations"):
        verify_path(bundle / directory, private=True, directory=True)
    clean = load_receipt(bundle / CLEAN_RECEIPT, checksums[CLEAN_RECEIPT])
    augmented = load_receipt(bundle / AUGMENTED_RECEIPT, checksums[AUGMENTED_RECEIPT])
    nested = {**shared, "worker_sha256": POOL_WORKER_SHA256}
    require_fields(
        clean,
        {
            **nested,
            "stage": "clean",
            "slides": scope["expected_slides"],
            "tile_counts": scope["expected_tiles"],
            "source_sha256": scope["clean_pool"]["sha256"],
            "output_file": Path(CLEAN_NPZ).name,
            "sha256": checksums[CLEAN_NPZ],
        },
        "Clean pool receipt",
    )
    require_fields(augmented, {**nested, "stage": "augment"}, "Augmented pool receipt")
    require(
        augmented["views"].keys() == AUGMENTED_NPZS.keys(),
        "Unexpected augmentation views",
    )
    for view, path in AUGMENTED_NPZS.items():
        require_fields(
            augmented["views"][view],
            {
                "slides": scope["expected_slides"]["train"],
                "tiles": scope["expected_tiles"]["train"],
                "source_parquet_bytes": scope["source_parquet_bytes"][view],
                "all_parquet_content_hashes_verified": True,
                "output_file": Path(path).name,
                "sha256": checksums[path],
            },
            f"{view} pool receipt",
        )
    roster = scope["reference_roster"]
    roster_relative = Path(roster["path"]).relative_to(PROJECT_ROOT)
    return {
        "expected_slides": scope["expected_slides"],
        "reference_roster": file_pin(
            root / roster_relative, roster["sha256"], private=False
        ),
        "clean": file_pin(bundle / CLEAN_NPZ, checksums[CLEAN_NPZ]),
        "augmented": {
            view: file_pin(bundle / path, checksums[path])
            for view, path in AUGMENTED_NPZS.items()
        },
        "pool_bundle_manifest_sha256": bundle_digest,
    }


def write_config(path: Path, config: dict) -> None:
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
    ) as stream:
        stream.write(json.dumps(config, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--bundle-manifest-sha256", required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    args = parser.parse_args()
    config = build_config(args.project_root, args.bundle_manifest_sha256)
    write_config(args.output_config, config)


if __name__ == "__main__":
    main()
