"""Publish the clean and three E87 training-view pools as one verified bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.pool_e87_l2_augmentation import VIEW_NAMES, require, run


def run_bundle(config: dict) -> None:
    output = Path(config["output"])
    require(
        not output.exists() and not output.is_symlink() and output.parent.is_dir(),
        "Use a new private E87 output directory under the mounted parent",
    )
    receipt = config["e84_receipt"]
    roster = config["reference_roster"]
    e84_path = Path(receipt["path"])
    roster_path = Path(roster["path"])
    require(file_digest(e84_path) == receipt["sha256"], "E84 receipt hash mismatch")
    require(file_digest(roster_path) == roster["sha256"], "Frozen roster hash mismatch")
    common = {
        "e84_receipt": e84_path,
        "e84_sha256": receipt["sha256"],
        "roster": roster_path,
    }
    with TemporaryDirectory(prefix=".e87-bundle-", dir=output.parent) as temp:
        stage = Path(temp) / "verified"
        stage.mkdir(mode=0o700)
        run(
            argparse.Namespace(
                **common,
                mode="clean",
                source=Path(config["clean_pool"]["path"]),
                source_sha256=config["clean_pool"]["sha256"],
                output=stage / "clean",
            )
        )
        run(
            argparse.Namespace(
                **common,
                mode="augment",
                view="all",
                project_root=Path(config["project_root"]),
                output=stage / "augmentations",
            )
        )
        clean_receipt = stage / "clean/manifest.json"
        augmented_receipt = stage / "augmentations/manifest.json"
        clean = json.loads(clean_receipt.read_bytes())
        augmented = json.loads(augmented_receipt.read_bytes())
        require(
            clean["slides"] == config["expected_slides"]
            and clean["tile_counts"] == config["expected_tiles"]
            and set(augmented["views"]) == set(VIEW_NAMES)
            and clean["test_inputs"] == augmented["test_inputs"] == [],
            "Output bundle differs from the frozen development scope",
        )
        clean_path = stage / "clean/clean.npz"
        require(file_digest(clean_path) == clean["sha256"], "Clean pool hash mismatch")
        with np.load(clean_path, allow_pickle=False) as arrays:
            train_ids, train_counts = arrays["train_slide_ids"], arrays["train_counts"]
        for view in VIEW_NAMES:
            details = augmented["views"][view]
            path = stage / "augmentations" / f"{view}.npz"
            require(
                details["all_parquet_content_hashes_verified"]
                and details["slides"] == len(train_ids)
                and details["tiles"] == config["expected_tiles"]["train"]
                and details["source_parquet_bytes"]
                == config["source_parquet_bytes"][view]
                and file_digest(path) == details["sha256"],
                f"Invalid E87 pool receipt for {view}",
            )
            with np.load(path, allow_pickle=False) as arrays:
                require(
                    np.array_equal(arrays["slide_ids"], train_ids)
                    and np.array_equal(arrays["counts"], train_counts),
                    f"Clean and augmented per-slide tile counts differ for {view}",
                )
        manifest_path = stage / "manifest.json"
        write_json(
            manifest_path,
            {
                "experiment": "E87",
                "stage": "verified_development_pools",
                "e84_receipt_sha256": receipt["sha256"],
                "roster_sha256": roster["sha256"],
                "slides": config["expected_slides"],
                "clean_tile_counts": config["expected_tiles"],
                "source_parquet_bytes": config["source_parquet_bytes"],
                "clean_and_augmented_train_counts_match": True,
                "encoder_parity": "unresolved",
                "test_inputs": [],
                "files": {
                    "clean/manifest.json": file_digest(clean_receipt),
                    "clean/clean.npz": clean["sha256"],
                    "augmentations/manifest.json": file_digest(augmented_receipt),
                    **{
                        f"augmentations/{view}.npz": augmented["views"][view]["sha256"]
                        for view in VIEW_NAMES
                    },
                },
            },
        )
        manifest_path.chmod(0o600)
        require(
            not output.exists() and not output.is_symlink(),
            "Output appeared during E87 bundle verification",
        )
        stage.rename(output)
    print(
        f"E87 bundle verified: manifest SHA256 {file_digest(output / 'manifest.json')}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    run_bundle(json.loads(args.config.read_bytes()))


if __name__ == "__main__":
    main()
