"""Publish the protected E150 training feature cache without fitting an assay."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from preprocessing.slide_statistics import file_digest
from scripts.ml.pool_e150_cluster_feature_cache import (
    PARTITION_LOCK_SHA,
    SOURCE_LOCK_SHA,
    checked_json,
    publish_lock,
    save_json,
)


DIGEST = re.compile(r"[0-9a-f]{64}")
SAFE_OBJECT_ERROR = re.compile(rb"Staging failed at training ordinal [0-9]+")


def run_worker(mode, options, scratch):
    """Keep downstream details out of pod output even when a transport fails."""
    with TemporaryFile(dir=scratch) as diagnostics:
        process = subprocess.run(
            (
                sys.executable,
                "-m",
                "scripts.ml.pool_e150_cluster_feature_cache",
                mode,
                *options,
            ),
            stdout=subprocess.PIPE,
            stderr=diagnostics,
            check=False,
        )
        if process.returncode:
            diagnostics.seek(0)
            last_error = diagnostics.read(512 * 1024)
            safe = SAFE_OBJECT_ERROR.findall(last_error)
            detail = f" ({safe[-1].decode()})" if safe else ""
            raise RuntimeError(
                f"E150 {mode} exited with status {process.returncode}{detail}"
            )
    reported = process.stdout.decode("ascii").strip()
    if DIGEST.fullmatch(reported) is None:
        raise ValueError(f"E150 {mode} did not emit exactly one manifest digest")
    return reported


def run(args):
    partition = checked_json(args.partition_lock, PARTITION_LOCK_SHA)
    checked_json(args.source_lock, SOURCE_LOCK_SHA)
    root = args.output
    if not args.scratch.is_dir() or args.scratch.is_symlink():
        raise ValueError("An existing protected worker scratch directory is required")
    base = (
        "--source-lock",
        str(args.source_lock),
        "--roster",
        str(args.roster),
        "--reference-pool",
        str(args.reference_pool),
        "--partition-lock",
        str(args.partition_lock),
        "--threads",
        str(args.threads),
        "--batch-rows",
        str(args.batch_rows),
    )
    with (
        publish_lock(root),
        TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as temp,
    ):
        dest = Path(temp) / "ready"
        dest.mkdir(mode=0o700)
        features = dest / "features"
        with TemporaryDirectory(prefix="stage-pool-", dir=args.scratch) as scratch:
            staging = Path(scratch) / "source"
            stage_sha = run_worker("stage", (*base, "--output", str(staging)), scratch)
            stage = checked_json(staging / "manifest.json", stage_sha)
            feature_sha = run_worker(
                "pool",
                (
                    *base,
                    "--stage",
                    str(staging),
                    "--stage-manifest-sha256",
                    stage_sha,
                    "--output",
                    str(features),
                ),
                scratch,
            )
            result = checked_json(features / "manifest.json", feature_sha)
            if (
                stage.get("scope") != "train_only"
                or stage.get("partition_lock_sha256") != PARTITION_LOCK_SHA
                or stage.get("source_lock_sha256") != SOURCE_LOCK_SHA
                or stage.get("n_train") != partition["n_train"]
                or stage.get("tiles") != partition["tiles"]
                or result.get("scope") != "train_only"
                or result.get("source_stage_manifest_sha256") != stage_sha
                or result.get("partition_lock_sha256") != PARTITION_LOCK_SHA
                or result.get("dictionary_names") != partition["dictionary_names"]
            ):
                raise ValueError(
                    "Refusing to publish a stage and feature cache with different scopes"
                )
            # Retain exact stage evidence, but release all source Parquets with their
            # job-local scratch directory. The receipt contains numeric ordinals.
            (dest / "training-stage-manifest.json").write_bytes(
                (staging / "manifest.json").read_bytes()
            )
        receipt = {
            "experiment": "E151",
            "status": "training_cluster_features_ready",
            "scope": "train_only",
            "training_rows": partition["n_train"],
            "training_tiles": partition["tiles"],
            "feature_dictionaries": len(partition["dictionary_names"]),
            "source_lock_sha256": SOURCE_LOCK_SHA,
            "partition_lock_sha256": PARTITION_LOCK_SHA,
            "source_stage_manifest": "training-stage-manifest.json",
            "source_stage_manifest_sha256": stage_sha,
            "feature_manifest": "features/manifest.json",
            "feature_manifest_sha256": feature_sha,
            "compressed_source_stage_bytes": stage["source"][
                "compressed_admitted_bytes"
            ],
            "job_local_parquets_released": True,
            "assay_fit_run": False,
        }
        receipt_file = dest / "manifest.json"
        save_json(receipt_file, receipt)
        digest = file_digest(receipt_file)
        dest.rename(root)
    print(
        json.dumps(
            {"status": receipt["status"], "manifest_sha256": digest}, sort_keys=True
        )
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source-lock",
        "roster",
        "reference-pool",
        "partition-lock",
        "scratch",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-rows", type=int, default=1024)
    args = parser.parse_args()
    if min(args.threads, args.batch_rows) <= 0:
        parser.error("threads and batch-rows must be positive")
    run(args)


if __name__ == "__main__":
    main()
