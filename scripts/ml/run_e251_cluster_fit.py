"""Verify protected E151 outputs and launch the original E147 grouped training fit."""

import argparse
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocessing.slide_statistics import file_digest
from scripts.ml.e147_cluster_feature_contract import (
    CACHE_SHA,
    ROSTER_SHA,
    TRAIN,
    TRAIN_TILES,
    check_feature_manifest,
    read_training,
)
from scripts.ml.fit_e147_cluster_conditional_ridge import (
    E153_ATTESTATION_SHA,
    training_targets,
    write_json,
)


SOURCE_SHA = "bcf0584a74e755b92889b667441c2664e9c99eeae106f1b20fda5bdfbc2be11f"
PARTITION_SHA = "dc2926442903a611d3b6a7830bd6dc6276222964a0f2efb95fadafc4990612e3"
TARGET_SHA = "23dbb66c51af9acc84bb934fb3474958cf3b6bfe251fedaaf7b0b24dad2a7d88"
SHA256 = re.compile(r"[0-9a-f]{64}")
DICTIONARY_COUNT = 15
LABEL_NAME = "training-targets.private.npy"
FEATURE_MANIFEST = "features/manifest.json"
STAGE_MANIFEST = "training-stage-manifest.json"
RESULT_NAME = "fit.json"
STAGE_FIELDS = {
    "experiment": "E151",
    "status": "training_cluster_features_ready",
    "scope": "train_only",
    "training_rows": TRAIN,
    "training_tiles": TRAIN_TILES,
    "feature_dictionaries": DICTIONARY_COUNT,
    "source_lock_sha256": SOURCE_SHA,
    "partition_lock_sha256": PARTITION_SHA,
    "source_stage_manifest": STAGE_MANIFEST,
    "feature_manifest": FEATURE_MANIFEST,
    "job_local_parquets_released": True,
    "assay_fit_run": False,
}
PREFLIGHT_FIELDS = {
    "experiment": "E251",
    "status": "protected_training_fit_inputs_verified",
    "scope": "training_grouped_oof_only",
    "training_rows": TRAIN,
    "feature_dictionaries": DICTIONARY_COUNT,
    "original_roster_sha256": ROSTER_SHA,
    "original_pool_sha256": CACHE_SHA,
    "target_slice_sha256": TARGET_SHA,
    "partition_lock_sha256": PARTITION_SHA,
    "attestation_sha256": E153_ATTESTATION_SHA,
    "fit_started": False,
}


def record_matches(record, fields):
    return isinstance(record, dict) and all(
        type(record.get(key)) is type(value) and record[key] == value
        for key, value in fields.items()
    )


def is_digest(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def owner_only(path, *, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    expected_mode = 0o700 if directory else 0o600
    if (
        not kind(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != expected_mode
    ):
        raise ValueError(f"{path.name} must be an owner-only regular artifact")


def digest_file(path, expected):
    if (
        not is_digest(expected)
        or not stat.S_ISREG(path.lstat().st_mode)
        or file_digest(path) != expected
    ):
        raise ValueError(f"Sealed {path.name} failed its byte check")
    return path


def checked_receipt(path):
    receipt = json.loads(path.read_bytes())
    digests = ("e151_completion_sha256", "feature_manifest_sha256")
    if (
        not record_matches(receipt, PREFLIGHT_FIELDS)
        or set(receipt) != {*PREFLIGHT_FIELDS, *digests}
        or not all(is_digest(receipt[key]) for key in digests)
    ):
        raise ValueError("An exact protected E251 preflight receipt is required")
    return receipt


def prepare_labels(args):
    """Derive only the fitted training labels from the certified local mapping."""
    data, roster = read_training(args.roster, args.pool)
    target = training_targets(args.mapping, roster, data)
    owner_only(args.labels_dir, directory=True)
    with TemporaryDirectory(prefix=".e251-labels-", dir=args.labels_dir) as work:
        draft = Path(work) / LABEL_NAME
        with draft.open("xb") as stream:
            np.lib.format.write_array(
                stream,
                target.astype("<f8", copy=False),
                version=(1, 0),
                allow_pickle=False,
            )
        digest_file(draft, TARGET_SHA)
        os.link(draft, args.labels_dir / LABEL_NAME)


def verify_stage(cache, completion_sha, lock):
    owner_only(cache, directory=True)
    owner_only(cache / "features", directory=True)
    completion = digest_file(cache / "manifest.json", completion_sha)
    receipt = json.loads(completion.read_bytes())
    if not record_matches(receipt, STAGE_FIELDS):
        raise ValueError("E151 did not publish the exact training-only cache")
    stage_path = digest_file(
        cache / STAGE_MANIFEST, receipt.get("source_stage_manifest_sha256")
    )
    stage = json.loads(stage_path.read_bytes())
    stage_fields = {
        "status": "complete",
        "scope": "train_only",
        "source_lock_sha256": SOURCE_SHA,
        "partition_lock_sha256": PARTITION_SHA,
        "roster_sha256": ROSTER_SHA,
        "reference_pool_sha256": CACHE_SHA,
        "n_train": TRAIN,
        "tiles": TRAIN_TILES,
        "canonical_slide_order_sha256": lock["canonical_slide_order_sha256"],
    }
    source = stage.get("source") if isinstance(stage, dict) else None
    compressed_bytes = receipt.get("compressed_source_stage_bytes")
    if (
        not record_matches(stage, stage_fields)
        or type(compressed_bytes) is not int
        or not 0 < compressed_bytes <= 118_022_738_001
        or not record_matches(
            source,
            {"compressed_admitted_bytes": compressed_bytes, "admitted_slides": TRAIN},
        )
        or not is_digest(source.get("admitted_inventory_sha256"))
    ):
        raise ValueError("The E151 training membership or source differs")
    manifest_path = cache / FEATURE_MANIFEST
    manifest_sha = receipt.get("feature_manifest_sha256")
    digest_file(manifest_path, manifest_sha)
    feature = check_feature_manifest(manifest_path, manifest_sha, lock, PARTITION_SHA)
    if not record_matches(
        feature,
        {
            "source_stage_manifest_sha256": receipt["source_stage_manifest_sha256"],
            "source_lock_sha256": SOURCE_SHA,
            "admitted_inventory_sha256": source["admitted_inventory_sha256"],
        },
    ):
        raise ValueError("The E151 feature and source manifests disagree")
    for item in feature["dictionaries"].values():
        path = manifest_path.parent / item["file"]
        owner_only(path)
        digest_file(path, item["sha256"])
    return manifest_sha


def preflight(args, completion_sha):
    owner_only(args.labels_dir, directory=True)
    label = args.labels_dir / LABEL_NAME
    owner_only(label)
    digest_file(label, TARGET_SHA)
    digest_file(args.roster, ROSTER_SHA)
    digest_file(args.pool, CACHE_SHA)
    lock = json.loads(digest_file(args.partition_lock, PARTITION_SHA).read_bytes())
    digest_file(args.attestation, E153_ATTESTATION_SHA)
    owner_only(args.output, directory=True)
    result = args.output / RESULT_NAME
    if result.exists() or result.is_symlink():
        raise ValueError("The protected destination already contains a result")
    feature_sha = verify_stage(args.cache, completion_sha, lock)
    return PREFLIGHT_FIELDS | {
        "e151_completion_sha256": completion_sha,
        "feature_manifest_sha256": feature_sha,
    }


def run_fit(args):
    receipt = checked_receipt(args.preflight)
    if preflight(args, receipt["e151_completion_sha256"]) != receipt:
        raise ValueError("Mounted fit inputs differ from the reviewed preflight")
    with TemporaryDirectory(prefix=".e251-fit-", dir=args.output) as work:
        draft = Path(work) / RESULT_NAME
        subprocess.run(
            (
                sys.executable,
                "-m",
                "scripts.ml.fit_e147_cluster_conditional_ridge",
                "fit",
                "--roster",
                str(args.roster),
                "--pool",
                str(args.pool),
                "--training-targets",
                str(args.labels_dir / LABEL_NAME),
                "--training-targets-sha256",
                TARGET_SHA,
                "--e130-attestation",
                str(args.attestation),
                "--partition-lock",
                str(args.partition_lock),
                "--feature-manifest",
                str(args.cache / FEATURE_MANIFEST),
                "--feature-manifest-sha256",
                receipt["feature_manifest_sha256"],
                "--threads",
                "4",
                "--output",
                str(draft),
            ),
            check=True,
        )
        result = json.loads(draft.read_bytes())
        if not record_matches(
            result,
            {
                "scope": "training_grouped_oof_only",
                "cluster_fit_ran": True,
                "training_slides": TRAIN,
                "partition_lock_sha256": PARTITION_SHA,
                "feature_manifest_sha256": receipt["feature_manifest_sha256"],
            },
        ) or not record_matches(
            result.get("reference"),
            {"e153_attestation_sha256": E153_ATTESTATION_SHA},
        ):
            raise ValueError("Fit receipt differs from the reviewed E147 scope")
        # A competing or earlier completed fit must never be replaced.
        os.link(draft, args.output / RESULT_NAME)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-labels")
    pre = commands.add_parser("preflight")
    fit = commands.add_parser("fit")
    for cmd in (prepare, pre, fit):
        for name in ("roster", "pool", "labels-dir"):
            cmd.add_argument(f"--{name}", type=Path, required=True)
    for cmd in (pre, fit):
        for name in ("cache", "attestation", "partition-lock", "output"):
            cmd.add_argument(f"--{name}", type=Path, required=True)
    prepare.add_argument("--mapping", type=Path, required=True)
    pre.add_argument("--e151-receipt-sha256", required=True)
    pre.add_argument("--receipt-output", type=Path, required=True)
    fit.add_argument("--preflight", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare-labels":
        prepare_labels(args)
    elif args.command == "preflight":
        write_json(args.receipt_output, preflight(args, args.e151_receipt_sha256))
    else:
        run_fit(args)


if __name__ == "__main__":
    main()
