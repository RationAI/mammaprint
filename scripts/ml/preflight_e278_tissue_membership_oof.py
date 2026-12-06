"""Verify the exact E180 assay baseline and E184 transport on local training inputs."""

import argparse
import base64
import hashlib
import os
import stat
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import e147_cluster_feature_contract as contract
from scripts.ml import fit_e147_cluster_conditional_ridge as attestation
from scripts.ml import fit_e180_tissue_membership_oof as fit
from scripts.ml import pool_e184_tissue_membership_transport as transport
from scripts.ml.fit_magnification_mask_screen import validation_metrics
from scripts.ml.run_e251_cluster_fit import TARGET_SHA


E184_JOB_SHA = "43d20789d68d549f50c86afe9b9bf6e88c1a757f877e0d8ab00e93fe7d98d76f"
E184_PACKET_SHA = "0e55d63d1118a1b48f85a97dfe79d7fa63d00a187cd1455d7e8078feb6e49098"
E180_MEMBERSHIP_SHA = "7cc8a26d2711bb336caa1b1fe8eb5855dfb725d8b201d5b2391cf44acba43f2b"
E180_ORIGINAL_JOB_SHA = (
    "68d1656b151862592b398acaff501dd23e68dc584aa61a67a68934d112557e01"
)
E184_NAME = "mammaprint-e184-l2-tissue-membership-20261206"
ENV_PREFIX = "MAMMAPRINT_E184_MEMBERSHIP_"
METRICS = ("val_auroc", "val_index_mae", "val_balanced_accuracy")


def owner_file(path):
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o600
    ):
        raise ValueError("A protected local input must be owner-only mode 0600")


def verify_transport(job_path, mounted_packet, data):
    owner_file(job_path)
    job = fit.checked_json(job_path, E184_JOB_SHA)
    if job["metadata"]["name"] != E184_NAME:
        raise ValueError("The exact reviewed E184 identity differs")
    environment = job["spec"]["template"]["spec"]["containers"][0]["env"]
    pieces = {
        row["name"]: row["value"]
        for row in environment
        if row["name"].startswith(ENV_PREFIX)
    }
    keys = [f"{ENV_PREFIX}{index:02}" for index in range(13)]
    if sorted(pieces) != keys:
        raise ValueError("The reviewed E184 environment packet is incomplete")
    blob = base64.b64decode("".join(pieces[key] for key in keys), validate=True)
    compact = transport.unpack(blob, data, E180_MEMBERSHIP_SHA, E184_PACKET_SHA)
    for field in ("original_counts", "retained_counts", "coordinate_sha256", "offsets"):
        if not np.array_equal(compact[field], mounted_packet[field]):
            raise ValueError("Compact and mounted packets differ in their saved ABI")
    if not np.array_equal(compact["packed"][0], mounted_packet["packed"][0]):
        raise ValueError("The compact strict membership vector differs")
    for index, (lo, hi) in enumerate(pairwise(mounted_packet["offsets"])):
        if (
            hashlib.sha256(mounted_packet["packed"][:, lo:hi].tobytes()).digest()
            != compact["all_memberships_sha256"][index].tobytes()
        ):
            raise ValueError("Compact and mounted four-arm membership digests differ")
    return {
        "job_manifest_sha256": E184_JOB_SHA,
        "compressed_membership_sha256": E184_PACKET_SHA,
        "compressed_membership_bytes": len(blob),
        "bound_bags": len(data.slide_ids),
    }


def run(args):
    design = fit.checked_json(args.lock, fit.LOCK_SHA)
    original_config = fit.checked_json(args.e178_lock, fit.E178_LOCK_SHA)
    plan = fit.checked_json(args.partition_lock, fit.PARTITION_LOCK_SHA)
    fit.checked_json(args.original_job, E180_ORIGINAL_JOB_SHA)
    if (
        design["pins"]["partition_lock_sha256"] != fit.PARTITION_LOCK_SHA
        or design["pins"]["e178_original_tissue_and_training_lock_sha256"]
        != fit.E178_LOCK_SHA
        or design["fit"]["bootstrap_draws"] != 2000
    ):
        raise ValueError("The original fixed E180 analysis protocol differs")

    original = fit.pool_prefix(
        args, original_config, fit.original_roster(args, original_config), features=True
    )
    independently_read, _ = contract.read_training(args.roster, args.pool)
    compiled_plan = contract.lock_contents(
        independently_read, contract.compile_partitions(independently_read)
    )
    if (
        any(
            not np.array_equal(original[key], verified)
            for key, verified in (
                ("slide_ids", independently_read.slide_ids),
                ("folds", independently_read.folds),
                ("families", independently_read.families),
                ("counts", independently_read.counts),
                ("features", independently_read.mean),
            )
        )
        or compiled_plan != plan
    ):
        raise ValueError("Both original training readers must reproduce the fixed lock")
    cache_key = SimpleNamespace(
        slide_ids=original["slide_ids"], counts=original["counts"]
    )
    owner_file(args.membership / "manifest.json")
    owner_file(args.membership / "membership.npz")
    membership = fit.load_packet(args.membership, E180_MEMBERSHIP_SHA, cache_key)
    job = verify_transport(args.compact_job, membership, cache_key)

    target, baseline, _, _, published = fit.load_assay_input(
        args, original_config, original
    )
    owner_file(args.training_targets)
    label_slice = attestation.read_training_target_slice(
        args.training_targets, TARGET_SHA, independently_read
    )
    if not np.array_equal(label_slice.view(np.uint64), target.view(np.uint64)):
        raise ValueError(
            "Portable targets differ from the original E130 training values"
        )

    with threadpool_limits(limits=2, user_api="blas"):
        predictions, folds = fit.grouped_heads(
            original["features"][None],
            target,
            original["folds"],
            original["families"],
            plan,
            arms=(fit.ARMS[0],),
        )
    gap = attestation.check_rowwise(predictions[0], baseline)
    portable = attestation.verify_attestation(
        args.e130_attestation, compiled_plan, predictions[0]
    )
    metrics = validation_metrics(target, predictions[0])
    max_metric_gap = max(
        abs(metrics[metric] - published["metrics"]["baseline"][metric])
        for metric in METRICS
    )
    if max_metric_gap > 1e-14:
        raise ValueError(
            "Fixed reference metrics did not replay on the original fold scores"
        )
    return {
        "experiment": "E278",
        "scope": "actual_original_training_oof_untouched_mean_preflight",
        "training_slides": len(target),
        "normalized_families": len(set(original["families"])),
        "original_training_tiles": int(original["counts"].sum()),
        "retained_tiles_in_each_sealed_membership_arm": int(
            membership["retained_counts"].sum()
        ),
        "analysis_lock_sha256": fit.LOCK_SHA,
        "original_conditional_job_sha256": E180_ORIGINAL_JOB_SHA,
        "mounted_membership_manifest_sha256": E180_MEMBERSHIP_SHA,
        "partition_lock_sha256": fit.PARTITION_LOCK_SHA,
        "training_target_slice_sha256": TARGET_SHA,
        "compact_packet_abi": job,
        "untouched_CM5_grouped_fits": len(folds),
        "folds": folds,
        "original_E130_max_absolute_difference": gap,
        "maximum_recorded_metric_gap": max_metric_gap,
        "portable_parity": portable,
        "original_training_oof_metrics": {key: metrics[key] for key in METRICS},
        "candidate_arms_fitted": 0,
        "restricted_candidate_pooled_input_verified": False,
        "real_parquet_mask_or_image_payloads_opened": 0,
        "network_requests": 0,
        "cluster_mutations": 0,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e178-lock",
        "partition-lock",
        "original-job",
        "compact-job",
        "membership",
        "roster",
        "pool",
        "e130",
        "training-targets",
        "e130-attestation",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    fit.save_json(args.output, run(args))
    print(fit.file_digest(args.output))


if __name__ == "__main__":
    main()
