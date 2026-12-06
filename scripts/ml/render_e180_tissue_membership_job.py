"""Render the offline-reviewed E180 pool-only Job from the actual local packet."""

import argparse
import json
import os
from pathlib import Path

from scripts.ml.e147_cluster_feature_contract import read_training
from scripts.ml.e180_tissue_membership_contract import LOCK_SHA
from scripts.ml.pool_e150_cluster_feature_cache import (
    PARTITION_LOCK_SHA,
    SOURCE_LOCK_SHA,
    checked_json,
)
from scripts.ml.pool_e180_tissue_membership import load_packet
from scripts.ml.render_e151_training_stage_pool_job import PACKAGE, POOL, ROSTER
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    OUTPUT_BASE,
    POOL_REQUIREMENTS,
    REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


NAME = "mammaprint-e180-l2-tissue-membership-20261206"
STAGE = "e180-l2-tissue-membership"
SCRATCH = f"/scratch/{STAGE}"
MOUNTED_PACKET = f"{OUTPUT_BASE}/20261206-e180-input/membership"
OUTPUT = f"{OUTPUT_BASE}/20261206-e180-l2-tissue-membership-means"


def render(args):
    checked_json(args.source_lock, SOURCE_LOCK_SHA)
    checked_json(args.lock, LOCK_SHA)
    plan = checked_json(args.partition_lock, PARTITION_LOCK_SHA)
    local, _ = read_training(args.roster, args.reference_pool)
    plan_scope = plan["scope"], plan["n_train"], plan["tiles"]
    if plan_scope != ("train_only", 1428, 11436024):
        raise ValueError("Original E180 training partition changed")
    load_packet(args.membership, args.membership_sha256, local)
    relative_plan = str(args.partition_lock.resolve().relative_to(ROOT))
    relative_lock = str(args.lock.resolve().relative_to(ROOT))
    payload, payload_sha = _package_payload(
        (
            *PACKAGE[:-1],
            "scripts/ml/e180_tissue_membership_contract.py",
            "scripts/ml/pool_e180_tissue_membership.py",
            relative_plan,
            relative_lock,
        ),
        args.source_lock.read_text(encoding="utf-8"),
    )
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for dependency in (*REQUIREMENTS, *POOL_REQUIREMENTS, "threadpoolctl==3.6.0"):
        worker.extend(("--with", dependency))
    worker.extend(
        (
            "python",
            "-m",
            "scripts.ml.pool_e180_tissue_membership",
            "--lock",
            relative_lock,
            "--source-lock",
            CONFIG_NAME,
            "--partition-lock",
            relative_plan,
            "--roster",
            ROSTER,
            "--reference-pool",
            POOL,
            "--membership",
            MOUNTED_PACKET,
            "--membership-sha256",
            args.membership_sha256,
            "--scratch",
            SCRATCH,
            "--output",
            OUTPUT,
        )
    )
    settings = _cpu_settings("1", payload, mlflow=True)
    settings["PYTHONHASHSEED"] = "20261208"
    annotations = {
        f"mammaprint.rationai.org/{name}": val
        for name, val in {
            "target-context": CONTEXT,
            "stage": STAGE,
            "output-root": OUTPUT,
            "source-payload-sha256": payload_sha,
            "analysis-lock-sha256": LOCK_SHA,
            "input-config-sha256": SOURCE_LOCK_SHA,
            "partition-lock-sha256": PARTITION_LOCK_SHA,
            "membership-manifest-sha256": args.membership_sha256,
        }.items()
    }
    limits = {"cpu": "4", "memory": "8Gi"}
    return _cpu_manifest(
        NAME,
        annotations,
        limits | {"ephemeral-storage": "10Gi"},
        settings,
        _worker_bootstrap(worker, payload_sha, SCRATCH),
        None,
        STAGE,
        resource_limits=limits,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "source-lock",
        "partition-lock",
        "membership",
        "roster",
        "reference-pool",
        "job-output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--membership-sha256", required=True)
    args = parser.parse_args()
    job = render(args)
    os.umask(0o077)
    with args.job_output.open("x", encoding="utf-8") as destination:
        json.dump(job, destination, indent=2)
        destination.write("\n")


if __name__ == "__main__":
    main()
