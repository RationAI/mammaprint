"""Render the pinned E151 original-training CM5 stage-and-pool Job."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts.ml.pool_e150_cluster_feature_cache import (
    PARTITION_LOCK_SHA,
    SOURCE_LOCK_SHA,
    checked_json,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    COMMON,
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


NAME = "mammaprint-e151-l2-cm5-cluster-features-20261205"
STAGE = "e151-l2-cm5-training-stage-pool"
OUTPUT = f"{OUTPUT_BASE}/20261205-e151-l2-cm5-cluster-features"
POOL = f"{OUTPUT_BASE}/20261204/l2/pooled.npz"
ROSTER = f"{OUTPUT_BASE}/20261204/report/roster.csv"
SCRATCH = f"/scratch/{STAGE}"
LAUNCHER = "scripts.ml.run_e151_training_stage_pool"
PACKAGE = (
    *COMMON,
    "scripts/ml/record_families.py",
    "scripts/ml/e147_cluster_feature_contract.py",
    "scripts/ml/pool_magnification_masks.py",
    "scripts/ml/pool_e105_l2_conditional_evidence.py",
    "scripts/ml/pool_e145_cluster_conditional.py",
    "scripts/ml/pool_e150_cluster_feature_cache.py",
    "scripts/ml/run_e151_training_stage_pool.py",
)


def render(source, partition):
    checked_json(source, SOURCE_LOCK_SHA)
    plan = checked_json(partition, PARTITION_LOCK_SHA)
    if (
        plan["scope"] != "train_only"
        or plan["n_train"] != 1428
        or len(plan["dictionary_names"]) != 15
    ):
        raise ValueError("Expected the sealed original training-only E147 partition")
    # Use the same compressed package format as E105, and include only the
    # filtered runtime import set plus the two deidentified lock files.
    relative_partition = str(partition.resolve().relative_to(ROOT))
    worker_config, package_sha = _package_payload(
        (*PACKAGE, relative_partition), source.read_text(encoding="utf-8")
    )
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for dependency in (*REQUIREMENTS, *POOL_REQUIREMENTS, "threadpoolctl==3.6.0"):
        worker.extend(("--with", dependency))
    worker.extend(
        (
            "python",
            "-m",
            LAUNCHER,
            "--source-lock",
            CONFIG_NAME,
            "--partition-lock",
            relative_partition,
            "--roster",
            ROSTER,
            "--reference-pool",
            POOL,
            "--scratch",
            SCRATCH,
            "--output",
            OUTPUT,
            "--threads",
            "4",
            "--batch-rows",
            "1024",
        )
    )
    settings = _cpu_settings("4", worker_config, mlflow=True)
    settings["OMP_NUM_THREADS"] = "1"
    settings["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
    settings["PYTHONHASHSEED"] = "20261205"
    annotations = {
        f"mammaprint.rationai.org/{name}": val
        for name, val in {
            "target-context": CONTEXT,
            "stage": STAGE,
            "output-root": OUTPUT,
            "source-payload-sha256": package_sha,
            "input-config-sha256": SOURCE_LOCK_SHA,
            "partition-lock-sha256": PARTITION_LOCK_SHA,
            "reference-roster-sha256": plan["roster_sha256"],
            "reference-pool-sha256": plan["reference_pool_sha256"],
        }.items()
    }
    limits = {"cpu": "4", "memory": "16Gi"}
    return _cpu_manifest(
        NAME,
        annotations,
        limits | {"ephemeral-storage": "140Gi"},
        settings,
        _worker_bootstrap(worker, package_sha, SCRATCH),
        None,
        STAGE,
        resource_limits=limits,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-lock", "partition-lock", "job-output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    job = render(args.source_lock, args.partition_lock)
    os.umask(0o077)
    with args.job_output.open("x", encoding="utf-8") as output:
        json.dump(job, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
