"""Render the train-only H-optimus-1 dictionary and feature cache Job."""

import argparse
import json
from pathlib import Path

from preprocessing.slide_statistics import file_digest
from scripts.ml.pool_e508_h1_cluster_features import load_training, partition_contents
from scripts.ml.render_e151_training_stage_pool_job import PACKAGE
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES, PROJECT
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


NAME = "mammaprint-e508-l1-h1-cm5-cluster-features-20261206"
OUTPUT_NAME = "20261206-e508-l1-h1-cm5-cluster-features"
ENTRY = "scripts.ml.pool_e508_h1_cluster_features"
INPUT_LOCK = (
    ROOT / "outputs/mask-error-driven-loop-20261205/optimus-benchmark/"
    "published-split-pool-input-lock.json"
)
TRAIN_INVENTORY_SHA = "b3ae5a0c018a553d476ee37264ff95e05374c5d700ee24f3ded88eb5adf16e7f"
INPUT_NAMES = ("reference_roster", "pool", "pool_manifest")
WORKER_SOURCES = (
    *PACKAGE,
    "scripts/ml/assemble_e492_train_inputs.py",
    "scripts/ml/pool_optimus_matched.py",
    ENTRY.replace(".", "/") + ".py",
)


def render(local_config):
    source = json.loads(local_config.read_bytes())
    local = {"reference_roster": source["reference_roster"], **source["cm5_pool"]}
    if set(local) != set(INPUT_NAMES) or any(
        local[name]["sha256"] != FILES[name][2] for name in INPUT_NAMES
    ):
        raise ValueError("Local inputs do not identify the original E90 inputs")
    archive = json.loads(INPUT_LOCK.read_bytes())["groups"]["cm5"]["h_optimus_1"][
        "train"
    ]
    if (
        archive["inventory_sha256"] != TRAIN_INVENTORY_SHA
        or archive["exact_roster_matches"] != 1428
        or archive["compressed_listed_bytes"] != 26_515_863_281
        or archive["uri"]
        != "mlflow-artifacts:/3/859fac2062e84837b3c2cbe66d4c165a/artifacts/l1_cancer_mask_5_h_optimus_1_embed_train"
    ):
        raise ValueError("Expected the published train-only H1 CM5 source")
    pins = {
        name: {"path": f"/pool-input/{FILES[name][0]}", "sha256": FILES[name][2]}
        for name in INPUT_NAMES
    }
    pins.update(
        archive=archive, partition=partition_contents(load_training(local), local)
    )
    packed, payload_sha = _package_payload(
        WORKER_SOURCES, json.dumps(pins, sort_keys=True)
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in (*REQUIREMENTS, *POOL_REQUIREMENTS, "threadpoolctl==3.6.0"):
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            ENTRY,
            "--config",
            CONFIG_NAME,
            "--output",
            f"/pool-output/{OUTPUT_NAME}",
            "--scratch",
            "/scratch/artifacts",
        )
    )
    settings = _cpu_settings("4", packed, mlflow=True)
    settings.update(OMP_NUM_THREADS="1", PYTHONHASHSEED="20261205", HOME="/scratch")
    resources = {"cpu": "4", "memory": "16Gi"}
    job = _cpu_manifest(
        NAME,
        {
            "mammaprint.rationai.org/target-context": CONTEXT,
            "mammaprint.rationai.org/source-payload-sha256": payload_sha,
            "mammaprint.rationai.org/source-local-lock-sha256": file_digest(INPUT_LOCK),
            "mammaprint.rationai.org/output-root": f"/mnt/projects/{PROJECT}/{OUTPUT_NAME}",
            "mammaprint.rationai.org/scope": "original-training-only-h1-feature-cache",
        },
        resources | {"ephemeral-storage": "40Gi"},
        settings,
        _worker_bootstrap(command, payload_sha, "/scratch/artifacts"),
        None,
        "e508-l1-h1-cluster-features",
        resource_limits=resources,
    )
    job["spec"]["template"]["spec"]["containers"][0]["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/pool-input/{FILES[name][0]}",
            "subPath": FILES[name][1],
            "readOnly": True,
        }
        for name in INPUT_NAMES
    ] + [
        {"name": "results", "mountPath": "/pool-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e90-local-config", required=True, type=Path)
    parser.add_argument("--job-output", required=True, type=Path)
    args = parser.parse_args()
    with args.job_output.open("x", encoding="utf-8") as stream:
        json.dump(render(args.e90_local_config), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
