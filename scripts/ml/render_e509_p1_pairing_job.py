"""Render the data-bound, training-only E509 P1 sample-pairing probe."""

import argparse
import json
from pathlib import Path

from preprocessing.slide_statistics import digest
from scripts.ml.audit_e509_p1_pairing import ROSTER_SHA, SOURCES, choose_pairs
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.render_e151_training_stage_pool_job import PACKAGE
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES, PROJECT
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    REQUIREMENTS,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


NAME = "mammaprint-e509-l2-p1-paired-input-probe-20261206"
OUTPUT_NAME = "20261206-e509-l2-p1-paired-input-probe"
ENTRY = "scripts.ml.audit_e509_p1_pairing"
WORKER_SOURCES = (
    *PACKAGE,
    "scripts/ml/p1_region_statistics.py",
    ENTRY.replace(".", "/") + ".py",
)


def render(roster_path):
    filename, source, checksum = FILES["reference_roster"]
    if checksum != ROSTER_SHA:
        raise ValueError("The original published roster identity changed")
    check = load_reference_roster(
        {"reference_roster": {"path": str(roster_path), "sha256": ROSTER_SHA}}
    )
    config = {
        "reference_roster": {"path": f"/pool-input/{filename}", "sha256": ROSTER_SHA},
        "sources": SOURCES,
        "paired_slots_sha256": digest(choose_pairs(check)),
    }
    packed, payload_sha = _package_payload(
        WORKER_SOURCES, json.dumps(config, sort_keys=True)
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
    settings = _cpu_settings("2", packed, mlflow=True)
    settings.update(OMP_NUM_THREADS="1", PYTHONHASHSEED="20261206", HOME="/scratch")
    limits = {"cpu": "2", "memory": "6Gi"}
    manifest = _cpu_manifest(
        NAME,
        {
            "mammaprint.rationai.org/target-context": CONTEXT,
            "mammaprint.rationai.org/source-payload-sha256": payload_sha,
            "mammaprint.rationai.org/paired-slots-sha256": config[
                "paired_slots_sha256"
            ],
            "mammaprint.rationai.org/output-root": f"/mnt/projects/{PROJECT}/{OUTPUT_NAME}",
            "mammaprint.rationai.org/scope": "five-original-training-pairs-coordinate-only",
        },
        limits | {"ephemeral-storage": "4Gi"},
        settings,
        _worker_bootstrap(command, payload_sha, "/scratch/artifacts"),
        None,
        "e509-l2-p1-paired-input-probe",
        resource_limits=limits,
    )
    manifest["spec"]["template"]["spec"]["containers"][0]["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/pool-input/{filename}",
            "subPath": source,
            "readOnly": True,
        },
        {"name": "results", "mountPath": "/pool-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--job-output", type=Path, required=True)
    args = parser.parse_args()
    with args.job_output.open("x", encoding="utf-8") as stream:
        json.dump(render(args.roster), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
