"""Review the E257-r1 staging and receipt-gated E244-r1 scoring Jobs."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml import e257_volume_custody as custody
from scripts.ml import render_e244_l2_validation_job as replay
from scripts.ml import render_e257_l2_validation_stage_job as staging
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e492_protected_fit import sha256_file


PARENT_MOUNT = "/e257-parent"
P = "mammaprint.rationai.org/"
CUSTODY_SOURCES = (
    "scripts/ml/e257_volume_custody.py",
    "scripts/ml/run_e492_protected_fit.py",
)


def update_package(job, files, cfg, module, scratch, *, config_arg=False):
    content = json.dumps(cfg, sort_keys=True)
    payload, source_sha = _package_payload(files, content)
    job["metadata"]["name"] += "-r1"
    job["metadata"]["annotations"].update(
        {
            P + "source-payload-sha256": source_sha,
            P + "input-config-sha256": hashlib.sha256(content.encode()).hexdigest(),
        }
    )
    container = job["spec"]["template"]["spec"]["containers"][0]
    for item in container["env"]:
        if item["name"] == PAYLOAD_ENV:
            item["value"] = payload
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in replay.REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(("python", "-m", module))
    if config_arg:
        command.append(CONFIG_NAME)
    container["args"] = [_worker_bootstrap(command, source_sha, scratch)]
    return container


def render_stage():
    job = staging.render()
    container = update_package(
        job,
        (
            *staging.PACKAGE,
            *CUSTODY_SOURCES,
            "scripts/ml/stage_e257_l2_validation_r1.py",
        ),
        {
            "scope": custody.SCOPE,
            "validation_rows": 304,
            "admitted_private_artifact_bytes": 24_257_345_185,
            "dry_run_slide_forwards": 0,
            "project_child": custody.PROJECT_CHILD,
        },
        "scripts.ml.stage_e257_l2_validation_r1",
        "/scratch/e257-r1",
    )
    for mount in container["volumeMounts"]:
        if mount["mountPath"] == staging.ROOT_MOUNT:
            mount.update(mountPath=PARENT_MOUNT, subPath=custody.PROJECT_PARENT)
    job["metadata"]["annotations"][P + "output-root"] = (
        f"/mnt/projects/{custody.PROJECT_DIRECTORY}"
    )
    return job


def render_score(preflight, receipt):
    record = custody.read_receipt(receipt)
    bundle_sha = replay.checked_preflight(preflight)
    if (
        record["dry_receipt_sha256"] != sha256_file(preflight)
        or record["bundle_sha256"] != bundle_sha
    ):
        raise ValueError("The ownership receipt is for a different staging result")
    custody_sha = sha256_file(receipt)
    job = replay.render(preflight)
    update_package(
        job,
        (
            *replay.WORKER_FILES,
            *CUSTODY_SOURCES,
            "scripts/ml/score_e244_l2_validation_r1.py",
        ),
        {
            "bundle_sha256": bundle_sha,
            "membership_sha256": replay.MEMBERSHIP_SHA,
            "custody_sha256": custody_sha,
        },
        "scripts.ml.score_e244_l2_validation_r1",
        "/scratch/e244-r1",
        config_arg=True,
    )
    job["metadata"]["annotations"][P + "storage-custody-sha256"] = custody_sha
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", action="store_true")
    mode.add_argument("--preflight-receipt", type=Path)
    parser.add_argument("--storage-custody-receipt", type=Path)
    args = parser.parse_args()
    if args.stage == (args.storage_custody_receipt is not None):
        parser.error("Scoring requires the observed storage custody receipt")
    job = (
        render_stage()
        if args.stage
        else render_score(args.preflight_receipt, args.storage_custody_receipt)
    )
    with args.job_output.open("x", encoding="utf-8") as output:
        json.dump(job, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
