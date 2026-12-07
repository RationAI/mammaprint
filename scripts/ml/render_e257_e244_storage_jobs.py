"""Render the protected E257 staging and receipt-gated E244 scoring Jobs."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from scripts.ml import e257_volume_custody as custody
from scripts.ml import render_e244_l2_validation_job as replay
from scripts.ml import render_e257_l2_validation_stage_job as staging
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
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


def update_package(
    job, files, cfg, module, scratch, *, revision, config_arg=False, extra_files=None
):
    content = json.dumps(cfg, sort_keys=True)
    payload, source_sha = _package_payload(files, content, extra_files=extra_files)
    job["metadata"]["name"] += f"-r{revision}"
    if revision == 2:
        job["spec"]["template"]["metadata"]["labels"]["app"] = job["metadata"]["name"]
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


def render_stage(proof_path=None, *, revision=1):
    child = custody.PROJECT_CHILD if revision == 1 else custody.R2_PROJECT_CHILD
    suffix = "r1" if revision == 1 else "protected"
    worker = f"stage_e257_l2_validation_{suffix}"
    proof_path = proof_path or ROOT / staging.PROOF_PATH
    job = staging.render(proof_path)
    container = update_package(
        job,
        (
            *staging.PACKAGE,
            *CUSTODY_SOURCES,
            f"scripts/ml/{worker}.py",
        ),
        {
            "scope": custody.SCOPE,
            "validation_rows": 304,
            "admitted_private_artifact_bytes": 24_257_345_185,
            "dry_run_slide_forwards": 0,
            "project_child": child,
        },
        f"scripts.ml.{worker}",
        f"/scratch/e257-r{revision}",
        revision=revision,
        extra_files={staging.PROOF_PATH: staging.read_proof(proof_path)},
    )
    for mount in container["volumeMounts"]:
        if mount["mountPath"] == staging.ROOT_MOUNT:
            mount.update(mountPath=PARENT_MOUNT, subPath=custody.PROJECT_PARENT)
    job["metadata"]["annotations"][P + "output-root"] = (
        f"/mnt/projects/{custody.PROJECT_PARENT}/{child}"
    )
    return job


def render_score(preflight, receipt, *, revision=1):
    record = custody.read_receipt(receipt, revision=revision)
    bundle_sha = replay.checked_preflight(preflight)
    if (
        record["dry_receipt_sha256"] != sha256_file(preflight)
        or record["bundle_sha256"] != bundle_sha
    ):
        raise ValueError("The ownership receipt is for a different staging result")
    custody_sha = sha256_file(receipt)
    suffix = "r1" if revision == 1 else "protected"
    worker = f"score_e244_l2_validation_{suffix}"
    job = replay.render(preflight)
    container = update_package(
        job,
        (
            *replay.WORKER_FILES,
            *CUSTODY_SOURCES,
            f"scripts/ml/{worker}.py",
        ),
        {
            "bundle_sha256": bundle_sha,
            "membership_sha256": replay.MEMBERSHIP_SHA,
            "custody_sha256": custody_sha,
        },
        f"scripts.ml.{worker}",
        f"/scratch/e244-r{revision}",
        revision=revision,
        config_arg=True,
    )
    job["metadata"]["annotations"][P + "storage-custody-sha256"] = custody_sha
    project = record["project_directory"]
    job["metadata"]["annotations"][P + "output-root"] = (
        f"/mnt/projects/{project}/output/run"
    )
    for mount in container["volumeMounts"]:
        if mount["mountPath"] in (replay.INPUT, replay.OUTPUT):
            name = Path(mount["subPath"]).name
            mount["subPath"] = f"{project}/{name}"
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", action="store_true")
    mode.add_argument("--preflight-receipt", type=Path)
    parser.add_argument("--storage-custody-receipt", type=Path)
    parser.add_argument("--membership-proof", type=Path)
    parser.add_argument("--revision", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.stage == (args.storage_custody_receipt is not None):
        parser.error("Scoring requires the observed storage custody receipt")
    if args.stage and args.revision == 2 and args.membership_proof is None:
        parser.error("--membership-proof is required for revision 2 staging")
    if not args.stage and args.membership_proof is not None:
        parser.error("--membership-proof is for staging only")
    job = (
        render_stage(args.membership_proof, revision=args.revision)
        if args.stage
        else render_score(
            args.preflight_receipt, args.storage_custody_receipt, revision=args.revision
        )
    )
    os.umask(0o077)
    with args.job_output.open("x", encoding="utf-8") as output:
        json.dump(job, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
