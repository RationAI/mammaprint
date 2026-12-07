#!/usr/bin/env python3
"""Submit the exact compact-transformer Job approved by the operator."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import re
import subprocess
from pathlib import Path


CONTEXT = "kubas-cluster"
NAMESPACE = "rationai-jobs-ns"
JOB_NAME = "mp-l2-cm5-compact-transformer-20261207"
H1_JOB_NAME = "mp-h1-l1-cm5-compact-transformer-20261207"
TARGET_CONTEXT = "mammaprint.rationai.org/target-context"


def submit(manifest: Path, approved_sha256: str, *, job_name: str = JOB_NAME) -> None:
    if job_name not in (JOB_NAME, H1_JOB_NAME):
        raise ValueError(f"Unknown compact-transformer Job: {job_name}")
    if not re.fullmatch(r"[0-9a-f]{64}", approved_sha256):
        raise ValueError("An approved SHA-256 must contain 64 lowercase hex characters")
    payload = manifest.read_bytes()
    if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), approved_sha256):
        raise ValueError("Manifest bytes differ from the approved SHA-256")
    job = json.loads(payload)
    if not isinstance(job, dict):
        raise ValueError("Expected one Job manifest")
    metadata = job.get("metadata", {})
    if not isinstance(metadata, dict) or not isinstance(
        metadata.get("annotations"), dict
    ):
        raise ValueError("Expected Job metadata and annotations")
    if (
        job.get("apiVersion") != "batch/v1"
        or job.get("kind") != "Job"
        or metadata.get("name") != job_name
        or metadata.get("namespace") != NAMESPACE
        or metadata.get("annotations", {}).get(TARGET_CONTEXT) != CONTEXT
    ):
        raise ValueError(f"Expected Job {CONTEXT}/{NAMESPACE}/{job_name}")
    subprocess.run(
        [
            "kubectl",
            "--context",
            CONTEXT,
            "--namespace",
            NAMESPACE,
            "create",
            "-f",
            "-",
        ],
        input=payload,
        check=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--h1-cm5", action="store_true", help="Submit the L1 H1 CM5 pilot."
    )
    parser.add_argument(
        "--approved-sha256",
        required=True,
        help="SHA-256 explicitly approved for submission",
    )
    args = parser.parse_args(argv)
    try:
        submit(
            args.manifest,
            args.approved_sha256,
            job_name=H1_JOB_NAME if args.h1_cm5 else JOB_NAME,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Could not submit the approved Job: {error}\n")


if __name__ == "__main__":
    main()
