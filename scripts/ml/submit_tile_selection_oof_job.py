"""Submit one exact tile-selection manifest after explicit approval."""

import argparse
import hashlib
import hmac
import json
import re
import subprocess
from pathlib import Path

from scripts.ml.submit_compact_transformer_mil_job import (
    CONTEXT,
    NAMESPACE,
    TARGET_CONTEXT,
)


JOBS = {
    "mp-l2-tissue-residual90-agent-sampling-20261210",
    "mp-h1-l1-cm5-residual90-cluster-oof-20261210",
}


def submit(manifest: Path, approved_sha256: str) -> None:
    if not re.fullmatch(r"[a-f0-9]{64}", approved_sha256):
        raise ValueError("Expected the approved 64-character SHA-256")
    payload = manifest.read_bytes()
    if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), approved_sha256):
        raise ValueError("Manifest bytes differ from the approved SHA-256")
    job = json.loads(payload)
    if not isinstance(job, dict) or not isinstance(job.get("metadata"), dict):
        raise ValueError("Expected a single Job manifest")
    meta = job["metadata"]
    annotations = meta.get("annotations")
    if (
        job.get("kind") != "Job"
        or job.get("apiVersion") != "batch/v1"
        or meta.get("name") not in JOBS
        or meta.get("namespace") != NAMESPACE
        or not isinstance(annotations, dict)
        or annotations.get(TARGET_CONTEXT) != CONTEXT
    ):
        raise ValueError(f"Expected a tile-selection Job for {CONTEXT}/{NAMESPACE}")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--approved-sha256", required=True, help="User-approved SHA-256"
    )
    args = parser.parse_args()
    try:
        submit(args.manifest, args.approved_sha256)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Could not submit the approved Job: {error}\n")


if __name__ == "__main__":
    main()
