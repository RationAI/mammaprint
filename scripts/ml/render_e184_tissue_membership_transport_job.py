"""Render a private review candidate for E180 using exact compact membership transport."""

import argparse
import base64
import hashlib
import json
import os
import shlex
from pathlib import Path

from scripts.ml.e147_cluster_feature_contract import read_training
from scripts.ml.pool_e150_cluster_feature_cache import (
    checked_json,
    ensure_private_directory,
)
from scripts.ml.pool_e180_tissue_membership import load_packet
from scripts.ml.pool_e184_tissue_membership_transport import TRANSPORT_NAME, pack
from scripts.ml.render_e105_conditional_evidence_job import (
    CHUNK_SIZE,
    MAX_JOB_JSON_BYTES,
)
from scripts.ml.render_e151_training_stage_pool_job import PACKAGE, POOL, ROSTER
from scripts.ml.render_e180_tissue_membership_job import OUTPUT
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


REFERENCE_JOB_SHA = "68d1656b151862592b398acaff501dd23e68dc584aa61a67a68934d112557e01"
NAME = "mammaprint-e184-l2-tissue-membership-20261206"
STAGE = "e184-l2-tissue-membership-transport"
SCRATCH = f"/scratch/{STAGE}"
PACKET_DIR = f"{SCRATCH}/transfer"
WORKER = "scripts.ml.pool_e184_tissue_membership_transport"
POOLER = "scripts/ml/pool_e180_tissue_membership.py"


def transport_setup(blob):
    checksum = hashlib.sha256(blob).hexdigest()
    encoded = base64.b64encode(blob).decode("ascii")
    chunks = {
        f"MAMMAPRINT_E184_MEMBERSHIP_{i:02}": encoded[offset : offset + CHUNK_SIZE]
        for i, offset in enumerate(range(0, len(encoded), CHUNK_SIZE))
    }
    keys = tuple(chunks)
    decode = "\n".join(
        (
            "import base64, hashlib, os",
            "from pathlib import Path",
            f"pieces = (os.environ.pop(key) for key in {keys!r})",
            "blob = base64.b64decode(''.join(pieces), validate=True)",
            f"if hashlib.sha256(blob).hexdigest() != {checksum!r}:",
            '    raise ValueError("E184 protected membership transport checksum differs")',
            f"output = Path({str(Path(PACKET_DIR) / TRANSPORT_NAME)!r})",
            "output.parent.mkdir(parents=True, exist_ok=True)",
            "with output.open('xb') as stream:",
            "    stream.write(blob)",
        )
    )
    setup = "\n".join(
        (
            "set -euo pipefail",
            "umask 077",
            shlex.join(("python3", "-c", decode)),
            shlex.join(("unset", *keys)),
            "",
        )
    )
    return checksum, chunks, setup


def render(args):
    from scripts.ml.e180_tissue_membership_contract import LOCK_SHA
    from scripts.ml.pool_e150_cluster_feature_cache import (
        PARTITION_LOCK_SHA,
        SOURCE_LOCK_SHA,
    )

    old = checked_json(args.original_job, REFERENCE_JOB_SHA)
    checked_json(args.lock, LOCK_SHA)
    checked_json(args.source_lock, SOURCE_LOCK_SHA)
    checked_json(args.partition_lock, PARTITION_LOCK_SHA)
    data, _ = read_training(args.roster, args.reference_pool)
    full = load_packet(args.membership, args.membership_sha256, data)
    blob = pack(full, data, args.membership_sha256)
    blob_sha, chunks, setup = transport_setup(blob)
    path_lock = str(args.lock.resolve().relative_to(ROOT))
    path_plan = str(args.partition_lock.resolve().relative_to(ROOT))
    code, code_sha = _package_payload(
        (
            *PACKAGE[:-1],
            "scripts/ml/e180_tissue_membership_contract.py",
            POOLER,
            "scripts/ml/pool_e184_tissue_membership_transport.py",
            path_lock,
            path_plan,
        ),
        args.source_lock.read_text(encoding="utf-8"),
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for dependency in (*REQUIREMENTS, *POOL_REQUIREMENTS, "threadpoolctl==3.6.0"):
        command.extend(("--with", dependency))
    command.extend(
        (
            "python",
            "-m",
            WORKER,
            "--lock",
            path_lock,
            "--source-lock",
            CONFIG_NAME,
            "--partition-lock",
            path_plan,
            "--roster",
            ROSTER,
            "--reference-pool",
            POOL,
            "--membership",
            PACKET_DIR,
            "--membership-sha256",
            args.membership_sha256,
            "--transport-sha256",
            blob_sha,
            "--scratch",
            SCRATCH,
            "--output",
            OUTPUT,
        )
    )
    settings = _cpu_settings("1", code, mlflow=True) | chunks
    settings["PYTHONHASHSEED"] = "20261208"
    annotations = {
        f"mammaprint.rationai.org/{key}": val
        for key, val in {
            "target-context": CONTEXT,
            "stage": STAGE,
            "output-root": OUTPUT,
            "source-payload-sha256": code_sha,
            "analysis-lock-sha256": LOCK_SHA,
            "input-config-sha256": SOURCE_LOCK_SHA,
            "partition-lock-sha256": PARTITION_LOCK_SHA,
            "membership-manifest-sha256": args.membership_sha256,
            "membership-transport-sha256": blob_sha,
        }.items()
    }
    limits = {"cpu": "4", "memory": "8Gi"}
    job = _cpu_manifest(
        NAME,
        annotations,
        limits | {"ephemeral-storage": "10Gi"},
        settings,
        setup + _worker_bootstrap(command, code_sha, SCRATCH),
        None,
        STAGE,
        resource_limits=limits,
    )
    original_spec = old["spec"]["template"]["spec"]
    new_spec = job["spec"]["template"]["spec"]
    for key in ("image", "resources", "securityContext", "volumeMounts"):
        if new_spec["containers"][0][key] != original_spec["containers"][0][key]:
            raise ValueError(
                "E184 unexpectedly changed the original E180 execution environment"
            )
    if len(json.dumps(job, separators=(",", ":")).encode()) > MAX_JOB_JSON_BYTES:
        raise ValueError(
            "E184 Job exceeds the historical conservative transport size limit"
        )
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "original-job",
        "source-lock",
        "lock",
        "partition-lock",
        "roster",
        "reference-pool",
        "membership",
        "candidate",
    ):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--membership-sha256", required=True)
    args = parser.parse_args()
    ensure_private_directory(args.candidate.parent)
    if args.candidate.resolve().is_relative_to(ROOT):
        raise ValueError(
            "A membership-bearing candidate must stay in owner-only scratch"
        )
    job = render(args)
    os.umask(0o077)
    with args.candidate.open("x", encoding="utf-8") as file:
        json.dump(job, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
