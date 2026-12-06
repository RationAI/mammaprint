"""Render the reviewed E105 development-only L2 CM5 pooling Job."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shlex
from pathlib import Path

from scripts.ml.e105_head_bank_transport import file_sha256, pack, rebuild
from scripts.ml.pool_e105_l2_conditional_evidence import PINNED_SOURCES, ROSTER_SHA256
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


JOB_NAME = "mammaprint-e105-l2-conditional-evidence-20261205"
STAGE = "e105-l2-conditional-evidence"
OUTPUT = f"{OUTPUT_BASE}/20261205-e105-l2-conditional-evidence"
POOL = f"{OUTPUT_BASE}/20261204/l2/pooled.npz"
ROSTER = f"{OUTPUT_BASE}/20261204/report/roster.csv"
POOL_SHA256 = "c31671815c2c1367b75be3a7fb581c323504ef7e6d527021f621d9a17884a387"
FIT_WORKER = "scripts/ml/run_e105_conditional_spread_fit.py"
POOL_WORKER = "scripts/ml/pool_e105_l2_conditional_evidence.py"
TRANSPORT_WORKER = "scripts/ml/e105_head_bank_transport.py"
STAGE_SCRATCH = f"/scratch/{STAGE}"
CHUNK_SIZE = 60 * 1024
MAX_JOB_JSON_BYTES = 1_300 * 1024


def _encoded_packet(packet: bytes, checksum: str) -> tuple[dict[str, str], str]:
    encoded = base64.b64encode(packet).decode("ascii")
    chunks = {
        f"MAMMAPRINT_E105_HEAD_PACKET_{index:02}": encoded[offset : offset + CHUNK_SIZE]
        for index, offset in enumerate(range(0, len(encoded), CHUNK_SIZE))
    }
    keys = tuple(chunks)
    body = "\n".join(
        (
            "import base64, hashlib, os",
            "from pathlib import Path",
            f"pieces = (os.environ.pop(key) for key in {keys!r})",
            "content = base64.b64decode(''.join(pieces), validate=True)",
            f"if hashlib.sha256(content).hexdigest() != {checksum!r}:",
            '    raise ValueError("E105 compiled coefficient packet checksum mismatch")',
            f"destination = Path({str(Path(STAGE_SCRATCH) / 'projection-packet.npz')!r})",
            "destination.parent.mkdir(parents=True, exist_ok=True)",
            'with destination.open("xb") as stream:',
            "    stream.write(content)",
        )
    )
    setup = "\n".join(
        (
            "set -euo pipefail",
            "umask 077",
            shlex.join(("python3", "-c", body)),
            shlex.join(("unset", *keys)),
            "",
        )
    )
    return chunks, setup


def render(
    source_lock: Path, local_pool: Path, heads: Path, compile_receipt: Path, receipt_sha256: str
) -> dict:
    config = source_lock.read_text(encoding="utf-8")
    if json.loads(config) != {
        "schema_version": 1,
        "roster_sha256": ROSTER_SHA256,
        "sources": PINNED_SOURCES,
    }:
        raise ValueError("Expected the two exact published L2 CM5 development URIs")
    lock_sha = hashlib.sha256(config.encode()).hexdigest()
    if file_sha256(compile_receipt) != receipt_sha256:
        raise ValueError("Expected the verified local head-compilation receipt")
    compiled = json.loads(compile_receipt.read_bytes())
    heads_sha = file_sha256(heads)
    checks = {
        "stage": "projection_compile_only", "heads": 31, "train_slides": 1428,
        "archived_val_slides": 304, "total_tiles": 13_758_132,
        "archive_l2_mean_cache_sha256": POOL_SHA256, "roster_sha256": ROSTER_SHA256,
        "worker_sha256": file_sha256(ROOT / FIT_WORKER),
        "full_bag_stream_run": False, "test_read": False,
    }
    if any(compiled.get(key) != value for key, value in checks.items()):
        raise ValueError("Unexpected E105 head-compilation scope, archive, or worker")
    if compiled["artifacts"]["heads.npz"] != heads_sha:
        raise ValueError("Head bank differs from the verified compilation")
    packet = pack(heads, local_pool, POOL_SHA256)
    if hashlib.sha256(rebuild(packet, local_pool, POOL_SHA256)).hexdigest() != heads_sha:
        raise ValueError("Exact reconstruction of the archived reference did not verify")
    packet_sha = hashlib.sha256(packet).hexdigest()
    payload, payload_sha = _package_payload(
        (*COMMON, "scripts/ml/pool_magnification_masks.py", POOL_WORKER, TRANSPORT_WORKER),
        config,
    )
    chunks, packet_setup = _encoded_packet(packet, packet_sha)
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in (*REQUIREMENTS, *POOL_REQUIREMENTS, "threadpoolctl==3.6.0"):
        worker.extend(("--with", requirement))
    heads_path = f"{STAGE_SCRATCH}/heads.npz"
    worker.extend(
        (
            "python", "-m", "scripts.ml.e105_head_bank_transport",
            "--transport", f"{STAGE_SCRATCH}/projection-packet.npz",
            "--transport-sha256", packet_sha, "--pool", POOL, "--pool-sha256", POOL_SHA256,
            "--head-bank", heads_path, "--head-sha256", heads_sha,
            "--", "-m", "scripts.ml.pool_e105_l2_conditional_evidence",
            "--source-lock", CONFIG_NAME, "--source-lock-sha256", lock_sha,
            "--head-bank", heads_path, "--head-sha256", heads_sha, "--roster", ROSTER,
            "--scratch", STAGE_SCRATCH, "--output", OUTPUT, "--threads", "4",
        )
    )
    prefix = "mammaprint.rationai.org/"
    annotations = {
        prefix + "target-context": CONTEXT,
        prefix + "stage": STAGE,
        prefix + "source-payload-sha256": payload_sha,
        prefix + "input-config-sha256": lock_sha,
        prefix + "reference-roster-sha256": ROSTER_SHA256,
        prefix + "projection-packet-sha256": packet_sha,
        prefix + "head-bank-sha256": heads_sha,
        prefix + "head-compile-receipt-sha256": receipt_sha256,
        prefix + "output-root": OUTPUT,
    }
    resources = {"cpu": "4", "memory": "12Gi"}
    manifest = _cpu_manifest(
        JOB_NAME,
        annotations,
        resources | {"ephemeral-storage": "10Gi"},
        _cpu_settings("1", payload, mlflow=True) | chunks,
        packet_setup + _worker_bootstrap(worker, payload_sha, STAGE_SCRATCH),
        None,
        STAGE,
        resource_limits=resources,
    )
    if len(json.dumps(manifest, separators=(",", ":")).encode()) > MAX_JOB_JSON_BYTES:
        raise ValueError("E105 Job exceeds the conservative Kubernetes object budget")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source-lock", "local-pool", "heads", "compile-receipt", "job-output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--compile-receipt-sha256", required=True)
    args = parser.parse_args()
    manifest = render(
        args.source_lock, args.local_pool, args.heads, args.compile_receipt,
        args.compile_receipt_sha256,
    )
    os.umask(0o077)
    with args.job_output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
