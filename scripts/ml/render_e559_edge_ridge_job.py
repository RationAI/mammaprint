"""Render the E559 edge-ridge CPU Job from a committed source snapshot.

The worker reuses the E521 grouped-OOF data contract and the E555 bag, edge and
eraser helpers, so the payload packs the E521 file set plus both workers, read
from ``git show <commit>:<path>`` rather than the working tree. Nothing is
submitted.

Usage::

    python -m scripts.ml.render_e559_edge_ridge_job --source-commit <sha> \
        --output outputs/experiment-overview/evidence/e559-edge-ridge.job.json
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import render_e521_l2_dropout_expectation_job as e521_job
from scripts.ml import render_e555_edge_reliance_jobs as e555_jobs
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


STAGE = "e559-edge-ridge"
JOB = f"mammaprint-{STAGE}-20261209"
ENTRY = "scripts.ml.run_e559_edge_ridge"
WORKER = ENTRY.replace(".", "/") + ".py"
OUTPUT_ROOT = "/results/e559-edge-ridge-20261209"
SCRATCH = f"/scratch/{STAGE}"
CPU = 8
MEMORY = "32Gi"
REQUIREMENTS = (*e492.REQUIREMENTS, "mlflow==3.10.1")
FILES = (
    *(
        name
        for name in e492.BASE_FILES
        if name not in (e492.ATTESTATION, e492.BINDER_FILE, e492.OPERATOR_FILE)
    ),
    "scripts/ml/evaluate_e511_three_arm_endpoints.py",
    e521_job.LOCK,
    e521_job.ENTRY.replace(".", "/") + ".py",
    e555_jobs.WORKER,
    WORKER,
)


def job_config() -> dict:
    mounts = {}
    for name, source in e521_job.MOUNTS.items():
        if not source.startswith("mammaprint/"):
            raise ValueError(f"{name} is outside the mammaprint results volume")
        mounts[name] = "/results/" + source.removeprefix("mammaprint/")
    return {
        "experiment": "E559",
        "output_root": OUTPUT_ROOT,
        "counts": dict(e555_jobs.COUNTS),
        "e521_inputs": {"lock": e521_job.LOCK, **mounts},
        "inputs": {
            name: value
            for name, value in e555_jobs.INPUTS.items()
            if name != "checkpoint"
        },
    }


def payload(source: str, config: dict) -> tuple[dict[str, str], str]:
    """Pack the committed files and config into ordered environment parts."""
    if not re.fullmatch(r"[0-9a-f]{40}", source):
        raise ValueError("An exact committed source SHA is required")
    members = {
        name: subprocess.check_output(
            ["git", "show", f"{source}:{name}"], cwd=ROOT
        ).decode("utf-8")
        for name in FILES
    }
    members[CONFIG_NAME] = json.dumps(config, indent=2, sort_keys=True)
    packed = gzip.compress(json.dumps(members, sort_keys=True).encode(), mtime=0)
    encoded = base64.b64encode(packed).decode()
    parts = {
        f"{PAYLOAD_ENV}_{index}": encoded[offset : offset + e492.PART_CHARS]
        for index, offset in enumerate(range(0, len(encoded), e492.PART_CHARS))
    }
    if len(parts) > 6:
        raise ValueError("The E559 payload grew beyond six environment parts")
    return parts, hashlib.sha256(packed).hexdigest()


def render(source: str) -> dict:
    config = job_config()
    parts, digest = payload(source, config)
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in REQUIREMENTS:
        worker.extend(("--with", requirement))
    worker.extend(
        (
            "python",
            "-m",
            ENTRY,
            "--config",
            CONFIG_NAME,
            "--scratch",
            SCRATCH,
            "--workers",
            str(CPU),
        )
    )
    settings = _cpu_settings("1", "", mlflow=True)
    settings.pop(PAYLOAD_ENV)
    settings.update(
        parts,
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
        MLFLOW_DISABLE_TELEMETRY="true",
    )
    prefix = "mammaprint.rationai.org/"
    annotations = {
        prefix + "target-context": CONTEXT,
        prefix + "experiment": "E559",
        prefix + "stage": STAGE,
        prefix + "scope": "original-train-oof-and-archived-validation-test-never-read",
        prefix + "source-commit": source,
        prefix + "source-payload-sha256": digest,
        prefix + "input-config-sha256": hashlib.sha256(
            json.dumps(config, indent=2, sort_keys=True).encode()
        ).hexdigest(),
        prefix + "e521-lock-sha256": e521_job.LOCK_SHA,
        prefix + "output-root": OUTPUT_ROOT,
    }
    job = _cpu_manifest(
        JOB,
        annotations,
        {"cpu": str(CPU), "memory": MEMORY},
        settings,
        e492.bootstrap(worker, tuple(parts), digest),
        None,
        STAGE,
    )
    job["spec"]["template"]["spec"]["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(render(args.source_commit), indent=2) + "\n"
    if args.output is None:
        print(text, end="")
        return
    args.output.write_text(text, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
