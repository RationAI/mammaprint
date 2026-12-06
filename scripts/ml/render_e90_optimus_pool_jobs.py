"""Render exact E90 development-only CPU pooling jobs for the published L1 encoders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from preprocessing.slide_statistics import file_digest
from scripts.ml.pool_optimus_matched import GROUPS, ROSTER_SHA256, load_plan
from scripts.ml.render_magnification_mask_screen_jobs import (
    COMMON,
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


WORKER = "scripts/ml/pool_optimus_matched.py"
WORKER_SHA256 = "ce29fe8641e8292c629aff7f7c36d1744e60a1e0756dd423e666ed0f4475938e"
WORKER_FILES = (*COMMON, "scripts/ml/pool_magnification_masks.py", WORKER)
ARCHIVED_REPORT = "magnification-mask-screen/20261204/report"
ROSTER = f"/study/{ARCHIVED_REPORT}/roster.csv"
REQUIREMENTS = (
    "numpy==2.4.4",
    "scipy==1.17.1",
    "pyarrow==23.0.1",
    "pyyaml==6.0.3",
    "pandas==2.3.3",
    *POOL_REQUIREMENTS,
)


def render(lock_path: Path, lock_sha256: str, group: str) -> dict:
    if file_digest(ROOT / WORKER) != WORKER_SHA256:
        raise ValueError("The reviewed Optimus pool worker has changed")
    plan = load_plan(lock_path, lock_sha256, group)
    if any(set(scopes) != {"train", "val"} for scopes in plan["sources"].values()):
        raise ValueError(
            "Publish and pin explicit training and validation archives for every encoder first"
        )
    payload, payload_hash = _package_payload(WORKER_FILES, lock_path.read_text())
    job = f"mammaprint-e90-l1-optimus-{group}-split-pool-20261205"
    folder = f"20261205-e90-l1-optimus-{group}-split-pool"
    output = f"/pool-output/{folder}"
    durable = f"/mnt/projects/mammaprint/magnification-mask-screen/{folder}"
    scratch = f"/scratch/e90-{group}"
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in REQUIREMENTS:
        worker.extend(("--with", requirement))
    worker.extend(
        (
            "python",
            "-m",
            "scripts.ml.pool_optimus_matched",
            "--group",
            group,
            "--input-lock",
            CONFIG_NAME,
            "--input-lock-sha256",
            lock_sha256,
            "--roster",
            ROSTER,
            "--scratch",
            scratch,
            "--output",
            output,
        )
    )
    prefix = "mammaprint.rationai.org/"
    annotations = {
        prefix + "target-context": CONTEXT,
        prefix + "stage": "e90-l1-optimus-matched-pool",
        prefix + "group": group,
        prefix + "card-git-commit": plan["card_commit"],
        prefix + "source-payload-sha256": payload_hash,
        prefix + "pool-worker-sha256": WORKER_SHA256,
        prefix + "input-config-sha256": lock_sha256,
        prefix + "reference-roster-sha256": ROSTER_SHA256,
        prefix + "output-root": durable,
    }
    limits = {"cpu": "4", "memory": "12Gi"}
    settings = _cpu_settings("1", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    manifest = _cpu_manifest(
        job,
        annotations,
        limits | {"ephemeral-storage": "10Gi"},
        settings,
        _worker_bootstrap(worker, payload_hash, scratch),
        None,
        "e90-optimus-matched-pool",
        resource_limits=limits,
    )
    container = manifest["spec"]["template"]["spec"]["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/study/{ARCHIVED_REPORT}",
            "subPath": f"mammaprint/{ARCHIVED_REPORT}",
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": "/pool-output",
            "subPath": "mammaprint/magnification-mask-screen",
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--input-lock", type=Path, required=True)
    parser.add_argument("--input-lock-sha256", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            render(args.input_lock, args.input_lock_sha256, args.group), indent=2
        )
    )


if __name__ == "__main__":
    main()
