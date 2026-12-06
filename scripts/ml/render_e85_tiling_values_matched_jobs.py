"""Render the fixed E85 and E86 parent-pooling jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.pool_tiling_values_matched import ROSTER_SHA256, load_plan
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


LOCK_SHA256 = "6dc93aa3c33787bf7b69216b31ad6f81a1baee0e1e833d611d0e8b15f819c8d0"
CARD_COMMIT = "43bdc925de8111d4557d3c779ceddc221e278df8"
WORKER = "scripts/ml/pool_tiling_values_matched.py"
WORKER_SHA256 = "1292a536eff9f2c8b407f11d93b4599e00206c890abc39980af74c240e5afc4c"
ARCHIVED_REPORT = "magnification-mask-screen/20261204/report"
ROSTER = f"/study/{ARCHIVED_REPORT}/roster.csv"
SCOPES = {
    "cm5": ("e85", "l1-cm5", 224, ("l1_cm5_masks", "l1_cm5_qc")),
    "tissue": ("e85", "l1-tissue", 224, ("l1_tissue_masks",)),
    "qc-l2-cm5": ("e86", "l2-cm5", 112, ("l2_cm5_qc",)),
    "qc-l3-cm5": ("e86", "l3-cm5", 112, ("l3_cm5_qc",)),
    "qc-l2-tissue": ("e86", "l2-tissue", 112, ("l2_tissue_qc",)),
}
WORKER_FILES = (
    *COMMON,
    "preprocessing/embedding_selection.py",
    "scripts/ml/pool_magnification_masks.py",
    WORKER,
)
REQUIREMENTS = (
    "numpy==2.4.4",
    "scipy==1.17.1",
    "pyarrow==23.0.1",
    "pyyaml==6.0.3",
    "pandas==2.3.3",
    *POOL_REQUIREMENTS,
)


def render(lock_path: Path, scope: str) -> dict:
    if scope not in SCOPES:
        raise ValueError(f"Unknown matched-pooling scope: {scope}")
    experiment, parent, stride, groups = SCOPES[scope]
    source = lock_path.read_bytes()
    if hashlib.sha256(source).hexdigest() != LOCK_SHA256:
        raise ValueError("The exact card and split lock has changed")
    if hashlib.sha256((ROOT / WORKER).read_bytes()).hexdigest() != WORKER_SHA256:
        raise ValueError("The verified pool worker has changed")
    plan = load_plan(lock_path, LOCK_SHA256, groups)
    if plan["card_commit"] != CARD_COMMIT or plan["stride"] != stride:
        raise ValueError("The pinned card commit or tile geometry changed")

    name = f"mammaprint-{experiment}-pool-{parent}-20261205"
    new_child = f"20261205-{experiment}-{parent}-matched"
    output = f"/pool-output/{new_child}"
    durable = f"/mnt/projects/mammaprint/magnification-mask-screen/{new_child}"
    scratch = f"/scratch/{experiment}-{scope}"
    payload, payload_hash = _package_payload(WORKER_FILES, source.decode("utf-8"))
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for dependency in REQUIREMENTS:
        worker.extend(("--with", dependency))
    worker.extend(
        (
            "python",
            "-m",
            "scripts.ml.pool_tiling_values_matched",
            "--input-lock",
            CONFIG_NAME,
            "--input-lock-sha256",
            LOCK_SHA256,
            "--roster",
            ROSTER,
            "--scratch",
            scratch,
            "--output",
            output,
        )
    )
    for group in groups:
        worker.extend(("--group", group))

    prefix = "mammaprint.rationai.org/"
    annotations = {
        prefix + "target-context": CONTEXT,
        prefix + "stage": f"{experiment}-{parent.split('-')[0]}-matched-pool",
        prefix + "groups": ",".join(groups),
        prefix + "card-git-commit": CARD_COMMIT,
        prefix + "source-payload-sha256": payload_hash,
        prefix + "pool-worker-sha256": WORKER_SHA256,
        prefix + "input-config-sha256": LOCK_SHA256,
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
        name,
        annotations,
        limits | {"ephemeral-storage": "10Gi"},
        settings,
        _worker_bootstrap(worker, payload_hash, scratch),
        None,
        f"{experiment}-matched-pool",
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
    parser.add_argument("--scope", choices=SCOPES, required=True)
    parser.add_argument("--input-lock", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.input_lock, args.scope), indent=2))


if __name__ == "__main__":
    main()
