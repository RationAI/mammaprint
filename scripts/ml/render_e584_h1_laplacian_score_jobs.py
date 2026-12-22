"""Render the E584 stage-1 Laplacian-variance CPU Jobs, one per roster shard.

Prints or writes a ``v1 List`` of Job manifests for exact submission review. It
never contacts a cluster. Each Job scores one round-robin shard of the 1,732-slide
development roster and publishes its own MLflow run in experiment 3. Record the
run IDs in ``configs/data/features/laplacian_variance_l1_cm5_residual90.yaml``
after the shards finish and are verified; stage 2 reads them from that card.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    NAMESPACE,
    POOL_REQUIREMENTS,
    REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e584_h1_laplacian_scores import (
    MANIFEST_SHA256,
    SELECTION_DIGEST,
    SELECTION_URI,
    SOURCE_ROOTS,
)


SHARDS = 8
CPU = "8"
MEMORY = "12Gi"
ENTRY = "scripts.ml.run_e584_h1_laplacian_scores"
PREFIX = "mammaprint.rationai.org/"
OUTPUT = "20261211-e584-h1-laplacian-scores"
PROJECT_ROOT = "/mnt/projects/mammaprint/magnification-mask-screen"
SCRATCH = "/scratch/e584"
# The epithelium rule in this helper changed after the Jobs ran. Package the version they used.
FROZEN_HELPER = "preprocessing/embedding_selection.py"
FROZEN_COMMIT = "af4e1c69"
SOURCES = (
    "preprocessing/__init__.py",
    "preprocessing/slide_statistics.py",
    "scripts/ml/magnification_mask_policies.py",
    "scripts/ml/pool_magnification_masks.py",
    ENTRY.replace(".", "/") + ".py",
)
SLIDE_REQUIREMENTS = (
    "openslide-python==1.4.3",
    "openslide-bin==4.0.1.2",
    "pillow==12.1.1",
)


def frozen_helper() -> dict[str, str]:
    command = ["git", "show", f"{FROZEN_COMMIT}:{FROZEN_HELPER}"]
    return {FROZEN_HELPER: subprocess.check_output(command, cwd=ROOT, text=True)}


def job_name(shard: int) -> str:
    return f"mammaprint-e584-laplacian-s{shard:02d}-20261211"


def render_shard(shard: int, shards: int = SHARDS) -> dict:
    filename, source, checksum = FILES["reference_roster"]
    config = {
        "reference_roster": {"path": f"/fit-input/{filename}", "sha256": checksum},
        "selection": {
            "uri": SELECTION_URI,
            "manifest_sha256": MANIFEST_SHA256,
            "digest": SELECTION_DIGEST,
        },
    }
    config_text = json.dumps(config, sort_keys=True)
    payload, payload_sha = _package_payload(
        SOURCES, config_text, extra_files=frozen_helper()
    )
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys(
        (*REQUIREMENTS, *POOL_REQUIREMENTS, *SLIDE_REQUIREMENTS)
    ):
        worker.extend(("--with", requirement))
    state = f"/split-output/{OUTPUT}/shard-{shard:02d}"
    worker.extend(
        (
            "python", "-m", ENTRY,
            "--config", CONFIG_NAME,
            "--shard", str(shard),
            "--shards", str(shards),
            "--state", state,
            "--scratch", SCRATCH,
            "--workers", CPU,
        )
    )
    settings = _cpu_settings("1", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    name = job_name(shard)
    if len(name) > 61 or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", name):
        raise ValueError("Invalid Kubernetes job name")
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "stage": "e584-stage1-laplacian-variance",
        PREFIX + "scope": "l1-cm5-residual90-train-val-tiles-no-labels-no-test",
        PREFIX + "shard": f"{shard}/{shards}",
        PREFIX + "source-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(config_text.encode()).hexdigest(),
        PREFIX + "selection-uri": SELECTION_URI,
        PREFIX + "selection-digest": SELECTION_DIGEST,
        PREFIX + "output-root": f"{PROJECT_ROOT}/{OUTPUT}/shard-{shard:02d}",
        PREFIX + "mlflow-experiment": "3",
        PREFIX + "dataset-card": "configs/data/features/laplacian_variance_l1_cm5_residual90.yaml",
    }
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        name,
        annotations,
        {"cpu": CPU, "memory": MEMORY},
        settings,
        _worker_bootstrap(worker, payload_sha, SCRATCH),
        None,
        "e584-laplacian",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"].append(
        {"name": "wsi", "persistentVolumeClaim": {"claimName": "data-ro", "readOnly": True}}
    )
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": source,
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": "/split-output",
            "subPath": "mammaprint/magnification-mask-screen",
        },
        {"name": "wsi", "mountPath": "/mnt/data", "readOnly": True},
        {
            "name": "results",
            "mountPath": SOURCE_ROOTS[1],
            "subPath": SOURCE_ROOTS[1].removeprefix("/mnt/projects/"),
            "readOnly": True,
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    assert job["metadata"]["namespace"] == NAMESPACE
    return job


def render(shards: int = SHARDS) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "List",
        "items": [render_shard(shard, shards) for shard in range(shards)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="Write the manifest list to this path")
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
