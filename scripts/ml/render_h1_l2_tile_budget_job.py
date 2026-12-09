"""Render the verified H1 L1/L2 tile-budget CPU Job offline."""

import base64
import gzip
import hashlib
import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import render_e526_accession_transfer_job as e526
from scripts.ml import render_e538_tiler_custody_job as e538
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-h1-l1-l2-tile-budget-20261208"
ENTRY = "scripts.ml.run_h1_l2_tile_budget_job"
FILES = (
    *e538.FILES,
    "preprocessing/embedding_selection.py",
    "scripts/ml/pool_tiling_values_matched.py",
    "scripts/ml/render_e85_e86_storage_local_fit.py",
    "scripts/ml/render_e85_tiling_values_matched_jobs.py",
    "scripts/ml/render_l1_cm5_encoder_fusion_job.py",
    "scripts/ml/render_magnification_mask_screen_jobs.py",
    "scripts/ml/run_h1_l2_tile_budget.py",
    ENTRY.replace(".", "/") + ".py",
)
TISSUE = (
    "mammaprint/embeddings/l2_tissue_embed/h_optimus_1/"
    "73eae5560d9850d978f7289a1585a91a90dd7cf1"
)


def package(config):
    members = {name: (ROOT / name).read_text(encoding="utf-8") for name in FILES}
    members[e492.CONFIG_NAME] = json.dumps(config, sort_keys=True)
    raw = gzip.compress(json.dumps(members, sort_keys=True).encode(), mtime=0)
    encoded = base64.b64encode(raw).decode("ascii")
    chunk_size = 72 * 1024
    parts = {
        f"{PAYLOAD_ENV}_{offset // chunk_size}": encoded[offset : offset + chunk_size]
        for offset in range(0, len(encoded), chunk_size)
    }
    if len(parts) > 4:
        raise ValueError("The fixed H1 source payload exceeds four environment chunks")
    return parts, hashlib.sha256(raw).hexdigest()


def render():
    mounts = {
        "/h1-l2-tissue": TISSUE,
        "/witness/training-input-receipt.json": f"{e526.FIT_PATH}/training-input-receipt.json",
        "/witness/fit-lock.json": f"{e526.WITNESS_PATH}/fit-lock.json",
        "/witness/e503-training.npz": f"{e526.WITNESS_PATH}/e503-training.npz",
    }
    for role in ("roster", "mapping", "l1-pool", "l1-manifest"):
        path, source = e492.SOURCE_MOUNTS[role]
        mounts[path] = source
    config = {
        "e90_pool": "/fit-input/l1-pooled.npz",
        "e90_manifest": "/fit-input/l1-manifest.json",
        "e492_training_receipt": "/witness/training-input-receipt.json",
        "e508_lock": "/witness/fit-lock.json",
        "e503_training": "/witness/e503-training.npz",
    }
    parts, digest = package(config)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in e492.REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(("python", "-m", ENTRY))
    settings = _cpu_settings("4", "", mlflow=False)
    settings.pop(PAYLOAD_ENV)
    settings.update(
        parts,
        HOME="/scratch",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
        PYTHONDONTWRITEBYTECODE="1",
    )
    job = _cpu_manifest(
        JOB,
        {
            "mammaprint.rationai.org/target-context": CONTEXT,
            "mammaprint.rationai.org/scope": "h1-cm5-tile-budget-training-oof-only",
            "mammaprint.rationai.org/source-payload-sha256": digest,
        },
        {"cpu": "4", "memory": "12Gi"},
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        None,
        "h1-tile-budget",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    pod["enableServiceLinks"] = False
    (container,) = pod["containers"]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {"name": "results", "mountPath": path, "subPath": source, "readOnly": True}
        for path, source in mounts.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
