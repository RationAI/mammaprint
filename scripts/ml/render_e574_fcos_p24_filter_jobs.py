"""Render the E574 stage-1 P24 mitosis-filtering CPU Jobs (8 shards). Never submits.

Each Job filters one round-robin shard of the 1,732 development slides (train + val
only, label-blind, NO test) and publishes its MLflow run in experiment 3. Record the
8 verified run IDs in ``configs/data/features/mitosis_fcos_x101_p24_filtered.yaml``
after completion; Stage 2 reads them from that card.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.ml.render_e629_fcos_group_a_job import _fcos_train_pins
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
from scripts.ml.run_e574_fcos_p24_filter_shards import (
    EPITHELIUM_ROOT,
    HEATMAP_URI,
    MANIFEST_SHA256,
    QC_MASKS_ROOT,
    SELECTION_DIGEST,
    SELECTION_URI,
    SOURCE_ROOTS,
    VAL_FCOS_RUN,
    VAL_FCOS_SUMMARY_BYTES,
    VAL_FCOS_SUMMARY_SHA256,
)


SHARDS = 8
CPU = "8"
MEMORY = "12Gi"
ENTRY = "scripts.ml.run_e574_fcos_p24_filter_shards"
CARD = "configs/data/features/mitosis_fcos_x101_p24_filtered.yaml"
MANIFEST = "outputs/experiment-overview/evidence/e574-fcos-p24-filter-shards.jobs.json"
PREFIX = "mammaprint.rationai.org/"
OUTPUT = "20261211-e574-fcos-p24-filtered"
PROJECT_ROOT = "/mnt/projects/mammaprint/magnification-mask-screen"
SCRATCH = "/scratch/e574"
SOURCES = (
    "preprocessing/__init__.py",
    "preprocessing/slide_statistics.py",
    "scripts/ml/magnification_mask_policies.py",
    ENTRY.replace(".", "/") + ".py",
)
SLIDE_REQUIREMENTS = (
    "openslide-python==1.4.3",
    "openslide-bin==4.0.1.2",
    "pillow==12.1.1",
)


def job_name(shard: int) -> str:
    return f"mammaprint-e574-p24-filter-s{shard:02d}-20261211-r2"


def render_shard(shard: int, shards: int = SHARDS, root: Path = ROOT) -> dict:
    filename, source, checksum = FILES["reference_roster"]
    train_runs, train_bytes, fcos_card_sha = _fcos_train_pins(root)
    config = {
        "reference_roster": {"path": f"/fit-input/{filename}", "sha256": checksum},
        "selection": {
            "uri": SELECTION_URI,
            "manifest_sha256": MANIFEST_SHA256,
            "digest": SELECTION_DIGEST,
        },
        "fcos": {
            "train_shard_runs": train_runs,
            "train_summary_bytes": train_bytes,
            "val_run_id": VAL_FCOS_RUN,
            "val_summary_bytes": VAL_FCOS_SUMMARY_BYTES,
            "val_summary_sha256": VAL_FCOS_SUMMARY_SHA256,
        },
        "heatmap_uri": HEATMAP_URI,
        "epithelium_root": EPITHELIUM_ROOT,
        "qc_masks_root": QC_MASKS_ROOT,
        "source_roots": list(SOURCE_ROOTS),
    }
    config_text = json.dumps(config, sort_keys=True)
    payload, payload_sha = _package_payload(SOURCES, config_text)
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys(
        (*REQUIREMENTS, *POOL_REQUIREMENTS, *SLIDE_REQUIREMENTS)
    ):
        worker.extend(("--with", requirement))
    state = f"/split-output/{OUTPUT}/shard-{shard:02d}"
    worker.extend(
        (
            "python",
            "-m",
            ENTRY,
            "--config",
            CONFIG_NAME,
            "--shard",
            str(shard),
            "--shards",
            str(shards),
            "--state",
            state,
            "--scratch",
            SCRATCH,
            "--workers",
            CPU,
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
        PREFIX + "stage": "e574-stage1-fcos-p24-filter-and-l0-sharpness",
        PREFIX + "scope": "fcos-p24-filter-l0-train-val-only-no-labels-no-test",
        PREFIX + "shard": f"{shard}/{shards}",
        PREFIX + "source-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "selection-uri": SELECTION_URI,
        PREFIX + "selection-digest": SELECTION_DIGEST,
        PREFIX + "card-sha256-mitosis-fcos": fcos_card_sha,
        PREFIX + "output-root": f"{PROJECT_ROOT}/{OUTPUT}/shard-{shard:02d}",
        PREFIX + "mlflow-experiment": "3",
        PREFIX + "dataset-card": CARD,
    }
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        name,
        annotations,
        {"cpu": CPU, "memory": MEMORY},
        settings,
        _worker_bootstrap(worker, payload_sha, SCRATCH),
        None,
        "e574-p24-filter",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"].append(
        {
            "name": "wsi",
            "persistentVolumeClaim": {"claimName": "data-ro", "readOnly": True},
        }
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
        {
            "name": "results",
            "mountPath": EPITHELIUM_ROOT,
            "subPath": EPITHELIUM_ROOT.removeprefix("/mnt/projects/"),
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": QC_MASKS_ROOT,
            "subPath": QC_MASKS_ROOT.removeprefix("/mnt/projects/"),
            "readOnly": True,
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    assert job["metadata"]["namespace"] == NAMESPACE
    return job


def render(shards: int = SHARDS, root: Path = ROOT) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "List",
        "items": [render_shard(shard, shards, root) for shard in range(shards)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help=f"Write {MANIFEST}")
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        (ROOT / MANIFEST).write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
