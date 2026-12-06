"""Render the CPU Job that calibrates the frozen L1 OR and L2 decision cutoffs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.ml.render_l1_mask_pool_ridge_job import WORKER_FILES
from scripts.ml.render_magnification_mask_gp_jobs import _validate_input
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    OUTPUT_BASE,
    POOL_REQUIREMENTS,
    REQUIREMENTS,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


JOB_NAME = "mammaprint-l1-mask-pool-cutoffs-20261205"
OUTPUT_ROOT = f"{OUTPUT_BASE}/20261205-l1-mask-pool-cutoffs"
TRAIN_URI = (
    "mlflow-artifacts:/3/a909bfd70077477a95f1d9d93128c3c5"
    "/artifacts/tissue_only/embeddings_train"
)


def render(config_path: Path) -> dict:
    content = config_path.read_text(encoding="utf-8")
    config = json.loads(content)
    if (
        config["output_root"] != OUTPUT_ROOT
        or config["counts"] != [1428, 304]
        or config["embedding_width"] != 2560
        or config["cv_folds"] != 5
    ):
        raise ValueError("Expected the fixed output path, cohort, and training folds")
    if config["policy"] != {
        "epithelium_threshold": 0.75,
        "cancer_threshold": 0.86,
        "radius_um": 0,
    }:
        raise ValueError("Expected the fixed L1 mask thresholds and zero radius")
    if config["alphas"] != {"l2_cm5_locked": 100, "l2_cm5_plus_pooled_l1_or": 1000}:
        raise ValueError("Expected both frozen ridge penalties")
    train = config["l1_training_tissue"]
    if train["uri"] != TRAIN_URI or not re.fullmatch(
        r"[a-f0-9]{64}", train["inventory_sha256"]
    ):
        raise ValueError("L1 bags must use the pinned training-only archive")
    mapping = config["mapping_path"], config["mapping_sha256"]
    _validate_input(*mapping, "Canonical mapping")
    for item in (
        "reference_roster",
        "l2_cm5_cache",
        "archived_heads",
        "archived_validation",
    ):
        entry = config[item]
        _validate_input(entry["path"], entry["sha256"], item)

    paths = (*WORKER_FILES, "scripts/ml/run_l1_mask_pool_cutoffs.py")
    payload, payload_hash = _package_payload(paths, content)
    scratch = "/scratch/l1-mask-pool-cutoffs"
    resources = {"cpu": "4", "memory": "12Gi"}
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for dependency in (*REQUIREMENTS, *POOL_REQUIREMENTS, "threadpoolctl==3.6.0"):
        command.extend(("--with", dependency))
    command.extend(
        (
            "python",
            "-m",
            "scripts.ml.run_l1_mask_pool_cutoffs",
            "--config",
            CONFIG_NAME,
            "--scratch",
            scratch,
            "--workers",
            resources["cpu"],
        )
    )
    prefix = "mammaprint.rationai.org/"
    annotations = {
        prefix + "target-context": CONTEXT,
        prefix + "stage": "l1-mask-pool-cutoffs",
        prefix + "source-payload-sha256": payload_hash,
        prefix + "input-config-sha256": hashlib.sha256(content.encode()).hexdigest(),
        prefix + "output-root": OUTPUT_ROOT,
    }
    return _cpu_manifest(
        JOB_NAME,
        annotations,
        resources | {"ephemeral-storage": "10Gi"},
        _cpu_settings("1", payload, mlflow=True),
        _worker_bootstrap(command, payload_hash, scratch, mapping),
        None,
        "l1-mask-pool-cutoffs",
        resource_limits=resources,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.config), indent=2))


if __name__ == "__main__":
    main()
