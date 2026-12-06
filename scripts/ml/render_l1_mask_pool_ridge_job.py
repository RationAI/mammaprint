"""Render the reviewable, development-only L1 mask-pool ridge CPU Job."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.ml.render_magnification_mask_gp_jobs import _validate_input
from scripts.ml.render_magnification_mask_screen_jobs import (
    COMMON,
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


JOB_NAME = "mammaprint-l1-mask-pool-ridge-20261205"
OUTPUT_ROOT = f"{OUTPUT_BASE}/20261205-l1-mask-pool-ridge"
WORKER_FILES = (
    *COMMON,
    "ml/__init__.py",
    "ml/ridge_screening.py",
    "scripts/ml/fit_magnification_mask_screen.py",
    "scripts/ml/pool_magnification_masks.py",
    "scripts/ml/run_l1_mask_pool_ridge.py",
)


def render(config_path: Path) -> dict:
    content = config_path.read_text(encoding="utf-8")
    config = json.loads(content)
    if config["output_root"] != OUTPUT_ROOT:
        raise ValueError(f"Expected output root {OUTPUT_ROOT}")
    if config["counts"] != [1428, 304] or config["embedding_width"] != 2560:
        raise ValueError("Expected the locked development cohort and Virchow2 width")
    if config["policy"] != {
        "epithelium_threshold": 0.75,
        "cancer_threshold": 0.86,
        "radius_um": 0,
    }:
        raise ValueError("Expected fixed L1 thresholds and zero radius")
    if config["random_seeds"] != list(range(20261205, 20261210)):
        raise ValueError("Expected five predeclared count-matched random seeds")
    mapping = config["mapping_path"], config["mapping_sha256"]
    _validate_input(*mapping, "Canonical mapping")
    for item in ("reference_roster", "l2_cm5_cache", "locked_validation"):
        entry = config[item]
        _validate_input(entry["path"], entry["sha256"], item)
    if set(config["l1_tissue"]) != {"train", "val"}:
        raise ValueError("L1 archives must be restricted to train and validation")
    for split, entry in config["l1_tissue"].items():
        if entry["uri"] != (
            "mlflow-artifacts:/3/a909bfd70077477a95f1d9d93128c3c5"
            f"/artifacts/tissue_only/embeddings_{split}"
        ) or not re.fullmatch(r"[a-f0-9]{64}", entry["inventory_sha256"]):
            raise ValueError(f"Expected pinned L1 tissue inventory for {split}")

    payload, payload_hash = _package_payload(WORKER_FILES, content)
    scratch = "/scratch/l1-mask-pool-ridge"
    resources = {"cpu": "4", "memory": "12Gi"}
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for dependency in (*REQUIREMENTS, *POOL_REQUIREMENTS, "threadpoolctl==3.6.0"):
        command.extend(("--with", dependency))
    command.extend(
        (
            "python",
            "-m",
            "scripts.ml.run_l1_mask_pool_ridge",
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
        prefix + "stage": "l1-mask-pool-ridge",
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
        "l1-mask-pool-ridge",
        resource_limits=resources,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.config), indent=2))


if __name__ == "__main__":
    main()
