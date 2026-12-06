"""Render the CPU Job for the locked L1 OR validation comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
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


JOB_NAME = "mammaprint-mask-l1-or-val-20261204"
OUTPUT_ROOT = f"{OUTPUT_BASE}/20261204-gp-validation"
WORKER_PATHS = (
    *COMMON,
    "ml/__init__.py",
    "ml/ridge_screening.py",
    "scripts/ml/fit_magnification_mask_screen.py",
    "scripts/ml/pool_magnification_masks.py",
    "scripts/ml/pool_l1_or_validation.py",
    "scripts/ml/run_l1_or_validation.py",
)


def _read_config(
    path: Path, *, output_root: str = OUTPUT_ROOT, reference_key: str = "gp_cv"
) -> tuple[str, dict]:
    content = path.read_bytes().decode("utf-8")
    config = json.loads(content)
    if config["output_root"] != output_root:
        raise ValueError(f"Output root must be {output_root}")
    level = config["level"]
    if type(level["number"]) is not int or level["number"] != 1:
        raise ValueError("The validation lock must be for L1")
    tissue = level["tissue"]
    if set(tissue) != {"train", "val"} or any(
        not uri.startswith("mlflow-artifacts:/") for uri in tissue.values()
    ):
        raise ValueError(
            "The L1 lock must pin training and validation tissue artifacts"
        )
    _validate_input(config["mapping_path"], config["mapping_sha256"], "Mapping")
    for label, item in (
        ("Locked roster", config["reference_roster"]),
        ("Reference results", config[reference_key]),
        ("CM5 predictions", config["cm5"]["predictions"]),
        ("CM5 ranking", config["cm5"]["ranking"]),
    ):
        _validate_input(item["path"], item["sha256"], label)
    return content, config


def render_job(config_path: Path) -> dict:
    content, config = _read_config(config_path)
    payload, payload_hash = _package_payload(WORKER_PATHS, content)
    settings = _cpu_settings("1", payload, mlflow=True)
    compute = {"cpu": "4", "memory": "12Gi"}
    requests = compute | {"ephemeral-storage": "8Gi"}
    annotations = {
        "mammaprint.rationai.org/target-context": CONTEXT,
        "mammaprint.rationai.org/source-payload-sha256": payload_hash,
        "mammaprint.rationai.org/input-config-sha256": hashlib.sha256(
            content.encode()
        ).hexdigest(),
        "mammaprint.rationai.org/stage": "l1-or-validation",
        "mammaprint.rationai.org/output-root": OUTPUT_ROOT,
        "mammaprint.rationai.org/level": "1",
    }
    scratch = "/scratch/l1-or-validation"
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in (*REQUIREMENTS, *POOL_REQUIREMENTS):
        worker.extend(("--with", requirement))
    worker.extend(
        (
            "python",
            "-m",
            "scripts.ml.run_l1_or_validation",
            "--config",
            CONFIG_NAME,
            "--scratch",
            scratch,
            "--output",
            OUTPUT_ROOT,
            "--workers",
            compute["cpu"],
        )
    )
    bootstrap = _worker_bootstrap(
        worker,
        payload_hash,
        scratch,
        (config["mapping_path"], config["mapping_sha256"]),
    )
    return _cpu_manifest(
        JOB_NAME,
        annotations,
        requests,
        settings,
        bootstrap,
        None,
        "l1-or-validation",
        resource_limits=compute,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(render_job(args.config), indent=2))


if __name__ == "__main__":
    main()
