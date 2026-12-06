"""Render development-only CPU Jobs for the L1 and L2 mask GP search."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

from scripts.ml.render_magnification_mask_screen_jobs import (
    COMMON,
    CONFIG_NAME,
    CONTEXT,
    OUTPUT_BASE,
    POOL_REQUIREMENTS,
    REQUIREMENTS,
    _cpu_manifest,
    _cpu_settings,
    _mounted_path,
    _package_payload,
    _worker_bootstrap,
)


OUTPUT_ROOT = f"{OUTPUT_BASE}/20261204-gp"
GP_MODULE = "scripts.ml.run_magnification_mask_gp"
WORKER_PATHS = (
    *COMMON,
    "ml/__init__.py",
    "ml/ridge_screening.py",
    "scripts/ml/fit_magnification_mask_screen.py",
    "scripts/ml/pool_magnification_masks.py",
    "scripts/ml/magnification_mask_gp.py",
    "scripts/ml/run_magnification_mask_gp.py",
)
# The staged training archives are 41.35 GiB at L1 and 144.67 GiB at L2.
RESOURCES = {
    1: {"memory": "12Gi", "ephemeral-storage": "56Gi"},
    2: {"memory": "16Gi", "ephemeral-storage": "166Gi"},
}
PROJECT_MOUNT = PurePosixPath("/results")


def _validate_input(path: str, checksum: str, label: str) -> None:
    _mounted_path(path, PROJECT_MOUNT, label)
    if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError(f"{label} must have a lowercase SHA-256 digest")


def _load_config(path: Path) -> tuple[str, dict]:
    content = path.read_bytes().decode("utf-8")
    config = json.loads(content)
    if config["output_root"] != OUTPUT_ROOT:
        raise ValueError(f"Output root must be {OUTPUT_ROOT}")
    levels = config["levels"]
    if set(levels) != {"1", "2"}:
        raise ValueError("The GP lock must pin levels 1 and 2")
    for level, entry in levels.items():
        if set(entry["tissue"]) != {"train"} or not entry["tissue"]["train"].startswith(
            "mlflow-artifacts:/"
        ):
            raise ValueError(f"L{level} must pin only the training tissue artifact")
        if entry["scores"]["mode"] not in {"embedded", "scan"}:
            raise ValueError(f"Unexpected L{level} score source")
    _validate_input(config["mapping_path"], config["mapping_sha256"], "Mapping")
    reference = config["reference_roster"]
    _validate_input(reference["path"], reference["sha256"], "Locked roster")
    history = config["gp"]["training_history"]
    if not history:
        raise ValueError("The GP lock needs prior training trials")
    for entry in history:
        _validate_input(entry["cv_path"], entry["cv_sha256"], "Training CV history")
        _validate_input(entry["roster_path"], entry["roster_sha256"], "History roster")
    return content, config


def render_job(config_path: Path, level: int) -> dict:
    if level not in RESOURCES:
        raise ValueError("The GP search supports L1 and L2")
    content, config = _load_config(config_path)
    payload, payload_hash = _package_payload(WORKER_PATHS, content)
    settings = _cpu_settings("1", payload, mlflow=True)
    budget = RESOURCES[level]
    compute = {"cpu": "4", "memory": budget["memory"]}
    requests = compute | {"ephemeral-storage": budget["ephemeral-storage"]}
    annotations = {
        "mammaprint.rationai.org/target-context": CONTEXT,
        "mammaprint.rationai.org/source-payload-sha256": payload_hash,
        "mammaprint.rationai.org/input-config-sha256": hashlib.sha256(
            content.encode()
        ).hexdigest(),
        "mammaprint.rationai.org/stage": "gp-search",
        "mammaprint.rationai.org/output-root": OUTPUT_ROOT,
        "mammaprint.rationai.org/level": str(level),
    }
    scratch = "/scratch/gp"
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in (*REQUIREMENTS, *POOL_REQUIREMENTS):
        worker.extend(("--with", requirement))
    worker.extend(
        (
            "python",
            "-m",
            GP_MODULE,
            "--config",
            CONFIG_NAME,
            "--level",
            str(level),
            "--scratch",
            scratch,
            "--output",
            f"{OUTPUT_ROOT}/l{level}",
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
        f"mammaprint-mask-gp-l{level}-20261204",
        annotations,
        requests,
        settings,
        bootstrap,
        None,
        "mask-gp",
        resource_limits=compute,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--level", required=True, type=int, choices=sorted(RESOURCES))
    args = parser.parse_args()
    print(json.dumps(render_job(args.config, args.level), indent=2))


if __name__ == "__main__":
    main()
