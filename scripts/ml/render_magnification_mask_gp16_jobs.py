"""Render the 16-core GP Jobs without modifying the original worker or manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_magnification_mask_gp_jobs import WORKER_PATHS, _validate_input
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


OUTPUT_ROOT = f"{OUTPUT_BASE}/20261204-gp16"
MODULE = "scripts.ml.run_magnification_mask_gp16"
RESOURCES = {
    1: {"memory": "20Gi", "ephemeral-storage": "56Gi"},
    2: {"memory": "32Gi", "ephemeral-storage": "166Gi"},
}


def render_job(config_path: Path, level: int) -> dict:
    if level not in RESOURCES:
        raise ValueError("The 16-core search supports L1 and L2")
    raw = config_path.read_bytes()
    config = json.loads(raw)
    if config["output_root"] != OUTPUT_ROOT or set(config["levels"]) != {"1", "2"}:
        raise ValueError("Expected the distinct GP16 output root and L1/L2 input locks")
    _validate_input(config["mapping_path"], config["mapping_sha256"], "Mapping")
    roster = config["reference_roster"]
    _validate_input(roster["path"], roster["sha256"], "Locked roster")
    history = config["gp"]["training_history"]
    if len(history) != 2 or config["gp"]["batches"] != 2:
        raise ValueError("Expected two pinned histories and two search batches")
    for entry in history:
        _validate_input(entry["cv_path"], entry["cv_sha256"], "Training CV history")
        _validate_input(entry["roster_path"], entry["roster_sha256"], "History roster")
    for key, entry in config["levels"].items():
        if set(entry["tissue"]) != {"train"} or not entry["tissue"]["train"].startswith(
            "mlflow-artifacts:/"
        ):
            raise ValueError(f"L{key} must pin only the training tissue artifact")
        domain = config["gp"]["level_domains"][key]
        if (domain["gp_per_batch"], domain["sobol_per_batch"]) != (8, 2):
            raise ValueError(f"L{key} needs eight GP and two Sobol proposals per batch")
    payload, payload_hash = _package_payload(
        (*WORKER_PATHS, "scripts/ml/run_magnification_mask_gp16.py"),
        raw.decode("utf-8"),
    )
    compute = {"cpu": "16", "memory": RESOURCES[level]["memory"]}
    requests = compute | {"ephemeral-storage": RESOURCES[level]["ephemeral-storage"]}
    annotations = {
        "mammaprint.rationai.org/target-context": CONTEXT,
        "mammaprint.rationai.org/source-payload-sha256": payload_hash,
        "mammaprint.rationai.org/input-config-sha256": hashlib.sha256(raw).hexdigest(),
        "mammaprint.rationai.org/stage": "gp16-search",
        "mammaprint.rationai.org/output-root": OUTPUT_ROOT,
        "mammaprint.rationai.org/level": str(level),
    }
    scratch = "/scratch/gp16"
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in (*REQUIREMENTS, *POOL_REQUIREMENTS):
        worker.extend(("--with", requirement))
    worker.extend(
        (
            "python",
            "-m",
            MODULE,
            "--config",
            CONFIG_NAME,
            "--level",
            str(level),
            "--scratch",
            scratch,
            "--output",
            f"{OUTPUT_ROOT}/l{level}",
        )
    )
    bootstrap = _worker_bootstrap(
        worker,
        payload_hash,
        scratch,
        (config["mapping_path"], config["mapping_sha256"]),
    )
    return _cpu_manifest(
        f"mammaprint-mask-gp16-l{level}-20261204",
        annotations,
        requests,
        _cpu_settings("1", payload, mlflow=True),
        bootstrap,
        None,
        "mask-gp16",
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
