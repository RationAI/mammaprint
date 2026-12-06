"""Render the fixed soft-OR comparison with the existing validation worker envelope."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_l1_or_validation_job import WORKER_PATHS, _read_config
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    REQUIREMENTS,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


OUTPUT = "/results/mask-cpu-experiment-loop/20261204/l1-soft-or"


def render_job(path: Path) -> dict:
    raw, config = _read_config(
        path, output_root=OUTPUT, reference_key="hard_predictions"
    )
    payload, sha = _package_payload(
        (*WORKER_PATHS, "scripts/ml/screen_l1_soft_or.py"), raw
    )
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for package in (*REQUIREMENTS, *POOL_REQUIREMENTS):
        worker.extend(("--with", package))
    scratch = "/scratch/l1-soft-or"
    worker.extend(
        (
            "python",
            "-m",
            "scripts.ml.screen_l1_soft_or",
            "--config",
            CONFIG_NAME,
            "--output",
            OUTPUT,
            "--scratch",
            scratch,
            "--workers",
            "4",
        )
    )
    annotations = {
        "mammaprint.rationai.org/target-context": CONTEXT,
        "mammaprint.rationai.org/source-payload-sha256": sha,
        "mammaprint.rationai.org/input-config-sha256": hashlib.sha256(
            raw.encode()
        ).hexdigest(),
        "mammaprint.rationai.org/stage": "l1-soft-or",
        "mammaprint.rationai.org/output-root": OUTPUT,
    }
    compute = {"cpu": "4", "memory": "12Gi"}
    return _cpu_manifest(
        "mammaprint-l1-soft-or-cpu-20261204",
        annotations,
        compute | {"ephemeral-storage": "8Gi"},
        _cpu_settings("1", payload, mlflow=True),
        _worker_bootstrap(
            worker, sha, scratch, (config["mapping_path"], config["mapping_sha256"])
        ),
        None,
        "l1-soft-or",
        resource_limits=compute,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    print(json.dumps(render_job(parser.parse_args().config), indent=2))


if __name__ == "__main__":
    main()
