"""Render the CPU-only cached CM5 scale-fusion comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

from scripts.ml.render_l1_or_validation_job import WORKER_PATHS
from scripts.ml.render_magnification_mask_gp_jobs import _validate_input
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    REQUIREMENTS,
    _cpu_manifest,
    _cpu_settings,
    _mounted_path,
    _package_payload,
    _worker_bootstrap,
)


EXPERIMENTS = {
    "fusion": "screen_cm5_scale_fusion",
    "coverage": "screen_cm5_tile_coverage",
}


def render_job(path: Path, experiment: str = "fusion") -> dict:
    module = EXPERIMENTS[experiment]
    name = f"cm5-{experiment}"
    output = f"/results/mask-cpu-experiment-loop/20261204/{name}"
    raw = path.read_text()
    config = json.loads(raw)
    source = config["source"]
    _mounted_path(source["root"], PurePosixPath("/results"), "Pooled baseline inputs")
    for spec in (config["reference_roster"], *config["cm5"].values()):
        _validate_input(spec["path"], spec["sha256"], "Development artifact")
    payload, sha = _package_payload((*WORKER_PATHS, f"scripts/ml/{module}.py"), raw)
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for package in REQUIREMENTS:
        worker.extend(("--with", package))
    worker.extend(
        (
            "python",
            "-m",
            f"scripts.ml.{module}",
            "--config",
            CONFIG_NAME,
            "--output",
            output,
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
        "mammaprint.rationai.org/stage": "cm5-scale-fusion"
        if experiment == "fusion"
        else name,
        "mammaprint.rationai.org/output-root": output,
    }
    compute = {"cpu": "4", "memory": "8Gi"}
    return _cpu_manifest(
        f"mammaprint-{name}-cpu-20261204",
        annotations,
        compute | {"ephemeral-storage": "5Gi"},
        _cpu_settings("1", payload, mlflow=False),
        _worker_bootstrap(worker, sha, f"/scratch/{name}", None),
        None,
        name,
        resource_limits=compute,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="fusion")
    args = parser.parse_args()
    print(json.dumps(render_job(args.config, args.experiment), indent=2))


if __name__ == "__main__":
    main()
