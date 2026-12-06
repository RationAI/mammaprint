"""Render the L1 and L2 training-only nested-mask Jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_magnification_mask_extended_jobs import (
    SEARCH,
    VALIDATION,
    validate_file,
)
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


ROOT = f"{OUTPUT_BASE}/20261204-nested-gp"
MODULE = "scripts.ml.run_magnification_mask_nested_gp"
RESOURCES = {1: ("24Gi", "56Gi"), 2: ("40Gi", "166Gi")}


def render(config_path: Path, level: int) -> dict:
    raw = config_path.read_bytes()
    config = json.loads(raw)
    if (
        config["output_root"] != ROOT
        or set(config["levels"]) != {"1", "2"}
        or "validation" in config
    ):
        raise ValueError("Expected the training-only L1/L2 nested-GP lock")
    spec = config["nested"]
    if (
        spec["training_slides"],
        spec["outer_folds"],
        spec["batches"],
        spec["random_repeats"],
    ) != (1428, 5, 12, 5):
        raise ValueError(
            "Unexpected roster, nested search budget, or number of controls"
        )
    _validate_input(config["mapping_path"], config["mapping_sha256"], "Mapping")
    validate_file(config["reference_roster"], "Grouped training roster")
    for settings in config["levels"].values():
        if set(settings["tissue"]) != {"train"} or not settings["tissue"][
            "train"
        ].startswith("mlflow-artifacts:/"):
            raise ValueError("Only frozen training tile archives are supported")
        validate_file(settings["cm5_pool"], "Archived CM5 features")
    files = tuple(
        module.replace(".", "/") + ".py" for module in (VALIDATION, SEARCH, MODULE)
    )
    payload, payload_hash = _package_payload((*WORKER_PATHS, *files), raw.decode())
    ram, disk = RESOURCES[level]
    compute = {"cpu": "16", "memory": ram}
    phase = "nested-gp"
    annotations = {
        "mammaprint.rationai.org/target-context": CONTEXT,
        "mammaprint.rationai.org/source-payload-sha256": payload_hash,
        "mammaprint.rationai.org/input-config-sha256": hashlib.sha256(raw).hexdigest(),
        "mammaprint.rationai.org/stage": phase,
        "mammaprint.rationai.org/output-root": ROOT,
    }
    scratch = f"/scratch/{phase}"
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
            f"{ROOT}/l{level}",
        )
    )
    bootstrap = _worker_bootstrap(
        worker,
        payload_hash,
        scratch,
        (config["mapping_path"], config["mapping_sha256"]),
    )
    return _cpu_manifest(
        f"mammaprint-mask-nested-gp-l{level}-20261204",
        annotations,
        compute | {"ephemeral-storage": disk},
        _cpu_settings("1", payload, mlflow=True),
        bootstrap,
        None,
        phase,
        resource_limits=compute,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--level", type=int, required=True, choices=(1, 2))
    args = parser.parse_args()
    print(json.dumps(render(args.config, args.level), indent=2))


if __name__ == "__main__":
    main()
