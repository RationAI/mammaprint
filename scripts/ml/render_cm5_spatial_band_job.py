"""Render the fixed validation-only CPU extraction of the CM5 cutoff band."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_cm5_cutoff_sensitivity_job import OUTPUT as E57_OUTPUT
from scripts.ml.render_cm5_cutoff_sensitivity_job import ROSTER, SOURCES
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


STAGE = "cm5-spatial-band"
NAME = "mammaprint-cm5-spatial-band-20261205"
OUTPUT = f"{OUTPUT_BASE}/20261205-{STAGE}"
MODULE = "scripts.ml.export_cm5_spatial_band"


def validate(config):
    if (
        set(config)
        != {
            "output_root",
            "reference_roster",
            "validation_slides",
            "levels",
            "e57_manifest",
        }
        or config["output_root"] != OUTPUT
        or config["validation_slides"] != 304
        or config["levels"].keys() != SOURCES.keys()
    ):
        raise ValueError("The experiment requires the fixed L2/L4 validation scope")
    for spec, expected, label in (
        (config["reference_roster"], ROSTER, "roster"),
        (config["e57_manifest"], f"{E57_OUTPUT}/manifest.json", "E57 output"),
    ):
        if spec["path"] != expected:
            raise ValueError(f"Unexpected {label} source")
        _validate_input(spec["path"], spec["sha256"], label)
    uri_prefix = "mlflow-artifacts:/3/"
    for level, spec in config["levels"].items():
        tissue, scores, _ = SOURCES[level]
        if (
            set(spec) != {"tissue", "scores"}
            or spec["tissue"]["artifact_uri"] != uri_prefix + tissue
            or spec["tissue"]["files"] != 305
            or spec["scores"]["uri"] != uri_prefix + scores
        ):
            raise ValueError(f"Unexpected source for L{level}")


def render(config_path: Path):
    content = config_path.read_text(encoding="utf-8")
    config = json.loads(content)
    validate(config)
    payload, payload_hash = _package_payload(
        (
            *COMMON,
            "scripts/ml/pool_magnification_masks.py",
            "scripts/ml/pool_l4_cm5_count_match.py",
            "scripts/ml/pool_cm5_cutoff_sensitivity.py",
            MODULE.replace(".", "/") + ".py",
        ),
        content,
    )
    scratch = f"/scratch/{STAGE}"
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for package in (*REQUIREMENTS, *POOL_REQUIREMENTS):
        command.extend(("--with", package))
    command.extend(
        (
            "python",
            "-m",
            MODULE,
            "--config",
            CONFIG_NAME,
            "--scratch",
            scratch,
            "--workers",
            "4",
        )
    )
    prefix = "mammaprint.rationai.org/"
    annotations = {
        prefix + "target-context": CONTEXT,
        prefix + "source-payload-sha256": payload_hash,
        prefix + "input-config-sha256": hashlib.sha256(content.encode()).hexdigest(),
        prefix + "stage": STAGE,
        prefix + "output-root": OUTPUT,
    }
    resources = {"cpu": "4", "memory": "12Gi"}
    return _cpu_manifest(
        NAME,
        annotations,
        resources | {"ephemeral-storage": "10Gi"},
        _cpu_settings("1", payload, mlflow=True),
        _worker_bootstrap(command, payload_hash, scratch),
        None,
        STAGE,
        resource_limits=resources,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.config), indent=2))


if __name__ == "__main__":
    main()
