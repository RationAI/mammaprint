"""Render the single CPU validation-only CM5 cutoff sensitivity job."""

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


STAGE = "cm5-cutoff-sensitivity"
NAME = "mammaprint-cm5-cutoff-sensitivity-20261205"
OUTPUT = f"{OUTPUT_BASE}/20261205-{STAGE}"
ROSTER = f"{OUTPUT_BASE}/20261204/report/roster.csv"
MODULE = "scripts.ml.pool_cm5_cutoff_sensitivity"
ROOTS = {"2": f"{OUTPUT_BASE}/20261204/l2", "4": f"{OUTPUT_BASE}/20261204-followup/l4"}
SOURCES = {
    "2": (
        "8134ea19af804e8aaf51680157575cf2/artifacts/l2_tissue_only_mask_embed_val",
        "b1bbbdccf7d44de7814fe7a0dae95507/artifacts/mou_2_224_all_masks_threshold_scan",
        "698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask",
    ),
    "4": (
        "9be7148759d946e68c64f2a0a498c3ab/artifacts/embeddings_val",
        "7b42bd32da7044eb89d88a3be3a29511/artifacts/mou_4_224_all_masks_threshold_scan",
        "b02182a7b72241b184970623aadc1fbd/artifacts/mou_4_224_cancer_mask",
    ),
}


def validate(config):
    if (
        set(config)
        != {"output_root", "reference_roster", "validation_slides", "levels"}
        or config["output_root"] != OUTPUT
        or config["validation_slides"] != 304
        or config["levels"].keys() != ROOTS.keys()
    ):
        raise ValueError("The experiment requires the fixed L2/L4 validation scope")
    roster = config["reference_roster"]
    if roster["path"] != ROSTER:
        raise ValueError("Unexpected roster source")
    _validate_input(roster["path"], roster["sha256"], "roster")
    uri_prefix = "mlflow-artifacts:/3/"
    for level, spec in config["levels"].items():
        tissue, scores, geometry = SOURCES[level]
        if (
            set(spec) != {"tissue", "scores", "cm5_geometry", "reference_pool"}
            or spec["tissue"]["artifact_uri"] != uri_prefix + tissue
            or spec["tissue"]["files"] != 305
            or spec["scores"]["uri"] != uri_prefix + scores
            or spec["cm5_geometry"]["uri"] != uri_prefix + geometry
        ):
            raise ValueError(f"Unexpected source for L{level}")
        for key, name in (("manifest", "manifest.json"), ("pooled", "pooled.npz")):
            ref = spec["reference_pool"][key]
            if ref["path"] != f"{ROOTS[level]}/{name}":
                raise ValueError(f"Unexpected reference pool for L{level}")
            _validate_input(ref["path"], ref["sha256"], f"L{level} {key}")


def render(config_path: Path):
    content = config_path.read_text(encoding="utf-8")
    config = json.loads(content)
    validate(config)
    payload, payload_hash = _package_payload(
        (
            *COMMON,
            "scripts/ml/pool_magnification_masks.py",
            "scripts/ml/pool_l4_cm5_count_match.py",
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
