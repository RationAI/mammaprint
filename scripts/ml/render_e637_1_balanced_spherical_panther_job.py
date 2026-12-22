"""Render the E637-1 block-balanced spherical PANTHER C=24 CPU Job. Never submits it."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

from scripts.ml import render_e637_h1_panther_geometry_kernels_job as e637
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
    _package_payload,
)


JOB = "mammaprint-e637-1-balanced-spherical-panther-r2"
ENTRY = "scripts.ml.run_e637_1_balanced_spherical_panther"
E637_RESULTS = "outputs/experiment-overview/evidence/e637-h1-panther-geometry-kernels-results-20261212.json"
PREFIX = e637.PREFIX


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected {old!r} exactly once in the E637 command")
    return text.replace(old, new)


def render(root: Path = ROOT) -> dict:
    """Rebuild the E637 Job with the balanced worker and the E637 replay metrics."""
    root = Path(root)
    job = e637.render(root)
    container = job["spec"]["template"]["spec"]["containers"][0]
    setting = next(item for item in container["env"] if item["name"] == PAYLOAD_ENV)
    archived = base64.b64decode(setting["value"], validate=True)
    config = json.loads(json.loads(gzip.decompress(archived))[CONFIG_NAME])

    results_bytes = (root / E637_RESULTS).read_bytes()
    results = json.loads(results_bytes)
    if results["experiment"] != "E637":
        raise ValueError("Expected the archived E637 results")
    for scope, inventory in config["archive"]["inventory"].items():
        if results["archive_inputs"][scope] != inventory:
            raise ValueError(f"E637 used a different {scope} archive")
    config["witness"]["e637"] = {
        cohort: {
            arm: {m: metrics[m] for m in ("auroc", "index_mae")}
            for arm, metrics in results["cohorts"][cohort]["arm_metrics"].items()
        }
        for cohort in ("grouped_oof_1428", "validation_304")
    }

    config_text = json.dumps(config, sort_keys=True)
    setting["value"], payload_sha = _package_payload(
        _minimal_package(ENTRY, root), config_text
    )
    command = container["args"][0]
    command = replace_once(command, hashlib.sha256(archived).hexdigest(), payload_sha)
    command = replace_once(command, f"-m {e637.ENTRY} ", f"-m {ENTRY} ")
    command = replace_once(
        command, "E637 PANTHER geometry/kernel worker", "E637-1 worker"
    )
    container["args"] = [replace_once(command, e637.JOB, JOB)]
    container["name"] = JOB.removeprefix("mammaprint-")
    job["metadata"]["name"] = JOB
    job["spec"]["template"]["metadata"]["labels"]["app"] = JOB
    job["metadata"]["annotations"] |= {
        PREFIX + "scope": "e637-1-h1-panther-c24-balanced-spherical-dev-only",
        PREFIX + "rerun-of": e637.JOB,
        PREFIX + "e637-results-sha256": hashlib.sha256(results_bytes).hexdigest(),
        PREFIX + "source-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
    }
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="Write the manifest to this path")
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
