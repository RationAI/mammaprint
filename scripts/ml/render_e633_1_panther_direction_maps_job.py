"""Render the E633-1 PANTHER C=24 prototype direction maps CPU Job. Never submits it."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import re
from pathlib import Path

from scripts.ml import render_e633_h1_panther_xopat_maps_job as e633
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
    _package_payload,
)


JOB = "mammaprint-e633-1-panther-direction-maps-r2"
ENTRY = "scripts.ml.run_e633_1_panther_direction_maps"
E633_RESULTS = "outputs/experiment-overview/evidence/e633-h1-panther-xopat-maps-results-20261212.json"
PREFIX = e633.PREFIX


def replace_exactly(text: str, old: str, new: str, count: int = 1) -> str:
    if text.count(old) != count:
        raise ValueError(f"Expected {old!r} {count} times in the E633 command")
    return text.replace(old, new)


def render(root: Path = ROOT) -> dict:
    """Rebuild the E633 Job with the direction worker and the E633 replay values."""
    root = Path(root)
    job = e633.render(root)
    container = job["spec"]["template"]["spec"]["containers"][0]
    setting = next(item for item in container["env"] if item["name"] == PAYLOAD_ENV)
    archived = base64.b64decode(setting["value"], validate=True)
    config = json.loads(json.loads(gzip.decompress(archived))[CONFIG_NAME])

    results_bytes = (root / E633_RESULTS).read_bytes()
    results = json.loads(results_bytes)
    if results["experiment"] != "E633":
        raise ValueError("Expected the archived E633 results")
    if not re.fullmatch(r"[0-9a-f]{32}", results["mlflow_run_id"]):
        raise ValueError("The E633 gallery run ID is pending")
    config["e633"] = {
        key: results[key]
        for key in ("mlflow_run_id", "e621_oof_auroc", "prototype_ranking")
    }

    config_text = json.dumps(config, sort_keys=True)
    setting["value"], payload_sha = _package_payload(
        _minimal_package(ENTRY, root), config_text
    )
    command = container["args"][0]
    for old, new, count in (
        (hashlib.sha256(archived).hexdigest(), payload_sha, 1),
        (f"-m {e633.ENTRY} ", f"-m {ENTRY} ", 1),
        ("E633 PANTHER xOpat maps worker", "E633-1 worker", 1),
        (e633.JOB, JOB, 2),
    ):
        command = replace_exactly(command, old, new, count)
    container["args"] = [command]
    container["name"] = JOB.removeprefix("mammaprint-")
    job["metadata"]["name"] = JOB
    job["spec"]["template"]["metadata"]["labels"]["app"] = JOB
    annotations = job["metadata"]["annotations"]
    annotations |= {
        PREFIX + "scope": "e633-1-h1-panther-c24-prototype-direction-maps-train-only",
        PREFIX + "rerun-of": e633.JOB,
        PREFIX + "e633-results-sha256": hashlib.sha256(results_bytes).hexdigest(),
        PREFIX + "source-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "output-root": replace_exactly(
            annotations[PREFIX + "output-root"], e633.JOB, JOB
        ),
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
