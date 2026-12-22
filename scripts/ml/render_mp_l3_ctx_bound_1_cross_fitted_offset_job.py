"""Render the MP-L3-CTX-BOUND-1 cross-fitted offset CPU Job. Never submits it."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml

from scripts.ml.render_cm5_followup_job import CPU_TORCH_WHEEL, RUN_DIR
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


JOB = "mammaprint-mp-l3-ctx-bound-1-cross-fitted-offset"
ENTRY = "scripts.ml.run_mp_l3_ctx_bound_1_cross_fitted_offset"
DATASET_CARD = "configs/data/derived/l3_broad_context.yaml"
ORIGINAL_CARD = "configs/data/derived/l3_epithelial_context_pools.yaml"
OUTPUT = "/results/l3-context-cpu/mp-l3-ctx-bound-1"
PREFIX = "mammaprint.rationai.org/"
# The original Job without its ephemeral-storage request.
RESOURCES = {"cpu": "4", "memory": "8Gi"}


def mounted(path: str) -> str:
    """Map a card path to the project volume as the original Job mounts it."""
    root = "/mnt/projects/mammaprint/"
    if not path.startswith(root):
        raise ValueError(f"Expected a path below {root}")
    return "/results/" + path.removeprefix(root)


def published(sha: str, label: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", str(sha)):
        raise ValueError(f"{label} is not published: {sha}")
    return sha


def render(root: Path = ROOT) -> dict:
    root = Path(root)
    dataset, original = (
        yaml.safe_load((root / card).read_text(encoding="utf-8"))
        for card in (DATASET_CARD, ORIGINAL_CARD)
    )
    if original["parent_manifest_sha256"] != dataset["manifest_sha256"]:
        raise ValueError("The original run used a different context dataset")
    artifacts = original["artifacts"]
    config = {
        "dataset": mounted(dataset["artifact_root"]),
        "manifest_sha256": published(dataset["manifest_sha256"], "The context dataset"),
        # Pinned by the dataset manifest.
        "inputs": f"{RUN_DIR}/inputs.json",
        "original": mounted(original["artifact_root"]),
        "artifacts": {
            artifacts[key]["file"]: published(artifacts[key]["sha256"], key)
            for key in ("predictions", "fitted_heads", "comparison_results")
        },
    }
    config_text = json.dumps(config, sort_keys=True)
    payload, payload_sha = _package_payload(_minimal_package(ENTRY, root), config_text)
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in (
        *REQUIREMENTS,
        "threadpoolctl==3.6.0",
        f"torch @ {CPU_TORCH_WHEEL}",
    ):
        worker.extend(("--with", requirement))
    worker.extend(("python", "-m", ENTRY, "--config", CONFIG_NAME, "--output", OUTPUT))
    job = _cpu_manifest(
        JOB,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX + "scope": "mp-l3-ctx-bound-1-broad-context-dev-only",
            PREFIX + "rerun-of": original["comparison"]["job"],
            PREFIX + "source-payload-sha256": payload_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "output": OUTPUT,
        },
        RESOURCES,
        _cpu_settings("2", payload, mlflow=False),
        _worker_bootstrap(worker, payload_sha, "/scratch/artifacts"),
        None,
        JOB.removeprefix("mammaprint-"),
    )
    # The pinned torch wheel is x86-64 only.
    job["spec"]["template"]["spec"]["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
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
