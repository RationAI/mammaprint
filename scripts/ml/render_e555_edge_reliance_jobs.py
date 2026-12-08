"""Render the four E555-E558 edge-reliance CPU Jobs from a committed source snapshot.

E555 replays the frozen CM5-L2-Lin-Attn-Reg-s2 checkpoint with edge and quality
tile drops. E556-E558 retrain the same gated-attention recipe with an edge gate,
bounded tile outputs or edge-concept erasure. Every Job reads only the original
train and archived validation splits; the test split is never read.

Usage::

    python -m scripts.ml.render_e555_edge_reliance_jobs --source-commit <sha> \
        --output-dir outputs/experiment-overview/jobs/e555-e558
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path

from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _worker_bootstrap,
)


ENTRY = "scripts.ml.run_e555_edge_reliance"
WORKER = ENTRY.replace(".", "/") + ".py"
OUTPUT_BASE = "/results/e555-edge-reliance-20261208"
DATE = "20261208"
CPU_TORCH_WHEEL = (
    "https://download-r2.pytorch.org/whl/cpu/"
    "torch-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
    "#sha256=f82e2ae20c1545bb03997d1cc3143d94e14b800038669ee1aca45808a9acc338"
)
REQUIREMENTS = (
    "numpy==2.4.4",
    "scipy==1.17.1",
    "pyarrow==23.0.1",
    "pandas==2.3.3",
    "scikit-learn==1.8.0",
    "mlflow==3.10.1",
    "requests==2.33.1",
    f"torch @ {CPU_TORCH_WHEEL}",
)
INPUTS = {
    "mapping": {
        "path": "/results/data_mapping.csv",
        "sha256": "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286",
    },
    "embeddings": {
        "train": "mlflow-artifacts:/3/b88229631c214c8e8d1161ce5f2ef23b/artifacts/l2_cancer_mask_5_embed_train",
        "val": "mlflow-artifacts:/3/d47d498ad0524ad2b14a140779a66e4f/artifacts/l2_cancer_mask_5_embed_val",
    },
    "scores": {
        "uri": "mlflow-artifacts:/3/b1bbbdccf7d44de7814fe7a0dae95507/artifacts/mou_2_224_all_masks_threshold_scan",
        "sha256": {
            "slides.parquet": "c44ee28288123bcb80946db9c1b96aacc2932458cf730d5c23564ccee265a1ab",
            "tiles.parquet": "e0414be9a72fc2850807c32824aa294962a4608b7e2c64921d759a6fa14ea5d7",
        },
    },
    "checkpoint": {
        "uri": "mlflow-artifacts:/3/d8d6791360b44c5e8c0ca34db1e04817/artifacts/checkpoints/best/checkpoint.ckpt",
        "sha256": "361a73985e0e5a5d23373c9a90e38d496610625a022cf7d2f0de28301f4b8dca",
    },
}
COUNTS = {"train": 1428, "val": 304}
EDGE_UM = 200
SEEDS = [0, 1, 2]
# stage -> (experiment, command, arms, cpu, memory)
JOBS = {
    "e555-ablation": ("E555", "ablate", None, 4, "16Gi"),
    "e556-edge-gate": ("E556", "train", ["baseline", "edge_gate"], 12, "32Gi"),
    "e557-bounded-leverage": ("E557", "train", ["bounded"], 6, "24Gi"),
    "e558-edge-erasure": ("E558", "train", ["erased"], 6, "32Gi"),
}


def job_config(stage: str) -> dict:
    experiment, command, arms, _, _ = JOBS[stage]
    inputs = dict(INPUTS)
    if command == "train":
        inputs = {k: v for k, v in INPUTS.items() if k != "checkpoint"}
    config = {
        "experiment": experiment,
        "output_root": f"{OUTPUT_BASE}/{stage}",
        "counts": COUNTS if command == "train" else {"val": COUNTS["val"]},
        "inputs": inputs,
    }
    if command == "train":
        config |= {"arms": arms, "seeds": SEEDS, "edge_um": EDGE_UM}
    return config


def payload(source: str, config: dict) -> tuple[str, str]:
    """Pack the committed worker and the job config, as the mask-screen Jobs do."""
    if not re.fullmatch(r"[0-9a-f]{40}", source):
        raise ValueError("An exact committed source SHA is required")
    text = subprocess.check_output(
        ["git", "show", f"{source}:{WORKER}"], cwd=ROOT, text=True
    )
    files = {WORKER: text, CONFIG_NAME: json.dumps(config, indent=2, sort_keys=True)}
    packed = gzip.compress(json.dumps(files, sort_keys=True).encode(), mtime=0)
    encoded = base64.b64encode(packed).decode()
    if len(encoded) > 120 * 1024:
        raise ValueError(
            "Worker payload is too large for a single environment variable"
        )
    return encoded, hashlib.sha256(packed).hexdigest()


def render(stage: str, source: str) -> dict:
    experiment, command, arms, cpu, memory = JOBS[stage]
    config = job_config(stage)
    encoded, digest = payload(source, config)
    scratch = f"/scratch/{stage}"
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in REQUIREMENTS:
        worker.extend(("--with", requirement))
    worker.extend(
        (
            "python",
            "-m",
            ENTRY,
            command,
            "--config",
            CONFIG_NAME,
            "--scratch",
            scratch,
            "--workers",
            str(cpu),
        )
    )
    runs = len(arms) * len(SEEDS) if arms else 1
    settings = _cpu_settings(str(max(1, cpu // runs)), encoded, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
        MLFLOW_DISABLE_TELEMETRY="true",
    )
    mapping = (INPUTS["mapping"]["path"], INPUTS["mapping"]["sha256"])
    prefix = "mammaprint.rationai.org/"
    annotations = {
        prefix + "target-context": CONTEXT,
        prefix + "experiment": experiment,
        prefix + "stage": stage,
        prefix + "scope": "original-train-and-archived-validation-test-never-read",
        prefix + "source-commit": source,
        prefix + "source-payload-sha256": digest,
        prefix + "input-config-sha256": hashlib.sha256(
            json.dumps(config, indent=2, sort_keys=True).encode()
        ).hexdigest(),
        prefix + "output-root": config["output_root"],
    }
    resources = {"cpu": str(cpu), "memory": memory}
    job = _cpu_manifest(
        f"mammaprint-{stage}-{DATE}",
        annotations,
        resources,
        settings,
        _worker_bootstrap(worker, digest, scratch, mapping),
        None,
        stage,
    )
    job["spec"]["template"]["spec"]["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    return job


def render_all(source: str) -> dict[str, dict]:
    return {stage: render(stage, source) for stage in JOBS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    jobs = render_all(args.source_commit)
    if args.output_dir is None:
        print(json.dumps(list(jobs.values()), indent=2))
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stage, job in jobs.items():
        path = args.output_dir / f"{stage}.json"
        path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
