"""Render the single E84 mounted-data check. This command never submits a Job."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e84_tiling_values_card_coverage import COMMIT, load_cards


JOB_NAME = "mammaprint-e84-tiling-card-coverage-20261205"
RELATIVE_DIR = "outputs/mask-error-driven-loop-20261205/tiling-values-datasets"
CARDS = f"{RELATIVE_DIR}/card-inventory.json"
OUTPUT = "/dataset-card-output/20261205-e84-tiling-values-card-coverage"
DURABLE_OUTPUT = "/mnt/projects/mammaprint/magnification-mask-screen/20261205-e84-tiling-values-card-coverage"
EXPECTED = {
    "card_inventory": CARDS,
    "card_inventory_sha256": "f9247d752da53db9ba81bc1e814b9464424392c92a6b1d3d66df569fb7ed169e",
    "expected_slides": {"train": 1428, "val": 304},
    "expected_tiles": 11436024,
    "input_root": "/study",
    "mapping_path": "/study/data_mapping.csv",
    "mapping_sha256": "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286",
    "output_root": OUTPUT,
    "reference_roster": {
        "path": "/study/magnification-mask-screen/20261204/report/roster.csv",
        "sha256": "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54",
    },
}
WORKER_FILES = (
    "preprocessing/__init__.py",
    "preprocessing/slide_statistics.py",
    "preprocessing/embedding_selection.py",
    "scripts/ml/magnification_mask_policies.py",
    "scripts/ml/run_e84_tiling_values_card_coverage.py",
    CARDS,
)


def render(config_path: Path) -> dict:
    content = config_path.read_text(encoding="utf-8")
    config = json.loads(content)
    if config != EXPECTED:
        raise ValueError("The fixed E84 cohort, content and mount scope changed")
    load_cards(ROOT / CARDS, config["card_inventory_sha256"])
    payload, payload_hash = _package_payload(WORKER_FILES, content)
    command = [
        "uv",
        "run",
        "--no-project",
        "--python",
        "3.12",
        "--with",
        "numpy==2.4.4",
        "--with",
        "pandas==2.3.3",
        "--with",
        "pyarrow==23.0.1",
        "--with",
        "pyyaml==6.0.3",
        "python",
        "-m",
        "scripts.ml.run_e84_tiling_values_card_coverage",
        "--config",
        CONFIG_NAME,
    ]
    limits = {"cpu": "2", "memory": "4Gi"}
    settings = _cpu_settings("1", payload, mlflow=False)
    settings.update(
        HOME="/scratch",
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    annotations = {
        "mammaprint.rationai.org/target-context": CONTEXT,
        "mammaprint.rationai.org/stage": "e84-local-augmentation-card-coverage",
        "mammaprint.rationai.org/card-git-commit": COMMIT,
        "mammaprint.rationai.org/source-payload-sha256": payload_hash,
        "mammaprint.rationai.org/input-config-sha256": hashlib.sha256(
            content.encode()
        ).hexdigest(),
        "mammaprint.rationai.org/output-root": DURABLE_OUTPUT,
    }
    manifest = _cpu_manifest(
        JOB_NAME,
        annotations,
        limits | {"ephemeral-storage": "4Gi"},
        settings,
        _worker_bootstrap(
            command,
            payload_hash,
            "/scratch/e84",
            (config["mapping_path"], config["mapping_sha256"]),
        ),
        None,
        "e84-local-coverage",
        resource_limits=limits,
    )
    container = manifest["spec"]["template"]["spec"]["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": "/study",
            "subPath": "mammaprint",
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": "/dataset-card-output",
            "subPath": "mammaprint/magnification-mask-screen",
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.config), indent=2))


if __name__ == "__main__":
    main()
