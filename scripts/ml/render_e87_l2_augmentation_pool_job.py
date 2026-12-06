"""Render the fixed three-view E87 CPU pooling Job without submitting it."""

from __future__ import annotations

import json

from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


JOB_NAME = "mammaprint-e87-l2-augmentation-pool-20261206"
OUTPUT_NAME = "20261206-e87-l2-augmentation-pool"
OUTPUT_MOUNT = "/e87-output"
PROJECT_ROOT = "/study"
CLUSTER_OUTPUT = f"/mnt/projects/mammaprint/magnification-mask-screen/{OUTPUT_NAME}"
CONFIG = {
    "project_root": PROJECT_ROOT,
    "e84_receipt": {
        "path": (
            f"{PROJECT_ROOT}/magnification-mask-screen/"
            "20261205-e84-tiling-values-card-coverage/local-augmentation-coverage.json"
        ),
        "sha256": "6ba677f4e9fb0e79ce189dc44751820d5e5837ee4c296a46b6d107542e4920d7",
    },
    "reference_roster": {
        "path": f"{PROJECT_ROOT}/magnification-mask-screen/20261204/report/roster.csv",
        "sha256": "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54",
    },
    "clean_pool": {
        "path": f"{PROJECT_ROOT}/magnification-mask-screen/20261204/l2/pooled.npz",
        "sha256": "c31671815c2c1367b75be3a7fb581c323504ef7e6d527021f621d9a17884a387",
    },
    "expected_slides": {"train": 1428, "val": 304},
    "expected_tiles": {"train": 11436024, "val": 2322108},
    "source_parquet_bytes": {
        "rotation": 118089218792,
        "stain": 118089216070,
        "stain-rotation": 118089217047,
    },
    "output": f"{OUTPUT_MOUNT}/{OUTPUT_NAME}",
}
WORKER_FILES = (
    "preprocessing/__init__.py",
    "preprocessing/embedding_selection.py",
    "preprocessing/slide_statistics.py",
    "scripts/ml/magnification_mask_policies.py",
    "scripts/ml/pool_e87_l2_augmentation.py",
    "scripts/ml/run_e84_tiling_values_card_coverage.py",
    "scripts/ml/run_e87_l2_augmentation_pool_job.py",
)
REQUIREMENTS = (
    "numpy==2.4.4",
    "pandas==2.3.3",
    "pyarrow==23.0.1",
    "pyyaml==6.0.3",
)


def render() -> dict:
    payload, payload_sha = _package_payload(WORKER_FILES, json.dumps(CONFIG))
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            "scripts.ml.run_e87_l2_augmentation_pool_job",
            "--config",
            CONFIG_NAME,
        )
    )
    settings = _cpu_settings("1", payload, mlflow=False)
    settings.update(
        HOME="/scratch",
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    prefix = "mammaprint.rationai.org/"
    limits = {"cpu": "2", "memory": "4Gi"}
    manifest = _cpu_manifest(
        JOB_NAME,
        {
            prefix + "target-context": CONTEXT,
            prefix + "stage": "e87-l2-augmentation-development-pools",
            prefix + "source-payload-sha256": payload_sha,
            prefix + "e84-receipt-sha256": CONFIG["e84_receipt"]["sha256"],
            prefix + "reference-roster-sha256": CONFIG["reference_roster"]["sha256"],
            prefix + "clean-pool-sha256": CONFIG["clean_pool"]["sha256"],
            prefix + "output-root": CLUSTER_OUTPUT,
        },
        limits | {"ephemeral-storage": "4Gi"},
        settings,
        _worker_bootstrap(command, payload_sha, "/scratch/e87"),
        None,
        "e87-l2-augmentation-pool",
        resource_limits=limits,
    )
    container = manifest["spec"]["template"]["spec"]["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": PROJECT_ROOT,
            "subPath": "mammaprint",
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": OUTPUT_MOUNT,
            "subPath": "mammaprint/magnification-mask-screen",
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return manifest


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
