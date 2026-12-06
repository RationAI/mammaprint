"""Render the fixed E88 CPU probe Job with the production archive and encoder pins."""

from __future__ import annotations

import json

from scripts.ml.check_e88_l2_encoder_parity import E84_SHA
from scripts.ml.render_cm5_followup_job import CPU_TORCH_WHEEL
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONTEXT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.preprocessing.reembed_virchow2_fixture import REVISION


JOB_NAME = "mammaprint-e88-l2-encoder-parity-20261205"
RELATIVE_DIR = "outputs/mask-error-driven-loop-20261205/tiling-values-datasets"
SOURCE_PROJECT = "/study"
CLUSTER_PARENT = "/mnt/projects/mammaprint/magnification-mask-screen"
OUTPUT_NAME = "20261205-e88-l2-encoder-parity"
ROSTER = f"{SOURCE_PROJECT}/magnification-mask-screen/20261204/report/roster.csv"
E84_REPORT = (
    f"{SOURCE_PROJECT}/magnification-mask-screen/"
    "20261205-e84-tiling-values-card-coverage/local-augmentation-coverage.json"
)
CPU_TORCHVISION_WHEEL = (
    "https://download-r2.pytorch.org/whl/cpu/"
    "torchvision-0.26.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
    "#sha256=cf547dc0975eb40bc3249be4ccbeb736597d2c3ece305b1c4e5b7a5dd7363567"
)
REQUIREMENTS = (
    f"torch @ {CPU_TORCH_WHEEL}",
    f"torchvision @ {CPU_TORCHVISION_WHEEL}",
    "huggingface-hub==1.8.0",
    "safetensors==0.7.0",
    "timm==1.0.26",
    "numpy==2.4.4",
    "pandas==2.3.3",
    "pyarrow==23.0.1",
    "pyyaml==6.0.3",
    "scipy==1.17.1",
    "mlflow==3.10.1",
    "albumentations==2.0.8",
    "openslide-python==1.4.3",
    "pillow==12.1.1",
    "ratiopath @ git+https://github.com/RationAI/ratiopath.git@8eb007e86388767193e73e89a0743f60254af9ec",
)
WORKER_FILES = (
    "preprocessing/__init__.py",
    "preprocessing/embedding_artifacts.py",
    "preprocessing/embedding_selection.py",
    "preprocessing/resolution_embeddings.py",
    "preprocessing/slide_statistics.py",
    "preprocessing/tile_augmentation.py",
    "preprocessing/tile_encoders.py",
    "scripts/ml/check_e88_l2_encoder_parity.py",
    "scripts/ml/magnification_mask_policies.py",
    "scripts/ml/pool_e87_l2_augmentation.py",
    "scripts/ml/pool_magnification_masks.py",
    "scripts/ml/run_e84_tiling_values_card_coverage.py",
    "scripts/preprocessing/reembed_virchow2_fixture.py",
)
PREFETCH = """\
import os, sys
from argparse import Namespace
from pathlib import Path
import torch, torchvision
from huggingface_hub import hf_hub_download
from ratiopath.openslide import OpenSlide
from scripts.ml.check_e88_l2_encoder_parity import E84_SHA, load_scope
from scripts.preprocessing.reembed_virchow2_fixture import REVISION, Virchow2

if torch.version.cuda is not None or not torchvision.__version__.endswith('+cpu'):
    raise RuntimeError('E88 requires the pinned CPU Torch and torchvision wheels')
if not OpenSlide.read_tile:
    raise RuntimeError('OpenSlide tile reader failed import')
load_scope(Namespace(e84_receipt=Path(sys.argv[1]), roster=Path(sys.argv[2]), e84_sha256=E84_SHA))
for name in ('config.json', 'model.safetensors'):
    hf_hub_download(Virchow2.spec.model_id, name, revision=REVISION, token=True)
os.environ.pop('HF_TOKEN', None)
os.environ['HF_HUB_OFFLINE'] = '1'
os.execv(sys.executable, [sys.executable, '-m', 'scripts.ml.check_e88_l2_encoder_parity', *sys.argv[3:]])
"""


def render() -> dict:
    # Packaging the reviewed E84 receipt would duplicate the mounted authority.
    # Keep only its pin in the manifest and verify the actual mounted bytes twice.
    payload, sha = _package_payload(
        WORKER_FILES, json.dumps({"e84_receipt_sha256": E84_SHA})
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-c",
            PREFETCH,
            E84_REPORT,
            ROSTER,
            "--project-root",
            SOURCE_PROJECT,
            "--e84-receipt",
            E84_REPORT,
            "--roster",
            ROSTER,
            "--scratch",
            "/scratch/e88",
            "--output",
            f"/probe-output/{OUTPUT_NAME}",
            "--threads",
            "4",
        )
    )
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        HF_HOME="/scratch/huggingface",
        HF_HUB_DISABLE_XET="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        GIT_TERMINAL_PROMPT="0",
        MPLCONFIGDIR="/scratch/matplotlib",
        NO_ALBUMENTATIONS_UPDATE="1",
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    prefix = "mammaprint.rationai.org/"
    limits = {"cpu": "4", "memory": "16Gi"}
    manifest = _cpu_manifest(
        JOB_NAME,
        {
            prefix + "target-context": CONTEXT,
            prefix + "stage": "e88-l2-encoder-parity",
            prefix + "e84-receipt-sha256": E84_SHA,
            prefix + "source-payload-sha256": sha,
            prefix + "output-root": f"{CLUSTER_PARENT}/{OUTPUT_NAME}",
            prefix + "virchow2-revision": REVISION,
        },
        limits | {"ephemeral-storage": "10Gi"},
        settings,
        _worker_bootstrap(command, sha, "/scratch/e88"),
        None,
        "e88-encoder-parity",
        resource_limits=limits,
    )
    pod = manifest["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"].append(
        {
            "name": "wsi-data",
            "persistentVolumeClaim": {"claimName": "data-ro", "readOnly": True},
        }
    )
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["env"].append(
        {
            "name": "HF_TOKEN",
            "valueFrom": {
                "secretKeyRef": {"name": "huggingface-secret", "key": "token"}
            },
        }
    )
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": SOURCE_PROJECT,
            "subPath": "mammaprint",
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": "/probe-output",
            "subPath": "mammaprint/magnification-mask-screen",
        },
        {
            "name": "results",
            "mountPath": "/mnt/projects/quality_control/resampled_mammaprint",
            "subPath": "quality_control/resampled_mammaprint",
            "readOnly": True,
        },
        {
            "name": "wsi-data",
            "mountPath": "/mnt/data/MOU/breast/mammaprint",
            "subPath": "MOU/breast/mammaprint",
            "readOnly": True,
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return manifest


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
