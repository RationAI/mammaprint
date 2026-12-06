"""Render a reviewed CPU follow-up Job from pinned source and cache checksums."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import re
import shlex
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONTEXT = "kubas-cluster"
NAMESPACE = "rationai-jobs-ns"
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
RUN_DIR = "/results/l3-context-cpu/20261203"
OUTPUT_ROOT = "/results/l3-context-cpu/20261204-followups"
CONTEXT_DATASET = f"{OUTPUT_ROOT}/context"
CPU_TORCH_WHEEL = (
    "https://download-r2.pytorch.org/whl/cpu/"
    "torch-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
    "#sha256=f82e2ae20c1545bb03997d1cc3143d94e14b800038669ee1aca45808a9acc338"
)
COMMON = (
    "preprocessing/__init__.py",
    "preprocessing/slide_statistics.py",
    "scripts/ml/screen_l3_context.py",
)
SOURCES = {
    "screen": (
        "scripts/ml/screen_cm5_followups.py",
        "scripts/ml/cm5_regularization.py",
        "scripts/ml/cm5_objective.py",
    ),
    "joint": ("scripts/ml/screen_cm5_followups.py", "scripts/ml/cm5_objective.py"),
    "audit": ("scripts/ml/audit_l3_context.py",),
    "context": ("scripts/ml/build_l3_context_dataset.py",),
    "correction": (
        "scripts/ml/screen_l3_bounded_context.py",
        "scripts/ml/build_l3_context_dataset.py",
        "scripts/ml/cm5_objective.py",
    ),
    "core-bands": (
        "scripts/ml/screen_l3_cm5_bands.py",
        "scripts/ml/screen_l3_bounded_context.py",
        "scripts/ml/build_l3_context_dataset.py",
        "scripts/ml/cm5_objective.py",
        "scripts/ml/cm5_regularization.py",
    ),
}
REQUIREMENTS = (
    "numpy==2.4.4",
    "scipy==1.17.1",
    "pyarrow==23.0.1",
    "pyyaml==6.0.3",
    "scikit-learn==1.8.0",
    "mlflow==3.10.1",
)
LOCK_FILES = {
    "screen": {"features.parquet", "training_folds.csv", "inputs.json"},
    "joint": {"features.parquet", "training_folds.csv", "inputs.json"},
    "context": {"features.parquet", "training_folds.csv", "inputs.json"},
    "correction": {"inputs.json", "context/manifest.json"},
    "core-bands": {"features.parquet", "training_folds.csv", "inputs.json"},
    "audit": {
        "features.parquet",
        "models.npz",
        "validation_predictions.csv",
        "inputs.json",
        "data_mapping.csv",
    },
}


def _build_payload(
    kind: str, checksums: dict[str, str], reference_head: Path | None
) -> tuple[str, str]:
    if set(checksums) != LOCK_FILES[kind] or any(
        not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in checksums.values()
    ):
        raise ValueError(f"Expected exact SHA-256 lock for {sorted(LOCK_FILES[kind])}")
    sources = {path: (ROOT / path).read_text() for path in (*COMMON, *SOURCES[kind])}
    if (kind in ("correction", "core-bands")) != (reference_head is not None):
        raise ValueError(
            "Correction and core-bands jobs require a frozen reference head"
        )
    if reference_head is not None:
        sources["frozen-head.json"] = reference_head.read_text()
    lock_paths = {
        "data_mapping.csv": "/results/data_mapping.csv",
        "context/manifest.json": f"{CONTEXT_DATASET}/manifest.json",
    }
    lock = {
        lock_paths.get(name, f"{RUN_DIR}/{name}"): checksum
        for name, checksum in checksums.items()
    }
    sources["input-lock.json"] = json.dumps(lock, sort_keys=True)
    payload = gzip.compress(json.dumps(sources, sort_keys=True).encode(), mtime=0)
    return base64.b64encode(payload).decode(), hashlib.sha256(payload).hexdigest()


def render_job(
    kind: str,
    name: str,
    checksums: dict[str, str],
    *,
    retry: int = 0,
    reference_head: Path | None = None,
) -> dict:
    if len(name) > 61 or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", name):
        raise ValueError("Invalid Kubernetes job name")
    if retry < 0 or (retry and not name.endswith(f"-r{retry}")):
        raise ValueError("Retry job names must end with the numbered retry suffix")
    output = f"{kind}-r{retry}" if retry else kind
    encoded, digest = _build_payload(kind, checksums, reference_head)
    module = {
        "audit": "audit_l3_context",
        "context": "build_l3_context_dataset",
        "correction": "screen_l3_bounded_context",
        "core-bands": "screen_l3_cm5_bands",
    }.get(kind, "screen_cm5_followups")
    requirements = list(REQUIREMENTS)
    if kind == "audit":
        requirements.extend(
            ("openslide-python==1.4.3", "openslide-bin==4.0.1.2", "pillow==12.1.1")
        )
    elif kind == "joint":
        requirements.append(f"torch @ {CPU_TORCH_WHEEL}")
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in requirements:
        worker.extend(["--with", requirement])
    worker.extend(
        [
            "python",
            "-m",
            f"scripts.ml.{module}",
            "--run-dir",
            RUN_DIR,
            "--scratch",
            "/scratch",
            "--output",
            f"{OUTPUT_ROOT}/{output}",
        ]
    )
    if kind == "audit":
        worker.extend(("--mapping", "/results/data_mapping.csv"))
    elif kind == "joint":
        worker.extend(("--steps", "joint"))
    elif kind == "context":
        worker.extend(("--workers", "4"))
    elif kind == "correction":
        worker.extend(
            (
                "--dataset",
                CONTEXT_DATASET,
                "--reference-head",
                "/scratch/worker/frozen-head.json",
                "--workers",
                "4",
            )
        )
    elif kind == "core-bands":
        worker.extend(
            ("--reference-head", "/scratch/worker/frozen-head.json", "--workers", "4")
        )
    else:
        worker.extend(("--steps", "regularization", "ridge"))
    decode = "\n".join(
        [
            "import base64, gzip, hashlib, json, os",
            "from pathlib import Path",
            'payload = base64.b64decode(os.environ.pop("CM5_FOLLOWUP_PAYLOAD"), validate=True)',
            f'assert hashlib.sha256(payload).hexdigest() == "{digest}"',
            "for name, text in json.loads(gzip.decompress(payload)).items():",
            "    path = Path(name)",
            '    assert not path.is_absolute() and ".." not in path.parts',
            "    path.parent.mkdir(parents=True, exist_ok=True)",
            "    path.write_text(text)",
            'for name, expected in json.loads(Path("input-lock.json").read_text()).items():',
            '    with Path(name).open("rb") as stream:',
            '        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:',
            '            raise ValueError(f"Run input checksum mismatch: {name}")',
            'print("Pinned files verified", flush=True)',
        ]
    )
    bootstrap = "\n".join(
        [
            "set -euo pipefail",
            "umask 077",
            "unset MLFLOW_RUN_ID",
            "mkdir -p /scratch/worker",
            "cd /scratch/worker",
            shlex.join(["python3", "-c", decode]),
            "unset CM5_FOLLOWUP_PAYLOAD",
            "exec " + shlex.join(worker),
        ]
    )
    settings = {
        "MLFLOW_TRACKING_URI": "http://mlflow-s3.rationai-mlflow",
        "MLFLOW_HTTP_REQUEST_TIMEOUT": "120",
        "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR": "false",
        "HTTPS_PROXY": "http://proxy.ics.muni.cz:3128",
        "NO_PROXY": "mlflow-s3.rationai-mlflow,svc.cluster.local,localhost,127.0.0.1",
        "UV_CACHE_DIR": "/scratch/uv-cache",
        "TMPDIR": "/scratch",
        "UV_TORCH_BACKEND": "cpu",
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "CM5_FOLLOWUP_PAYLOAD": encoded,
    }
    scratch = {
        "screen": "2Gi",
        "joint": "4Gi",
        "audit": "3Gi",
        "context": "4Gi",
        "correction": "4Gi",
        "core-bands": "4Gi",
    }[kind]
    resources = {"cpu": "2", "memory": "4Gi", "ephemeral-storage": "8Gi"}
    if kind in ("context", "correction", "core-bands"):
        resources.update(cpu="4", memory="8Gi")
    mounts = [
        {"name": "results", "mountPath": "/results", "subPath": "mammaprint"},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    volumes = [
        {"name": "results", "persistentVolumeClaim": {"claimName": "projects-rw"}},
        {"name": "scratch", "emptyDir": {"sizeLimit": scratch}},
    ]
    if kind == "audit":
        mounts.extend(
            [
                {"name": "wsi", "mountPath": "/mnt/data", "readOnly": True},
                {
                    "name": "results",
                    "mountPath": "/mnt/projects/quality_control/resampled_mammaprint",
                    "subPath": "quality_control/resampled_mammaprint",
                    "readOnly": True,
                },
            ]
        )
        volumes.append(
            {
                "name": "wsi",
                "persistentVolumeClaim": {"claimName": "data-ro", "readOnly": True},
            }
        )
    pod = {
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "securityContext": {
            "runAsNonRoot": True,
            "seccompProfile": {"type": "RuntimeDefault"},
        },
        "volumes": volumes,
        "containers": [
            {
                "name": "cm5-followup",
                "image": IMAGE,
                "imagePullPolicy": "IfNotPresent",
                "command": ["/bin/bash", "-c"],
                "args": [bootstrap],
                "env": [
                    {"name": key, "value": value} for key, value in settings.items()
                ],
                "resources": {"requests": resources, "limits": resources},
                "securityContext": {
                    "runAsUser": 1000,
                    "runAsGroup": 1000,
                    "allowPrivilegeEscalation": False,
                    "capabilities": {"drop": ["ALL"]},
                },
                "volumeMounts": mounts,
            }
        ],
    }
    if kind == "joint":
        pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": name,
            "namespace": NAMESPACE,
            "annotations": {
                "mammaprint.rationai.org/target-context": CONTEXT,
                "mammaprint.rationai.org/source-payload-sha256": digest,
                "mammaprint.rationai.org/validated-stage": kind,
            },
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 604800,
            "template": {"metadata": {"labels": {"app": name}}, "spec": pod},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=tuple(SOURCES))
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--lock-file", required=True, type=Path)
    parser.add_argument("--retry", type=int, default=0)
    parser.add_argument("--reference-head", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            render_job(
                args.kind,
                args.job_name,
                json.loads(args.lock_file.read_text()),
                retry=args.retry,
                reference_head=args.reference_head,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
