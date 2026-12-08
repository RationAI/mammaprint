"""Render one A40 or H100 L1 dataset job; submission requires explicit approval."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

from kube_jobs import storage
from kube_jobs.constants import CLUSTER, HTTPS_PROXY, JOB_NAMESPACE, NO_PROXY
from kube_jobs.resolve_gpu import resolve_gpu
from kube_jobs.resolve_storage import resolve_storage
from kubernetes import client


ROOT = Path(__file__).resolve().parents[2]
BASE = "e86923d6223a5b88ad9efcc9bd3da9db31fbbfd2"
IMAGE = "cerit.io/rationai/base:2.0.6"
TILING = "mlflow-artifacts:/3/7651a68400f6484db36d3626b1d64e83/artifacts/mou_1_224_cancer_mask"
REVISION = "3158645804b69e3f3bc4439d4116edddf0840a72"
# transformers is not in uv.lock; Midnight Jobs add it as an exact ephemeral
# requirement on top of the frozen environment (SPECTRA's card tests this pin).
MIDNIGHT_ENCODERS = ("midnight_12k", "midnight_12k_spectra")
TRANSFORMERS_REQUIREMENT = "transformers==4.57.6"
COMMON_FILES = (
    "preprocessing/embedding_selection.py",
    "preprocessing/embeddings.py",
    "preprocessing/tile_encoders.py",
    "preprocessing/resolution_embeddings.py",
    "preprocessing/embedding_artifacts.py",
)


def _environment(hf_secret_name: str = "huggingface-secret") -> list[dict[str, Any]]:
    def secret(name: str, secret_name: str, key: str) -> dict[str, Any]:
        return {
            "name": name,
            "valueFrom": {"secretKeyRef": {"name": secret_name, "key": key}},
        }

    return [
        {
            "name": "MLFLOW_TRACKING_URI",
            "value": "http://mlflow-s3.rationai-mlflow",
        },
        {"name": "MLFLOW_TRACKING_USERNAME", "value": "kissmi"},
        {"name": "MLFLOW_HTTP_REQUEST_TIMEOUT", "value": "600"},
        {"name": "HTTPS_PROXY", "value": HTTPS_PROXY},
        {"name": "NO_PROXY", "value": f"{NO_PROXY},mlflow-s3.rationai-mlflow"},
        {"name": "TMPDIR", "value": "/scratch"},
        {"name": "HF_HOME", "value": "/scratch/huggingface"},
        {"name": "UV_CACHE_DIR", "value": "/scratch/uv-cache"},
        {"name": "GIT_CONFIG_GLOBAL", "value": "/scratch/gitconfig"},
        secret("HF_TOKEN", hf_secret_name, "token"),
        secret("VCS_USER", "gitlab-deploy-token", "username"),
        secret("VCS_PASSWORD", "gitlab-deploy-token", "password"),
    ]


def _script(
    commit: str,
    run_id: str | None,
    *,
    tissue_preparation_run_id: str | None = None,
    encoder: str = "virchow2",
    encoder_revision: str = REVISION,
    dataset: str | None = None,
    selection_run_id: str | None = None,
    selection_digest: str | None = None,
    batch_size: int = 1024,
    workers: int = 8,
    image: str = IMAGE,
    gpu_type: str = "A40",
) -> str:
    if encoder != "virchow2":
        worker = "reembed_l1_dataset"
        worker_args = [
            "--encoder",
            encoder,
            "--dataset",
            dataset,
            "--selection-run-id",
            selection_run_id,
            "--selection-digest",
            selection_digest,
        ]
    elif tissue_preparation_run_id is not None:
        worker = "embed_l1_tissue_missing"
        worker_args = ["--preparation-run-id", tissue_preparation_run_id]
    else:
        worker = "create_l1_dataset"
        worker_args = [
            "--tiling",
            TILING,
            "--data-mapping",
            "/mnt/projects/mammaprint/data_mapping.csv",
            "--epithelium-masks",
            "/mnt/projects/mammaprint/epithelium_onnx_masks",
        ]
    worker_file = f"preprocessing/{worker}.py"
    diff = subprocess.check_output(
        [
            "git",
            "diff",
            "--binary",
            "--no-ext-diff",
            "--no-renames",
            BASE,
            commit,
            "--",
            *COMMON_FILES,
            worker_file,
        ],
        cwd=ROOT,
    )
    if f"diff --git a/{worker_file} ".encode() not in diff:
        raise ValueError(f"{commit} lacks the committed L1 worker {worker_file}")
    overlay = base64.b64encode(gzip.compress(diff, mtime=0)).decode()
    command = [
        "uv",
        "run",
        "--frozen",
        *(("--with", TRANSFORMERS_REQUIREMENT) if encoder in MIDNIGHT_ENCODERS else ()),
        "python",
        "-m",
        f"preprocessing.{worker}",
        *worker_args,
        "--work-dir",
        "/scratch/dataset",
        "--encoder-revision",
        encoder_revision,
        "--runtime-id",
        f"{image}@git:{commit}",
        "--batch-size",
        str(batch_size),
        "--workers",
        str(workers),
    ]
    if run_id:
        command.extend(("--run-id", run_id))
    return "\n".join(
        [
            "set +x",
            "set -euo pipefail",
            'git config --global --replace-all url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf "ssh://git@gitlab.ics.muni.cz/"',
            'git config --global --add url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf "https://gitlab.ics.muni.cz/"',
            "git clone https://github.com/RationAI/mammaprint.git /scratch/mammaprint",
            "cd /scratch/mammaprint",
            f"git checkout --detach {shlex.quote(BASE)}",
            f"printf '%s' {shlex.quote(overlay)} | base64 --decode | gzip -dc | git apply",
            "uv sync --frozen",
            "nvidia-smi --query-gpu=name,memory.total --format=csv",
            "uv run --frozen python -c "
            + shlex.quote(
                'import torch; assert torch.cuda.is_available(), "PyTorch CUDA is unavailable"; '
                f'assert {gpu_type!r} in torch.cuda.get_device_name(0), "Expected {gpu_type}"'
            ),
            shlex.join(command),
        ]
    )


def job(args: argparse.Namespace) -> dict[str, Any]:
    if args.encoder != "virchow2":
        if args.tissue_preparation_run_id or not all(
            (args.dataset, args.selection_run_id, args.selection_digest)
        ):
            raise ValueError(
                "Optimus requires --dataset, --selection-run-id and --selection-digest, without a missing-only preparation run"
            )
    elif any((args.dataset, args.selection_run_id, args.selection_digest)):
        raise ValueError("Frozen Optimus source options require an Optimus encoder")
    if not re.fullmatch(r"[a-fA-F0-9]{40}", args.encoder_revision):
        raise ValueError("--encoder-revision must be a pinned model commit SHA")
    if args.selection_digest and not re.fullmatch(
        r"[a-fA-F0-9]{64}", args.selection_digest
    ):
        raise ValueError("--selection-digest must be a SHA-256 digest")
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("Use a positive batch size and nonnegative worker count")
    if getattr(args, "memory", None) and not re.fullmatch(r"\d+Gi", args.memory):
        raise ValueError("--memory must look like 96Gi")
    gpu_type = getattr(args, "gpu", "A40")
    gpu = resolve_gpu(gpu_type)
    mounts, volumes = resolve_storage(
        storages=[storage.secure.DATA, storage.secure.PROJECTS]
    )
    serialize = client.ApiClient().sanitize_for_serialization
    volume_mounts = [dict(serialize(mount), readOnly=True) for mount in mounts]
    volume_mounts.extend(
        [
            {"name": "shm", "mountPath": "/dev/shm"},
            {"name": "scratch", "mountPath": "/scratch"},
        ]
    )
    volume_specs = [serialize(volume) for volume in volumes]
    # New Midnight Jobs omit ephemeral-storage and scratch size limits; the
    # historical Virchow2 and H-optimus manifests keep their original sizing.
    unbounded = args.encoder in MIDNIGHT_ENCODERS
    volume_specs.extend(
        [
            {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "12Gi"}},
            {"name": "scratch", "emptyDir": {} if unbounded else {"sizeLimit": "32Gi"}},
        ]
    )
    resources = {
        "cpu": "24",
        "memory": getattr(args, "memory", None) or "64Gi",
        **({} if unbounded else {"ephemeral-storage": "40Gi"}),
        **gpu.limits,
    }
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": args.job_name,
            "namespace": args.namespace,
            "labels": {"created_by": "kissmi"},
            "annotations": {
                "mammaprint/source-commit": args.source_commit,
                "mammaprint/cluster-context": args.context,
            },
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 604800,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "nodeSelector": gpu.node_selector,
                    "securityContext": {
                        "runAsNonRoot": True,
                        "runAsUser": 1000,
                        "runAsGroup": 1000,
                        "seccompProfile": {"type": "RuntimeDefault"},
                    },
                    "volumes": volume_specs,
                    "containers": [
                        {
                            "name": args.job_name,
                            "image": args.image,
                            "imagePullPolicy": "Always",
                            "command": [
                                "/bin/bash",
                                "-c",
                                _script(
                                    args.source_commit,
                                    args.run_id,
                                    tissue_preparation_run_id=args.tissue_preparation_run_id,
                                    encoder=args.encoder,
                                    encoder_revision=args.encoder_revision,
                                    dataset=args.dataset,
                                    selection_run_id=args.selection_run_id,
                                    selection_digest=args.selection_digest,
                                    batch_size=args.batch_size,
                                    workers=args.workers,
                                    image=args.image,
                                    gpu_type=gpu_type,
                                ),
                            ],
                            "securityContext": {
                                "allowPrivilegeEscalation": False,
                                "capabilities": {"drop": ["ALL"]},
                            },
                            "resources": {"requests": resources, "limits": resources},
                            "volumeMounts": volume_mounts,
                            "env": _environment(
                                getattr(args, "hf_secret_name", None)
                                or "huggingface-secret"
                            ),
                        }
                    ],
                }
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", default=CLUSTER)
    parser.add_argument("--namespace", default=JOB_NAMESPACE)
    parser.add_argument("--job-name")
    parser.add_argument("--gpu", choices=("A40", "H100"), default="A40")
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument(
        "--hf-token-env",
        metavar="ENV_VAR",
        help="Use this exported local token; --submit creates a dedicated per-job Secret after checking model access",
    )
    auth.add_argument(
        "--hf-secret-name",
        help="Use an existing cluster Secret instead (default: huggingface-secret)",
    )
    parser.add_argument(
        "--source-commit", required=True, help="Local committed code to package"
    )
    parser.add_argument("--run-id", help="Resume a stopped job from its MLflow run ID")
    parser.add_argument(
        "--encoder",
        choices=("virchow2", "h_optimus_0", "h_optimus_1", *MIDNIGHT_ENCODERS),
        default="virchow2",
    )
    parser.add_argument(
        "--encoder-revision",
        help="Required for Optimus; defaults to the historical revision for Virchow2",
    )
    parser.add_argument("--dataset", choices=("cancer_mask_5", "tissue_only"))
    parser.add_argument(
        "--selection-run-id",
        help="Finished MLflow run containing the full selection archive",
    )
    parser.add_argument("--selection-digest", help="Pinned full selection SHA-256")
    parser.add_argument(
        "--batch-size", type=int, help="Defaults to 64 for Optimus, 1024 for Virchow2"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--memory", help="Memory request and limit (default 64Gi), e.g. 96Gi"
    )
    parser.add_argument(
        "--image", default=IMAGE, help="Prefer a pinned registry digest"
    )
    parser.add_argument(
        "--tissue-preparation-run-id",
        help="Embed the missing features from this completed L1 tissue preparation",
    )
    parser.add_argument(
        "--submit", action="store_true", help="Create this job after explicit approval"
    )
    args = parser.parse_args()
    if args.encoder_revision is None:
        if args.encoder != "virchow2":
            parser.error(
                "Frozen-selection encoders require an explicit --encoder-revision"
            )
        args.encoder_revision = REVISION
    if args.batch_size is None:
        args.batch_size = 1024 if args.encoder == "virchow2" else 64
    if args.job_name is None:
        args.job_name = (
            "mammaprint-l1-embed-tissue"
            if args.tissue_preparation_run_id is not None
            else "mammaprint-l1-embed-a40"
        )
        if args.gpu != "A40":
            args.job_name = args.job_name.removesuffix("-a40") + "-h100"
    if args.hf_token_env:
        args.hf_secret_name = f"{args.job_name}-hf"
    elif args.hf_secret_name is None:
        args.hf_secret_name = "huggingface-secret"
    args.source_commit = subprocess.check_output(
        [
            "git",
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{args.source_commit}^{{commit}}",
        ],
        cwd=ROOT,
        text=True,
    ).strip()
    payload = job(args)
    manifest = json.dumps(payload, indent=2)
    if args.submit:
        if args.hf_token_env:
            from scripts.preprocessing.hf_job_auth import submit_with_local_token

            try:
                submit_with_local_token(args, payload)
            except (ValueError, RuntimeError) as exc:
                parser.exit(1, f"{exc}\n")
            return
        subprocess.run(
            [
                "kubectl",
                "--context",
                args.context,
                "--namespace",
                args.namespace,
                "create",
                "-f",
                "-",
            ],
            input=manifest,
            text=True,
            check=True,
        )
    else:
        print(manifest)


if __name__ == "__main__":
    main()
