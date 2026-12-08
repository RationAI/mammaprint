"""Render the E552 PARSE expression Job; prints or writes JSON and never submits.

Submitting needs the user's explicit approval for the exact manifest (AGENTS.md).
The Job checks out the pushed base commit, overlays the listed files with their
SHA-256 verified, and runs ``preprocessing.parse_expression`` over the frozen L1 CM5
selection. Without ``--source-commit`` the worker and gene subset come from the
working tree (a draft); render again with the final commit before approval.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
CONTEXT = "kubas-cluster"
NAMESPACE = "rationai-jobs-ns"
BASE = "e86923d6223a5b88ad9efcc9bd3da9db31fbbfd2"  # pushed commit used by the L1 jobs
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
CM5_SELECTION_RUN = "6d2c5bc4b2de4f2b9ef5987a163f2518"
CM5_SELECTION_DIGEST = (
    "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
)
MODEL_REVISION = "9597738d37bda77c615034ce8873b4332be4aa3c"
GENE_SUBSET = "configs/data/features/parse_gene_subset.tsv"
# Helper modules the worker imports; BASE predates them. Taken from --helpers-commit.
HELPER_FILES = (
    "preprocessing/embedding_selection.py",
    "preprocessing/embedding_artifacts.py",
    "preprocessing/tile_encoders.py",
    "preprocessing/resolution_embeddings.py",
    "preprocessing/reembed_l1_dataset.py",
)
WORKER_FILES = ("preprocessing/parse_expression.py", GENE_SUBSET)
GPUS = {
    "A40": {"nvidia.com/gpu.product": "NVIDIA-A40"},
    "H100": {"nvidia.com/gpu.product": "NVIDIA-H100-NVL"},
}
APPLY_OVERLAY = (
    "import hashlib, json, pathlib\n"
    "for path, entry in json.load(open('/scratch/overlay.json')).items():\n"
    "    data = entry['text'].encode()\n"
    "    assert hashlib.sha256(data).hexdigest() == entry['sha256'], path\n"
    "    target = pathlib.Path(path)\n"
    "    target.parent.mkdir(parents=True, exist_ok=True)\n"
    "    target.write_bytes(data)\n"
)


def read_file(path: str, commit: str | None) -> str:
    """Committed bytes at ``commit``, or the working-tree file when ``commit`` is None."""
    if commit is None:
        return (ROOT / path).read_text()
    return subprocess.check_output(
        ["git", "show", f"{commit}:{path}"], cwd=ROOT, text=True
    )


def overlay(
    source_commit: str | None, helpers_commit: str
) -> dict[str, dict[str, str]]:
    files = {}
    for path in HELPER_FILES:
        files[path] = read_file(path, helpers_commit)
    for path in WORKER_FILES:
        files[path] = read_file(path, source_commit)
    return {
        path: {"text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}
        for path, text in files.items()
    }


def overlay_digest(files: dict[str, dict[str, str]]) -> str:
    listing = {path: entry["sha256"] for path, entry in sorted(files.items())}
    return hashlib.sha256(json.dumps(listing, sort_keys=True).encode()).hexdigest()


def _environment() -> list[dict[str, Any]]:
    def secret(name: str, secret_name: str, key: str) -> dict[str, Any]:
        return {
            "name": name,
            "valueFrom": {"secretKeyRef": {"name": secret_name, "key": key}},
        }

    # No Hugging Face token: PARSE is MIT-licensed and ungated. The GitLab deploy
    # token only lets `uv sync` fetch the project's private git dependencies.
    return [
        {"name": "MLFLOW_TRACKING_URI", "value": "http://mlflow-s3.rationai-mlflow"},
        {"name": "MLFLOW_TRACKING_USERNAME", "value": "kissmi"},
        {"name": "MLFLOW_HTTP_REQUEST_TIMEOUT", "value": "600"},
        {"name": "HTTPS_PROXY", "value": "http://proxy.ics.muni.cz:3128"},
        {
            "name": "NO_PROXY",
            "value": "mlflow.rationai-mlflow,svc.cluster.local,mlflow-s3.rationai-mlflow",
        },
        {"name": "TMPDIR", "value": "/scratch"},
        {"name": "HF_HOME", "value": "/scratch/huggingface"},
        {"name": "HF_HUB_DISABLE_TELEMETRY", "value": "1"},
        {"name": "UV_CACHE_DIR", "value": "/scratch/uv-cache"},
        {"name": "GIT_CONFIG_GLOBAL", "value": "/scratch/gitconfig"},
        secret("VCS_USER", "gitlab-deploy-token", "username"),
        secret("VCS_PASSWORD", "gitlab-deploy-token", "password"),
    ]


def _script(args: argparse.Namespace, files: dict[str, dict[str, str]]) -> str:
    payload = base64.b64encode(
        gzip.compress(json.dumps(files, sort_keys=True).encode(), mtime=0)
    ).decode()
    runtime = f"{args.image}@git:{BASE}+overlay:{overlay_digest(files)}"
    command = [
        "uv", "run", "--frozen", "python", "-m", "preprocessing.parse_expression",
        "--selection-run-id", CM5_SELECTION_RUN,
        "--selection-digest", CM5_SELECTION_DIGEST,
        "--gene-subset", GENE_SUBSET,
        "--work-dir", "/scratch/parse",
        "--runtime-id", runtime,
        "--batch-size", str(args.batch_size),
        "--workers", str(args.workers),
    ]  # fmt: skip
    if args.limit:
        command += ["--limit", str(args.limit)]
    if args.run_id:
        command += ["--run-id", args.run_id]
    gpu = args.gpu
    check = (
        'import torch; assert torch.cuda.is_available(), "PyTorch CUDA is unavailable"; '
        f'assert {gpu!r} in torch.cuda.get_device_name(0), "Expected {gpu}"'
    )
    return "\n".join(
        [
            "set +x",
            "set -euo pipefail",
            'git config --global --replace-all url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf "ssh://git@gitlab.ics.muni.cz/"',
            'git config --global --add url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf "https://gitlab.ics.muni.cz/"',
            "git clone https://github.com/RationAI/mammaprint.git /scratch/mammaprint",
            "cd /scratch/mammaprint",
            f"git checkout --detach {shlex.quote(BASE)}",
            f"printf '%s' {shlex.quote(payload)} | base64 --decode | gzip -dc > /scratch/overlay.json",
            "uv sync --frozen",
            f"uv run --frozen python -I -c {shlex.quote(APPLY_OVERLAY)}",
            "nvidia-smi --query-gpu=name,memory.total --format=csv",
            "uv run --frozen python -c " + shlex.quote(check),
            shlex.join(command),
        ]
    )


def job(args: argparse.Namespace, files: dict[str, dict[str, str]]) -> dict[str, Any]:
    if not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", args.job_name):
        raise ValueError("--job-name must be a DNS-1123 label")
    if args.batch_size < 1 or args.workers < 0 or args.limit < 0:
        raise ValueError("Use a positive batch size and nonnegative workers and limit")
    resources = {"cpu": str(args.cpus), "memory": args.memory, "nvidia.com/gpu": 1}
    volumes = [
        {"name": "data", "persistentVolumeClaim": {"claimName": "data-ro"}},
        {
            "name": "public-data",
            "persistentVolumeClaim": {"claimName": "rationai-data-ro-pvc-jobs"},
        },
        {"name": "projects", "persistentVolumeClaim": {"claimName": "projects-rw"}},
        # Memory-backed loader shared memory keeps its original bound; the disk-backed
        # scratch volume has no size limit and the Job has no ephemeral-storage setting.
        {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "12Gi"}},
        {"name": "scratch", "emptyDir": {}},
    ]
    mounts = [
        {"mountPath": "/mnt/data", "name": "data", "readOnly": True},
        {"mountPath": "/mnt/data/Public", "name": "public-data", "readOnly": True},
        {"mountPath": "/mnt/projects", "name": "projects", "readOnly": True},
        {"name": "shm", "mountPath": "/dev/shm"},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": args.job_name,
            "namespace": args.namespace,
            "labels": {"created_by": "kissmi"},
            "annotations": {
                "mammaprint/source-commit": args.source_commit or "uncommitted-draft",
                "mammaprint/helpers-commit": args.helpers_commit,
                "mammaprint/base-commit": BASE,
                "mammaprint/overlay-sha256": overlay_digest(files),
                "mammaprint/parse-revision": MODEL_REVISION,
                "mammaprint/cluster-context": args.context,
            },
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 604800,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "nodeSelector": GPUS[args.gpu],
                    "securityContext": {
                        "runAsNonRoot": True,
                        "runAsUser": 1000,
                        "runAsGroup": 1000,
                        "seccompProfile": {"type": "RuntimeDefault"},
                    },
                    "volumes": volumes,
                    "containers": [
                        {
                            "name": args.job_name,
                            "image": args.image,
                            "imagePullPolicy": "Always",
                            "command": ["/bin/bash", "-c", _script(args, files)],
                            "securityContext": {
                                "allowPrivilegeEscalation": False,
                                "capabilities": {"drop": ["ALL"]},
                            },
                            "resources": {"requests": resources, "limits": resources},
                            "volumeMounts": mounts,
                            "env": _environment(),
                        }
                    ],
                }
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", default=CONTEXT)
    parser.add_argument("--namespace", default=NAMESPACE)
    parser.add_argument(
        "--job-name", default="mammaprint-e552-parse-expression-l1-cm5-a40"
    )
    parser.add_argument("--gpu", choices=tuple(GPUS), default="A40")
    parser.add_argument(
        "--source-commit",
        help="Commit holding the worker and gene subset; omit to use the working tree (draft)",
    )
    parser.add_argument(
        "--helpers-commit", default="HEAD", help="Commit supplying the helper modules"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Pilot slide count; 0 = full"
    )
    parser.add_argument(
        "--run-id", help="Resume this MLflow run (new Job needs approval)"
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cpus", type=int, default=24)
    parser.add_argument("--memory", default="64Gi")
    parser.add_argument(
        "--image", default=IMAGE, help="Prefer a pinned registry digest"
    )
    parser.add_argument("--output", type=Path, help="Write the manifest here")
    args = parser.parse_args()
    if not re.fullmatch(r"\d+Gi", args.memory):
        parser.error("--memory must look like 64Gi")
    for name in ("source_commit", "helpers_commit"):
        value = getattr(args, name)
        if value is not None:
            setattr(
                args,
                name,
                subprocess.check_output(
                    [
                        "git",
                        "rev-parse",
                        "--verify",
                        "--end-of-options",
                        f"{value}^{{commit}}",
                    ],
                    cwd=ROOT,
                    text=True,
                ).strip(),
            )
    files = overlay(args.source_commit, args.helpers_commit)
    manifest = json.dumps(job(args, files), indent=2) + "\n"
    if args.output:
        args.output.write_text(manifest)
    else:
        sys.stdout.write(manifest)


if __name__ == "__main__":
    main()
