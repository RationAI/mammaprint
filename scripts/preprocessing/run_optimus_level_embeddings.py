"""Render one uncapped H-optimus whole-level embedding Job; submission needs approval.

Runs the original ``preprocessing.embeddings`` entry point over a level's whole
tiled artifact (every recorded tile, no 3,000-tile cap) at a published commit.
Each slide is written atomically to the persistent project output directory, and
existing slide Parquets are skipped, so a replacement Job with the same inputs
resumes. Derive CM5 and epithelial masks from the tissue bags afterwards with
``preprocessing.filter_embeddings``.

Without ``--submit`` the manifest JSON is printed and nothing is contacted. With
``--submit --hf-token-env HF_TOKEN`` the existing local-token helper checks model
access, creates a dedicated ``<job-name>-hf`` Secret and then the Job.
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
from pathlib import Path
from typing import Any

from kube_jobs import storage
from kube_jobs.constants import HTTPS_PROXY, NO_PROXY
from kube_jobs.resolve_gpu import resolve_gpu
from kube_jobs.resolve_storage import resolve_storage
from kubernetes import client


ROOT = Path(__file__).resolve().parents[2]
PUBLISHED = "e7b1827ce5c8b2e52173baacdd161ba0c72ad6ba"
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
REVISIONS = {
    "h_optimus_0": "c0891d98f28e4c6554bae192a6ddd71751e0c03b",
    "h_optimus_1": "73eae5560d9850d978f7289a1585a91a90dd7cf1",
}


def _script(args: argparse.Namespace) -> str:
    hydra = [
        "uv",
        "run",
        "--frozen",
        "python",
        "-m",
        "preprocessing.embeddings",
        f"+experiment=preprocessing/embeddings/{args.mask}/l{args.level}",
        f"preprocessing/tile_encoder={args.encoder}",
        f"tile_encoder.revision={args.encoder_revision}",
        f"dataloader.batch_size={args.batch_size}",
        f"dataloader.num_workers={args.workers}",
        f"metadata.run_name=Mammaprint Embeddings l{args.level}_{args.mask} {args.encoder} uncapped"
        + (
            f" shard {args.shard_index}/{args.shard_count}"
            if args.shard_count > 1
            else ""
        ),
    ]
    if args.shard_count > 1:
        hydra += [
            f"+shard.index={args.shard_index}",
            f"+shard.count={args.shard_count}",
        ]
    apply_overlay = (
        [
            f"printf '%s' {shlex.quote(args.overlay)} | base64 --decode | gzip -dc | git apply"
        ]
        if args.overlay
        else []
    )
    return "\n".join(
        [
            "set +x",
            "set -euo pipefail",
            'git config --global --replace-all url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf "ssh://git@gitlab.ics.muni.cz/"',
            'git config --global --add url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf "https://gitlab.ics.muni.cz/"',
            "git clone https://github.com/RationAI/mammaprint.git /scratch/mammaprint",
            "cd /scratch/mammaprint",
            f"git checkout --detach {shlex.quote(args.source_commit)}",
            *apply_overlay,
            "uv sync --frozen",
            "nvidia-smi --query-gpu=name,memory.total --format=csv",
            "uv run --frozen python -c "
            + shlex.quote(
                'import torch; assert torch.cuda.is_available(), "PyTorch CUDA is unavailable"; '
                f'assert {args.gpu!r} in torch.cuda.get_device_name(0), "Expected {args.gpu}"'
            ),
            shlex.join(hydra),
        ]
    )


def job(args: argparse.Namespace) -> dict[str, Any]:
    gpu = resolve_gpu(args.gpu)
    mounts, volumes = resolve_storage(
        storages=[storage.secure.DATA, storage.secure.PROJECTS]
    )
    serialize = client.ApiClient().sanitize_for_serialization
    volume_mounts = []
    for mount in mounts:
        spec = serialize(mount)
        # WSIs are read-only; the project mount receives the per-slide Parquets.
        if not spec["mountPath"].startswith("/mnt/projects"):
            spec["readOnly"] = True
        volume_mounts.append(spec)
    volume_mounts += [
        {"name": "shm", "mountPath": "/dev/shm"},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    volume_specs = [serialize(volume) for volume in volumes] + [
        {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "16Gi"}},
        {"name": "scratch", "emptyDir": {}},
    ]

    def secret(name: str, secret_name: str, key: str) -> dict[str, Any]:
        return {
            "name": name,
            "valueFrom": {"secretKeyRef": {"name": secret_name, "key": key}},
        }

    env = [
        {"name": "MLFLOW_TRACKING_URI", "value": "http://mlflow-s3.rationai-mlflow"},
        {"name": "MLFLOW_TRACKING_USERNAME", "value": "kissmi"},
        {"name": "MLFLOW_HTTP_REQUEST_TIMEOUT", "value": "600"},
        {"name": "HTTPS_PROXY", "value": HTTPS_PROXY},
        {"name": "NO_PROXY", "value": f"{NO_PROXY},mlflow-s3.rationai-mlflow"},
        {"name": "TMPDIR", "value": "/scratch"},
        {"name": "HF_HOME", "value": "/scratch/huggingface"},
        {"name": "UV_CACHE_DIR", "value": "/scratch/uv-cache"},
        {"name": "GIT_CONFIG_GLOBAL", "value": "/scratch/gitconfig"},
        {"name": "HYDRA_FULL_ERROR", "value": "1"},
        secret("HF_TOKEN", args.hf_secret_name, "token"),
        secret("VCS_USER", "gitlab-deploy-token", "username"),
        secret("VCS_PASSWORD", "gitlab-deploy-token", "password"),
    ]
    resources = {"cpu": str(args.cpu), "memory": args.memory, **gpu.limits}
    pod: dict[str, Any] = {
        "restartPolicy": "Never",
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
                "command": ["/bin/bash", "-c", _script(args)],
                "securityContext": {
                    "allowPrivilegeEscalation": False,
                    "capabilities": {"drop": ["ALL"]},
                },
                "resources": {"requests": resources, "limits": resources},
                "volumeMounts": volume_mounts,
                "env": env,
            }
        ],
    }
    if gpu.node_selector:
        pod["nodeSelector"] = gpu.node_selector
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
                "mammaprint/embedding": f"l{args.level}/{args.mask}/{args.encoder}@{args.encoder_revision}/uncapped",
                "mammaprint/shard": f"{args.shard_index}/{args.shard_count}",
                "mammaprint/overlay-sha256": args.overlay_sha256,
            },
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 604800,
            "template": {"spec": pod},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", default="kubas-cluster")
    parser.add_argument("--namespace", default="rationai-jobs-ns")
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--level", type=int, choices=(0, 1, 2, 3, 4, 5), required=True)
    parser.add_argument(
        "--mask", choices=("tissue_only", "cancer_mask"), default="tissue_only"
    )
    parser.add_argument("--encoder", choices=tuple(REVISIONS), default="h_optimus_1")
    parser.add_argument("--encoder-revision")
    parser.add_argument(
        "--source-commit", default=PUBLISHED, help="Published commit to run"
    )
    parser.add_argument("--gpu", choices=("A40", "H100", "A100"), default="A40")
    parser.add_argument("--cpu", type=int, default=24)
    parser.add_argument("--memory", default="64Gi")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument(
        "--overlay-file",
        action="append",
        default=[],
        help="Apply the local diff of this path against --source-commit in the pod",
    )
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument("--hf-token-env", metavar="ENV_VAR")
    auth.add_argument("--hf-secret-name")
    parser.add_argument(
        "--submit", action="store_true", help="Create the Job after explicit approval"
    )
    args = parser.parse_args()

    args.encoder_revision = args.encoder_revision or REVISIONS[args.encoder]
    if not re.fullmatch(r"[0-9a-f]{40}", args.encoder_revision):
        parser.error("--encoder-revision must be a pinned 40-character model commit")
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,57}[a-z0-9])?", args.job_name):
        parser.error("--job-name must be a DNS label of at most 59 characters")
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
    published = subprocess.run(
        ["git", "branch", "-r", "--contains", args.source_commit],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not published:
        parser.error(
            f"{args.source_commit} is not on any remote branch; the pod cannot check it out"
        )
    if args.hf_token_env:
        args.hf_secret_name = f"{args.job_name}-hf"
    elif args.hf_secret_name is None:
        args.hf_secret_name = "huggingface-secret"

    if not 0 <= args.shard_index < args.shard_count:
        parser.error("Require 0 <= --shard-index < --shard-count")
    args.overlay, args.overlay_sha256 = "", ""
    if args.overlay_file:
        patch = subprocess.check_output(
            [
                "git",
                "diff",
                "--binary",
                "--no-ext-diff",
                args.source_commit,
                "--",
                *args.overlay_file,
            ],
            cwd=ROOT,
        )
        if not patch:
            parser.error("The overlay files do not differ from --source-commit")
        args.overlay_sha256 = hashlib.sha256(patch).hexdigest()
        args.overlay = base64.b64encode(gzip.compress(patch, mtime=0)).decode("ascii")
    elif args.shard_count > 1:
        parser.error(
            "Sharding needs the embeddings.py change: pass --overlay-file preprocessing/embeddings.py"
        )
    payload = job(args)
    if not args.submit:
        print(json.dumps(payload, indent=2))
        return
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
        input=json.dumps(payload),
        text=True,
        check=True,
    )


if __name__ == "__main__":
    main()
