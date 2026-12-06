"""Render the FCOS-x101 mitosis detection Job; prints JSON unless --submit (needs explicit approval)."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any

from kube_jobs import storage
from kube_jobs.constants import CLUSTER, JOB_NAMESPACE
from kube_jobs.resolve_gpu import resolve_gpu
from kube_jobs.resolve_storage import resolve_storage
from kubernetes import client

from scripts.preprocessing.run_l1_dataset_a40 import IMAGE, _environment


ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "preprocessing" / "mitosis_fcos.py"
CM5_SELECTION_RUN = "6d2c5bc4b2de4f2b9ef5987a163f2518"
CM5_SELECTION_DIGEST = (
    "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
)


def _script(args: argparse.Namespace, worker: bytes) -> str:
    payload = base64.b64encode(gzip.compress(worker, mtime=0)).decode()
    command = [
        "uv", "run", "--frozen", "python", "-m", "preprocessing.mitosis_fcos",
        "--selection-run-id", CM5_SELECTION_RUN,
        "--selection-digest", CM5_SELECTION_DIGEST,
        "--work-dir", "/scratch/mitosis",
        "--runtime-id", f"{args.image}@git:{args.source_commit}+worker:{hashlib.sha256(worker).hexdigest()}",
        "--shard", str(args.shard if args.parallel == 1 else -1), "--shard-offset", str(args.shard_offset),
        "--num-shards", str(args.num_shards),
        "--overlays", str(args.overlays),
        "--batch-size", str(args.batch_size), "--workers", str(args.workers),
    ]  # fmt: skip
    if args.limit:
        command += ["--limit", str(args.limit)]
    return "\n".join(
        [
            "set +x",
            "set -euo pipefail",
            'git config --global --replace-all url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf "ssh://git@gitlab.ics.muni.cz/"',
            'git config --global --add url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf "https://gitlab.ics.muni.cz/"',
            "git clone https://github.com/RationAI/mammaprint.git /scratch/mammaprint",
            "cd /scratch/mammaprint",
            f"git checkout --detach {shlex.quote(args.source_commit)}",
            f"printf '%s' {shlex.quote(payload)} | base64 --decode | gzip -dc > preprocessing/mitosis_fcos.py",
            f"echo '{hashlib.sha256(worker).hexdigest()}  preprocessing/mitosis_fcos.py' | sha256sum -c -",
            "uv sync --frozen",
            "nvidia-smi --query-gpu=name,memory.total --format=csv",
            shlex.join(command),
        ]
    )


def job(args: argparse.Namespace) -> dict[str, Any]:
    worker = WORKER.read_bytes()
    gpu = resolve_gpu(args.gpu)
    mounts, volumes = resolve_storage(
        storages=[storage.secure.DATA, storage.secure.PROJECTS]
    )
    serialize = client.ApiClient().sanitize_for_serialization
    volume_mounts = [dict(serialize(mount), readOnly=True) for mount in mounts]
    volume_mounts += [
        {"name": "shm", "mountPath": "/dev/shm"},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    volume_specs = [serialize(volume) for volume in volumes]
    volume_specs += [
        {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "8Gi"}},
        {"name": "scratch", "emptyDir": {"sizeLimit": "24Gi"}},
    ]
    resources = {
        "cpu": str(args.cpus),
        "memory": "32Gi",
        "ephemeral-storage": "30Gi",
        **gpu.limits,
    }
    env = [
        item for item in _environment() if item["name"] not in {"HF_TOKEN", "HF_HOME"}
    ]
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": args.job_name,
            "namespace": args.namespace,
            "labels": {"created_by": "kissmi"},
            "annotations": {
                "mammaprint/source-commit": args.source_commit,
                "mammaprint/worker-sha256": hashlib.sha256(worker).hexdigest(),
                "mammaprint/cluster-context": args.context,
            },
        },
        "spec": {
            **(
                {"backoffLimit": 0}
                if args.parallel == 1
                else {
                    # One pod per shard; each index retries once on its own.
                    "completionMode": "Indexed",
                    "completions": args.parallel,
                    "parallelism": args.concurrency or args.parallel,
                    "backoffLimitPerIndex": 1,
                    "maxFailedIndexes": args.parallel,
                }
            ),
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
                            "command": ["/bin/bash", "-c", _script(args, worker)],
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
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", default=CLUSTER)
    parser.add_argument("--namespace", default=JOB_NAMESPACE)
    parser.add_argument("--job-name", default="mammaprint-mitosis-fcos-smoke")
    parser.add_argument("--gpu", choices=("A40", "H100"), default="A40")
    parser.add_argument(
        "--source-commit", default="HEAD", help="Pushed commit to check out"
    )
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument(
        "--limit", type=int, default=10, help="Seeded train slides; 0 = all"
    )
    parser.add_argument("--shard", type=int, default=0, help="Single-pod shard")
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Pods in an Indexed Job (one shard each)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=0,
        help="Max pods (GPUs) running at once; 0 = all shards at once",
    )
    parser.add_argument(
        "--shard-offset",
        type=int,
        default=0,
        help="First shard of this Job (to split GPU types)",
    )
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--overlays", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument(
        "--submit", action="store_true", help="Create the Job (explicit approval only)"
    )
    args = parser.parse_args()
    if args.parallel > 1 and args.shard_offset + args.parallel > args.num_shards:
        parser.error("--shard-offset + --parallel exceeds --num-shards")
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
    manifest = json.dumps(job(args), indent=2)
    if args.submit:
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
