"""Render the CPU Job that replays the nine H-optimus-1 L1 MIL checkpoints on validation.

The pod checks out the published training commit, writes the local
``scripts/ml/export_h1_mil_validation.py`` from an embedded, hash-pinned payload and
runs it against the project volume. Without ``--submit`` the manifest is printed;
``--submit`` creates it with kubectl and needs explicit approval.
"""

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
from kube_jobs.constants import HTTPS_PROXY, NO_PROXY
from kube_jobs.resolve_storage import resolve_storage
from kubernetes import client


ROOT = Path(__file__).resolve().parents[2]
WORKER = "scripts/ml/export_h1_mil_validation.py"
PUBLISHED = "e7b1827ce5c8b2e52173baacdd161ba0c72ad6ba"
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"


def _script(args: argparse.Namespace, payload: str, digest: str) -> str:
    return "\n".join(
        [
            "set +x",
            "set -euo pipefail",
            "umask 077",
            'git config --global --replace-all url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf "ssh://git@gitlab.ics.muni.cz/"',
            'git config --global --add url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf "https://gitlab.ics.muni.cz/"',
            "git clone https://github.com/RationAI/mammaprint.git /scratch/mammaprint",
            "cd /scratch/mammaprint",
            f"git checkout --detach {shlex.quote(args.source_commit)}",
            f"printf '%s' {shlex.quote(payload)} | base64 --decode | gzip -dc > {WORKER}",
            f"echo {digest}'  '{WORKER} | sha256sum --check --status",
            "uv sync --frozen",
            shlex.join(
                [
                    "uv",
                    "run",
                    "--frozen",
                    "python",
                    "-m",
                    "scripts.ml.export_h1_mil_validation",
                    "--output",
                    args.output,
                ]
            ),
        ]
    )


def job(args: argparse.Namespace) -> dict[str, Any]:
    source = (ROOT / WORKER).read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    payload = base64.b64encode(gzip.compress(source, mtime=0)).decode("ascii")
    mounts, volumes = resolve_storage(storages=[storage.secure.PROJECTS])
    serialize = client.ApiClient().sanitize_for_serialization
    resources = {"cpu": str(args.cpu), "memory": args.memory}

    def secret(name: str, key: str) -> dict[str, Any]:
        return {
            "name": name,
            "valueFrom": {"secretKeyRef": {"name": "gitlab-deploy-token", "key": key}},
        }

    pod = {
        "restartPolicy": "Never",
        "securityContext": {
            "runAsNonRoot": True,
            "runAsUser": 1000,
            "runAsGroup": 1000,
            "seccompProfile": {"type": "RuntimeDefault"},
        },
        "volumes": [serialize(v) for v in volumes]
        + [{"name": "scratch", "emptyDir": {}}],
        "containers": [
            {
                "name": args.job_name,
                "image": IMAGE,
                "imagePullPolicy": "Always",
                "command": ["/bin/bash", "-c", _script(args, payload, digest)],
                "securityContext": {
                    "allowPrivilegeEscalation": False,
                    "capabilities": {"drop": ["ALL"]},
                },
                "resources": {"requests": resources, "limits": resources},
                "volumeMounts": [serialize(m) for m in mounts]
                + [{"name": "scratch", "mountPath": "/scratch"}],
                "env": [
                    {
                        "name": "MLFLOW_TRACKING_URI",
                        "value": "http://mlflow-s3.rationai-mlflow",
                    },
                    {"name": "MLFLOW_TRACKING_USERNAME", "value": "kissmi"},
                    {"name": "MLFLOW_HTTP_REQUEST_TIMEOUT", "value": "600"},
                    {"name": "HTTPS_PROXY", "value": HTTPS_PROXY},
                    {
                        "name": "NO_PROXY",
                        "value": f"{NO_PROXY},mlflow-s3.rationai-mlflow",
                    },
                    {"name": "TMPDIR", "value": "/scratch"},
                    {"name": "UV_CACHE_DIR", "value": "/scratch/uv-cache"},
                    {"name": "GIT_CONFIG_GLOBAL", "value": "/scratch/gitconfig"},
                    {"name": "OMP_NUM_THREADS", "value": str(args.cpu)},
                    {"name": "HYDRA_FULL_ERROR", "value": "1"},
                    secret("VCS_USER", "username"),
                    secret("VCS_PASSWORD", "password"),
                ],
            }
        ],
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
                "mammaprint/worker-sha256": digest,
                "mammaprint/output": args.output,
            },
        },
        "spec": {
            "backoffLimit": 0,
            "activeDeadlineSeconds": args.deadline_hours * 3600,
            "ttlSecondsAfterFinished": 604800,
            "template": {"spec": pod},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", default="kubas-cluster")
    parser.add_argument("--namespace", default="rationai-jobs-ns")
    parser.add_argument("--job-name", default="mp-h1-l1-mil-val-export-20261206")
    parser.add_argument(
        "--output",
        default="/mnt/projects/mammaprint/h1-mil-validation-export-20261206",
    )
    parser.add_argument("--source-commit", default=PUBLISHED)
    parser.add_argument("--cpu", type=int, default=8)
    parser.add_argument("--memory", default="32Gi")
    parser.add_argument("--deadline-hours", type=int, default=12)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if not subprocess.run(
        ["git", "branch", "-r", "--contains", args.source_commit],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip():
        parser.error(f"{args.source_commit} is not on any remote branch")
    payload = job(args)
    if not args.submit:
        print(json.dumps(payload, indent=2))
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
