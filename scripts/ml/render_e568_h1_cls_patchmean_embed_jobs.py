"""Render the E568 H-optimus-1 CLS+patch-mean embedding GPU Jobs, one per roster shard.

Prints or writes a ``v1 List`` of Job manifests for exact submission review. It
never contacts a cluster. Each Job embeds one round-robin shard of the
1,732-slide development roster's residual90 L1 CM5 tiles on one A40 and publishes
its own MLflow run in experiment 3. Record the run IDs in the dataset card
``configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1_cls_patchmean/l1.yaml``
after the shards finish and are verified; the E568 ridge Job reads them from it.

The environment is the locked project environment (``uv sync --frozen``) of a
commit already on GitHub; the E568 worker and the repository modules it imports
are shipped as a checksummed payload and written over that checkout. Each Job
references a dedicated ``<job-name>-hf`` Secret for the gated H-optimus-1 weights.
Create it only at submission, with ``scripts/preprocessing/hf_job_auth.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
from pathlib import Path

from scripts.ml.render_e563_h1_residual90_ridge_job import card_uris
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    IMAGE,
    NAMESPACE,
    PAYLOAD_ENV,
    _package_payload,
)
from scripts.ml.run_e568_h1_cls_patchmean_embed import MODEL_ID, READOUT, REVISION
from scripts.ml.run_e584_h1_laplacian_scores import (
    MANIFEST_SHA256,
    SELECTION_DIGEST,
    SELECTION_URI,
    SOURCE_ROOTS,
)


SHARDS = 4
CPU = "16"
MEMORY = "64Gi"
SHM = "12Gi"  # memory-backed /dev/shm for the spawn DataLoader workers
BATCH = 64
WORKERS = 8
ENTRY = "scripts.ml.run_e568_h1_cls_patchmean_embed"
PREFIX = "mammaprint.rationai.org/"
PROJECT_ROOT = "/mnt/projects/mammaprint/magnification-mask-screen"
REPOSITORY = "https://github.com/RationAI/mammaprint.git"
# On GitHub (the E620 base); its pyproject.toml and uv.lock equal this branch's.
REMOTE_BASE = "857b0cd8d730dfa280e94d88d813b0acb642ff19"
CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1_cls_patchmean/l1.yaml"
SCRATCH = "/scratch/e568"
CHECKOUT = "/scratch/mammaprint"
SOURCES = (
    "preprocessing/__init__.py",
    "preprocessing/embedding_artifacts.py",
    "preprocessing/embedding_selection.py",
    "preprocessing/resolution_embeddings.py",
    "preprocessing/slide_statistics.py",
    "preprocessing/tile_encoders.py",
    "scripts/ml/magnification_mask_policies.py",
    "scripts/ml/pool_magnification_masks.py",
    "scripts/ml/run_e584_h1_laplacian_scores.py",
    ENTRY.replace(".", "/") + ".py",
)


def job_name(shard: int) -> str:
    return f"mammaprint-e568-h1-clsmean-s{shard:02d}-20261211"


def config_text() -> str:
    filename, _, checksum = FILES["reference_roster"]
    baseline, _ = card_uris("h1_residual90")
    config = {
        "reference_roster": {"path": f"/fit-input/{filename}", "sha256": checksum},
        "selection": {
            "uri": SELECTION_URI,
            "manifest_sha256": MANIFEST_SHA256,
            "digest": SELECTION_DIGEST,
        },
        "encoder": {"model_id": MODEL_ID, "revision": REVISION, "readout": READOUT},
        "baseline_archive": {"uris": baseline},
    }
    return json.dumps(config, sort_keys=True)


def bootstrap(worker: list[str], digest: str) -> str:
    decode = "\n".join(
        (
            "import base64, gzip, hashlib, json, os",
            "from pathlib import Path",
            f"payload = base64.b64decode(os.environ.pop({PAYLOAD_ENV!r}), validate=True)",
            f'if hashlib.sha256(payload).hexdigest() != "{digest}":',
            '    raise ValueError("Worker payload checksum mismatch")',
            "for name, text in json.loads(gzip.decompress(payload)).items():",
            "    path = Path(name)",
            '    if path.is_absolute() or ".." in path.parts:',
            '        raise ValueError(f"Invalid worker payload file: {name}")',
            "    path.parent.mkdir(parents=True, exist_ok=True)",
            '    path.write_text(text, encoding="utf-8")',
        )
    )
    check = (
        'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; '
        'assert "A40" in torch.cuda.get_device_name(0), "Expected an A40"'
    )
    return "\n".join(
        (
            "set +x",
            "set -euo pipefail",
            "umask 077",
            "unset MLFLOW_RUN_ID",
            'git config --global --replace-all url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf "ssh://git@gitlab.ics.muni.cz/"',
            'git config --global --add url."https://${VCS_USER}:${VCS_PASSWORD}@gitlab.ics.muni.cz/".insteadOf "https://gitlab.ics.muni.cz/"',
            shlex.join(("git", "clone", "--no-checkout", REPOSITORY, CHECKOUT)),
            f"cd {CHECKOUT}",
            f"git checkout --detach {REMOTE_BASE}",
            "uv sync --frozen",
            "unset VCS_USER VCS_PASSWORD",
            shlex.join(("python3", "-c", decode)),
            f"unset {PAYLOAD_ENV}",
            shlex.join(("mkdir", "-p", SCRATCH)),
            "nvidia-smi --query-gpu=name,memory.total --format=csv",
            shlex.join(("uv", "run", "--frozen", "python", "-c", check)),
            "exec " + shlex.join(worker),
        )
    )


def environment(name: str, payload: str) -> list[dict]:
    def secret(key: str, secret_name: str, field: str) -> dict:
        return {
            "name": key,
            "valueFrom": {"secretKeyRef": {"name": secret_name, "key": field}},
        }

    values = {
        "MLFLOW_TRACKING_URI": "http://mlflow-s3.rationai-mlflow",
        "MLFLOW_TRACKING_USERNAME": "kissmi",
        "MLFLOW_HTTP_REQUEST_TIMEOUT": "600",
        "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR": "false",
        "HTTPS_PROXY": "http://proxy.ics.muni.cz:3128",
        "NO_PROXY": "mlflow.rationai-mlflow,svc.cluster.local,mlflow-s3.rationai-mlflow",
        "TMPDIR": "/scratch",
        "HOME": "/scratch",
        "HF_HOME": "/scratch/huggingface",
        "UV_CACHE_DIR": "/scratch/uv-cache",
        "UV_PYTHON_INSTALL_DIR": "/scratch/uv-python",
        "XDG_CACHE_HOME": "/scratch/.cache",
        "GIT_CONFIG_GLOBAL": "/scratch/gitconfig",
        "PYTHONDONTWRITEBYTECODE": "1",
        PAYLOAD_ENV: payload,
    }
    return [{"name": k, "value": v} for k, v in values.items()] + [
        secret("HF_TOKEN", f"{name}-hf", "token"),
        secret("VCS_USER", "gitlab-deploy-token", "username"),
        secret("VCS_PASSWORD", "gitlab-deploy-token", "password"),
    ]


def render_shard(shard: int, shards: int = SHARDS) -> dict:
    name = job_name(shard)
    if len(name) > 57 or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", name):
        raise ValueError("Invalid Kubernetes job name (the -hf Secret suffix must fit)")
    text = config_text()
    payload, payload_sha = _package_payload(SOURCES, text)
    filename, roster_source, _ = FILES["reference_roster"]
    state = f"/split-output/{name}"
    worker = [
        "uv",
        "run",
        "--frozen",
        "python",
        "-m",
        ENTRY,
        "--config",
        CONFIG_NAME,
        "--shard",
        str(shard),
        "--shards",
        str(shards),
        "--state",
        state,
        "--scratch",
        SCRATCH,
        "--batch-size",
        str(BATCH),
        "--workers",
        str(WORKERS),
    ]
    resources = {"cpu": CPU, "memory": MEMORY, "nvidia.com/gpu": "1"}
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "stage": "e568-h1-cls-patchmean-embeddings",
        PREFIX + "scope": "l1-cm5-residual90-train-val-tiles-no-labels-no-test",
        PREFIX + "shard": f"{shard}/{shards}",
        PREFIX + "remote-base-commit": REMOTE_BASE,
        PREFIX + "source-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(text.encode()).hexdigest(),
        PREFIX + "selection-uri": SELECTION_URI,
        PREFIX + "selection-digest": SELECTION_DIGEST,
        PREFIX + "encoder": f"{MODEL_ID}@{REVISION}",
        PREFIX + "readout": READOUT,
        PREFIX + "output-root": f"{PROJECT_ROOT}/{name}",
        PREFIX + "mlflow-experiment": "3",
        PREFIX + "dataset-card": CARD,
        PREFIX + "hf-secret": f"{name}-hf (create at submission with hf_job_auth)",
    }
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": name,
            "namespace": NAMESPACE,
            "labels": {"created_by": "kissmi"},
            "annotations": annotations,
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 604800,
            "template": {
                "metadata": {"labels": {"app": name}},
                "spec": {
                    "restartPolicy": "Never",
                    "automountServiceAccountToken": False,
                    "nodeSelector": {"nvidia.com/gpu.product": "NVIDIA-A40"},
                    "securityContext": {
                        "runAsNonRoot": True,
                        "runAsUser": 1000,
                        "runAsGroup": 1000,
                        "seccompProfile": {"type": "RuntimeDefault"},
                    },
                    "volumes": [
                        {
                            "name": "wsi",
                            "persistentVolumeClaim": {
                                "claimName": "data-ro",
                                "readOnly": True,
                            },
                        },
                        {
                            "name": "results",
                            "persistentVolumeClaim": {"claimName": "projects-rw"},
                        },
                        {
                            "name": "shm",
                            "emptyDir": {"medium": "Memory", "sizeLimit": SHM},
                        },
                        {"name": "scratch", "emptyDir": {}},
                    ],
                    "containers": [
                        {
                            "name": "e568-h1-cls-patchmean",
                            "image": IMAGE,
                            "imagePullPolicy": "IfNotPresent",
                            "command": ["/bin/bash", "-c"],
                            "args": [bootstrap(worker, payload_sha)],
                            "env": environment(name, payload),
                            "resources": {"requests": resources, "limits": resources},
                            "securityContext": {
                                "allowPrivilegeEscalation": False,
                                "capabilities": {"drop": ["ALL"]},
                            },
                            "volumeMounts": [
                                {
                                    "name": "results",
                                    "mountPath": f"/fit-input/{filename}",
                                    "subPath": roster_source,
                                    "readOnly": True,
                                },
                                {
                                    "name": "results",
                                    "mountPath": "/split-output",
                                    "subPath": "mammaprint/magnification-mask-screen",
                                },
                                {
                                    "name": "wsi",
                                    "mountPath": "/mnt/data",
                                    "readOnly": True,
                                },
                                {
                                    "name": "results",
                                    "mountPath": SOURCE_ROOTS[1],
                                    "subPath": SOURCE_ROOTS[1].removeprefix(
                                        "/mnt/projects/"
                                    ),
                                    "readOnly": True,
                                },
                                {"name": "shm", "mountPath": "/dev/shm"},
                                {"name": "scratch", "mountPath": "/scratch"},
                            ],
                        }
                    ],
                },
            },
        },
    }


def render(shards: int = SHARDS) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "List",
        "items": [render_shard(shard, shards) for shard in range(shards)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", type=Path, help="Write the manifest list to this path"
    )
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
