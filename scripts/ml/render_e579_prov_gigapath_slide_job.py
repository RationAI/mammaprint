"""Render the E579 (I12) frozen Prov-GigaPath LongNet slide-encoder A40 GPU Job.

Never submits it. Reads the four E573 tile-embedding shard run IDs from
``configs/data/embedded/cancer_mask_5_qc_residual90_prov_gigapath/l1.yaml``.
While the E573 card holds ``<run_id>`` placeholders, rendering emits a draft
manifest that the worker refuses; pass ``--require-published`` after all four
E573 embedding shards finish and the card is committed with verified run IDs.

References dedicated immutable Secret ``<job-name>-hf`` (key ``token``), to be
created ONLY at submission time with ``scripts/preprocessing/hf_job_auth.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
from pathlib import Path

from scripts.ml.prov_gigapath_longnet import (
    DEFAULT_SLIDE_CARD,
    GIGAPATH_CODE_COMMIT,
    GIGAPATH_HF_REPO,
    GIGAPATH_HF_REVISION,
    GIGAPATH_MODEL_ARCH,
    GIGAPATH_PIP_SPECS,
)
from scripts.ml.render_e85_e86_storage_local_fit import PROJECT
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
from scripts.ml.render_e566_h1_spatial_tile_budget_job import CUSTODY, WITNESS
from scripts.ml.render_e573_prov_gigapath_embed_jobs import (
    CARD as TILE_CARD,
    CHECKOUT,
    REMOTE_BASE,
    REPOSITORY,
)
from scripts.ml.render_e573_prov_gigapath_ridge_job import shard_uris
from scripts.ml.render_e586_h1_fold_ensemble_job import witnesses
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    IMAGE,
    NAMESPACE,
    PAYLOAD_ENV,
    ROOT,
    _package_payload,
)
from scripts.ml.run_e586_h1_fold_ensemble import ARTIFACTS, MANIFEST


JOB = "mammaprint-e579-gigapath-slide-a40-20261211"
ENTRY = "scripts.ml.run_e579_prov_gigapath_slide_embed_and_ridge"
E563_INPUT = "/fit-input/e563"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/e579"
WEIGHTS_CACHE = "/scratch/gigapath-weights"
CPU = "8"
MEMORY = "32Gi"
SHM = "8Gi"


def _bootstrap(worker: list[str], payload_sha: str) -> str:
    decode = "\n".join(
        (
            "import base64, gzip, hashlib, json, os",
            "from pathlib import Path",
            f"payload = base64.b64decode(os.environ.pop({PAYLOAD_ENV!r}), validate=True)",
            f'if hashlib.sha256(payload).hexdigest() != "{payload_sha}":',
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
    pip_install = shlex.join(("uv", "pip", "install", "--no-deps", *GIGAPATH_PIP_SPECS))
    prewarm = shlex.join(
        (
            "uv",
            "run",
            "--no-sync",
            "python",
            "-c",
            "from scripts.ml.prov_gigapath_longnet import download_slide_encoder_weights, install_pytorch_flash_attn_shim; "
            "install_pytorch_flash_attn_shim(); "
            f"p = download_slide_encoder_weights(cache_dir={WEIGHTS_CACHE!r}); "
            "print(f'Prewarmed slide encoder weights: {p}', flush=True)",
        )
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
            pip_install,
            shlex.join(("mkdir", "-p", SCRATCH, WEIGHTS_CACHE)),
            "nvidia-smi --query-gpu=name,memory.total --format=csv",
            shlex.join(("uv", "run", "--no-sync", "python", "-c", check)),
            prewarm,
            "exec " + shlex.join(worker),
        )
    )


def render(*, require_published: bool = False, root: Path = ROOT) -> dict:
    if len(JOB) > 57 or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", JOB):
        raise ValueError("Invalid Kubernetes job name (the -hf Secret suffix must fit)")
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    recorded = json.loads((ROOT / WITNESS).read_bytes())
    config["e563"] = {
        "directory": E563_INPUT,
        "manifest_sha256": recorded["manifest_sha256"],
        "head_sha256": recorded["head_sha256"],
    }
    config["witnesses"] = witnesses(recorded)
    custody = json.loads((ROOT / CUSTODY).read_bytes())["custody"]
    config["coordinates"] = {
        split: {
            "tiles": custody[split]["residual90_published_reference_tiles"],
            "sha256": custody[split]["shared_clean_coordinate_sets_sha256"],
        }
        for split in ("train", "val")
    }
    shards, card_sha, pending = shard_uris(root)
    if pending and require_published:
        raise ValueError(f"{TILE_CARD} still holds <run_id> placeholders")
    config["embeddings"] = {
        "card": TILE_CARD,
        "card_sha256": card_sha,
        "shards": shards,
    }
    config_text = json.dumps(config, sort_keys=True)
    # Only ship files added or changed relative to REMOTE_BASE; the rest of the
    # repo is checked out at REMOTE_BASE in the container before overlaying.
    paths = (
        "scripts/ml/pool_magnification_masks.py",
        "scripts/ml/prov_gigapath_longnet.py",
        "scripts/ml/run_e563_h1_residual90_ridge.py",
        "scripts/ml/run_e573_prov_gigapath_ridge.py",
        "scripts/ml/run_e586_h1_fold_ensemble.py",
        ENTRY.replace(".", "/") + ".py",
    )
    payload, payload_sha = _package_payload(tuple(dict.fromkeys(paths)), config_text)
    worker = [
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        ENTRY,
        "--config",
        CONFIG_NAME,
        "--output",
        f"/fit-output/{JOB}",
        "--scratch",
        SCRATCH,
        "--weights-path",
        f"{WEIGHTS_CACHE}/slide_encoder.pth",
        "--device",
        "cuda:0",
    ]
    source_root = f"{PROJECT}/{E563_JOB}"
    resources = {"cpu": CPU, "memory": MEMORY, "nvidia.com/gpu": "1"}
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "stage": "e579-prov-gigapath-frozen-slide-encoder-and-ridge",
        PREFIX + "scope": "e579-prov-gigapath-longnet-frozen-cls-ridge-dev-only",
        PREFIX + "prerequisite-jobs": "E573 embedding shards (4 x A40), E563",
        PREFIX + "remote-base-commit": REMOTE_BASE,
        PREFIX + "source-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "encoder": f"{GIGAPATH_HF_REPO}@{GIGAPATH_HF_REVISION}",
        PREFIX + "gigapath-code-commit": GIGAPATH_CODE_COMMIT,
        PREFIX + "architecture": GIGAPATH_MODEL_ARCH,
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        PREFIX + "mlflow-experiment": "3",
        PREFIX + "input-tile-card": TILE_CARD,
        PREFIX + "output-slide-card": DEFAULT_SLIDE_CARD,
        PREFIX + "card-sha256-prov-gigapath-tiles": card_sha,
        PREFIX + "input-cards-published": "false" if pending else "true",
        PREFIX + "hf-secret": f"{JOB}-hf (create at submission with hf_job_auth)",
    }
    if pending:
        annotations[PREFIX + "submission-blocked"] = "unpublished-e573-prov-gigapath-card"

    env = [
        {"name": "MLFLOW_TRACKING_URI", "value": "http://mlflow-s3.rationai-mlflow"},
        {"name": "MLFLOW_TRACKING_USERNAME", "value": "kissmi"},
        {"name": "MLFLOW_HTTP_REQUEST_TIMEOUT", "value": "600"},
        {"name": "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "value": "false"},
        {"name": "HTTPS_PROXY", "value": "http://proxy.ics.muni.cz:3128"},
        {
            "name": "NO_PROXY",
            "value": "mlflow.rationai-mlflow,svc.cluster.local,mlflow-s3.rationai-mlflow",
        },
        {"name": "TMPDIR", "value": "/scratch"},
        {"name": "HOME", "value": "/scratch"},
        {"name": "HF_HOME", "value": "/scratch/huggingface"},
        {"name": "UV_CACHE_DIR", "value": "/scratch/uv-cache"},
        {"name": "UV_PYTHON_INSTALL_DIR", "value": "/scratch/uv-python"},
        {"name": "XDG_CACHE_HOME", "value": "/scratch/.cache"},
        {"name": "GIT_CONFIG_GLOBAL", "value": "/scratch/gitconfig"},
        {"name": "PYTHONDONTWRITEBYTECODE", "value": "1"},
        {"name": PAYLOAD_ENV, "value": payload},
        {
            "name": "HF_TOKEN",
            "valueFrom": {"secretKeyRef": {"name": f"{JOB}-hf", "key": "token"}},
        },
        {
            "name": "VCS_USER",
            "valueFrom": {
                "secretKeyRef": {"name": "gitlab-deploy-token", "key": "username"}
            },
        },
        {
            "name": "VCS_PASSWORD",
            "valueFrom": {
                "secretKeyRef": {"name": "gitlab-deploy-token", "key": "password"}
            },
        },
    ]

    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": JOB,
            "namespace": NAMESPACE,
            "labels": {"created_by": "kissmi"},
            "annotations": annotations,
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 604800,
            "template": {
                "metadata": {"labels": {"app": JOB}},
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
                            "name": "e579-prov-gigapath-slide",
                            "image": IMAGE,
                            "imagePullPolicy": "IfNotPresent",
                            "command": ["/bin/bash", "-c"],
                            "args": [_bootstrap(worker, payload_sha)],
                            "env": env,
                            "resources": {"requests": resources, "limits": resources},
                            "securityContext": {
                                "allowPrivilegeEscalation": False,
                                "capabilities": {"drop": ["ALL"]},
                            },
                            "volumeMounts": [
                                {
                                    "name": "results",
                                    "mountPath": f"/fit-input/{filename}",
                                    "subPath": path,
                                    "readOnly": True,
                                }
                                for filename, path, _ in inputs.values()
                            ]
                            + [
                                {
                                    "name": "results",
                                    "mountPath": f"{E563_INPUT}/{name}",
                                    "subPath": f"{source_root}/{name}",
                                    "readOnly": True,
                                }
                                for name in (MANIFEST, *ARTIFACTS)
                            ]
                            + [
                                {
                                    "name": "results",
                                    "mountPath": "/fit-output",
                                    "subPath": PROJECT,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="Write the manifest to this path")
    parser.add_argument("--require-published", action="store_true")
    args = parser.parse_args()
    text = json.dumps(render(require_published=args.require_published), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
