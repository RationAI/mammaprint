"""Render the E620 fixed AttentionMIL GPU Job manifest locally. Never submits it."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
CONTEXT = "kubas-cluster"
NAMESPACE = "rationai-jobs-ns"
JOB = "mammaprint-e620-h1-attention-fixed-a40-20261211-r2"
REPOSITORY = "https://github.com/RationAI/mammaprint.git"
REMOTE_BASE = "857b0cd8d730dfa280e94d88d813b0acb642ff19"
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml"
OVERLAY_PATHS = (
    "ml/models/aggregators/attention.py",
    "ml/models/module.py",
    "configs/ml/aggregator/attention_zscored.yaml",
    "configs/experiment/ml/train_mil_h1_l1_residual90_attention_fixed.yaml",
    CARD,
)
SEEDS = (0, 1, 2)
PREFIX = "mammaprint.rationai.org/"


def build_overlay(root: Path = ROOT, base_commit: str = REMOTE_BASE) -> tuple[str, str]:
    """Build a base64+gzip git diff overlay from ``base_commit`` to HEAD for E620 files."""
    patch = subprocess.check_output(
        ["git", "diff", base_commit, "HEAD", "--", *OVERLAY_PATHS],
        cwd=root,
    )
    if not patch:
        raise ValueError("Expected non-empty E620 overlay patch against remote base")
    encoded = base64.b64encode(gzip.compress(patch, mtime=0)).decode("ascii")
    return encoded, hashlib.sha256(patch).hexdigest()


def render(root: Path = ROOT) -> dict:
    card_bytes = (Path(root) / CARD).read_bytes()
    uris = yaml.safe_load(card_bytes)["uris"]
    train_uri, val_uri = uris["train"], uris["val"]
    for split, uri in (("train", train_uri), ("val", val_uri)):
        if not isinstance(uri, str) or not uri.startswith("mlflow-artifacts:/") or "<" in uri:
            raise ValueError(f"Unpublished {split} URI in {CARD}")

    overlay_b64, overlay_sha = build_overlay(root)
    script = f"""set +x
set -euo pipefail
git config --global --replace-all url."https://${{VCS_USER}}:${{VCS_PASSWORD}}@gitlab.ics.muni.cz/".insteadOf "ssh://git@gitlab.ics.muni.cz/"
git config --global --add url."https://${{VCS_USER}}:${{VCS_PASSWORD}}@gitlab.ics.muni.cz/".insteadOf "https://gitlab.ics.muni.cz/"
git clone --no-checkout {REPOSITORY} /scratch/mammaprint
cd /scratch/mammaprint
git checkout --detach {REMOTE_BASE}
printf '%s' {overlay_b64} | base64 --decode | gzip -dc | git apply
uv sync --frozen
unset VCS_USER VCS_PASSWORD
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --frozen python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
mkdir -p /scratch/shared-embeddings/train /scratch/shared-embeddings/val
uv run --frozen python - <<'PY'
import mlflow
mlflow.artifacts.download_artifacts(artifact_uri="{train_uri}", dst_path="/scratch/shared-embeddings/train")
mlflow.artifacts.download_artifacts(artifact_uri="{val_uri}", dst_path="/scratch/shared-embeddings/val")
PY
run_seed() {{
  local SEED="$1"
  local RUN_DIR="/scratch/runs/seed_${{SEED}}"
  mkdir -p "${{RUN_DIR}}"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  uv run --frozen python -m ml.train \
    +experiment=ml/train_mil_h1_l1_residual90_attention_fixed \
    seed="${{SEED}}" \
    dataset.levels.1.uris.train=/scratch/shared-embeddings/train \
    dataset.levels.1.uris.val=/scratch/shared-embeddings/val \
    datamodule.num_workers=0 \
    ~datamodule.test \
    trainer.accelerator=gpu \
    trainer.devices=1 \
    +trainer.default_root_dir="${{RUN_DIR}}" \
    ++trainer.callbacks.model_checkpoint.dirpath="${{RUN_DIR}}/checkpoints" \
    hydra.run.dir="${{RUN_DIR}}/hydra" \
    > "${{RUN_DIR}}/train.log" 2>&1
  local BEST_CKPT
  BEST_CKPT=$(find "${{RUN_DIR}}/checkpoints" -name '*.ckpt' ! -name 'last.ckpt' | head -n 1)
  if [ -n "${{BEST_CKPT}}" ]; then
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    uv run --frozen python -m ml.train \
      +experiment=ml/train_mil_h1_l1_residual90_attention_fixed \
      mode=validate \
      checkpoint="${{BEST_CKPT}}" \
      seed="${{SEED}}" \
      dataset.levels.1.uris.train=/scratch/shared-embeddings/train \
      dataset.levels.1.uris.val=/scratch/shared-embeddings/val \
      datamodule.num_workers=0 \
      ~datamodule.test \
      trainer.accelerator=gpu \
      trainer.devices=1 \
      +trainer.default_root_dir="${{RUN_DIR}}/diag" \
      hydra.run.dir="${{RUN_DIR}}/hydra_diag" \
      "metadata.run_name=E620 fixed attention diagnostics, seed ${{SEED}}" \
      > "${{RUN_DIR}}/diag.log" 2>&1
  fi
}}
PIDS=()
for SEED in {' '.join(str(s) for s in SEEDS)}; do
  run_seed "${{SEED}}" &
  PIDS+=("$!")
done
FAIL=0
for idx in "${{!PIDS[@]}}"; do
  if ! wait "${{PIDS[$idx]}}"; then
    echo "Seed index ${{idx}} failed; printing tail of logs:" >&2
    tail -n 50 "/scratch/runs/seed_${{idx}}/train.log" "/scratch/runs/seed_${{idx}}/diag.log" 2>/dev/null >&2 || true
    FAIL=1
  fi
done
for SEED in {' '.join(str(s) for s in SEEDS)}; do
  echo "=== Seed ${{SEED}} summary ==="
  tail -n 20 "/scratch/runs/seed_${{SEED}}/train.log" "/scratch/runs/seed_${{SEED}}/diag.log" 2>/dev/null || true
done
exit "${{FAIL}}"
"""

    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": JOB,
            "namespace": NAMESPACE,
            "labels": {"created_by": "kissmi"},
            "annotations": {
                PREFIX + "target-context": CONTEXT,
                PREFIX + "scope": "e620-h1-l1-cm5-residual90-fixed-attention-mil-dev-only",
                PREFIX + "remote-base-commit": REMOTE_BASE,
                PREFIX + "overlay-sha256": overlay_sha,
                PREFIX + "card-sha256-h1-residual90": hashlib.sha256(
                    card_bytes
                ).hexdigest(),
                PREFIX + "seeds": ",".join(str(s) for s in SEEDS),
            },
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 604800,
            "template": {
                "metadata": {"labels": {"app": JOB}},
                "spec": {
                    "restartPolicy": "Never",
                    "terminationGracePeriodSeconds": 30,
                    "automountServiceAccountToken": False,
                    "securityContext": {
                        "runAsNonRoot": True,
                        "runAsUser": 1000,
                        "runAsGroup": 1000,
                        "seccompProfile": {"type": "RuntimeDefault"},
                    },
                    "nodeSelector": {
                        "nvidia.com/gpu.product": "NVIDIA-A40",
                    },
                    "volumes": [
                        {
                            "name": "data",
                            "persistentVolumeClaim": {"claimName": "data-ro"},
                        },
                        {
                            "name": "projects",
                            "persistentVolumeClaim": {"claimName": "projects-rw"},
                        },
                        {
                            "name": "shm",
                            "emptyDir": {"medium": "Memory", "sizeLimit": "8Gi"},
                        },
                        {"name": "scratch", "emptyDir": {}},
                    ],
                    "containers": [
                        {
                            "name": "e620-h1-attention-fixed",
                            "image": IMAGE,
                            "imagePullPolicy": "IfNotPresent",
                            "command": ["/bin/bash", "-c", script],
                            "resources": {
                                "requests": {
                                    "cpu": "16",
                                    "memory": "64Gi",
                                    "nvidia.com/gpu": "1",
                                },
                                "limits": {
                                    "cpu": "16",
                                    "memory": "64Gi",
                                    "nvidia.com/gpu": "1",
                                },
                            },
                            "env": [
                                {
                                    "name": "MLFLOW_TRACKING_URI",
                                    "value": "http://mlflow-s3.rationai-mlflow",
                                },
                                {"name": "MLFLOW_TRACKING_USERNAME", "value": "kissmi"},
                                {"name": "MLFLOW_HTTP_REQUEST_TIMEOUT", "value": "600"},
                                {
                                    "name": "HTTPS_PROXY",
                                    "value": "http://proxy.ics.muni.cz:3128",
                                },
                                {
                                    "name": "NO_PROXY",
                                    "value": "mlflow.rationai-mlflow,svc.cluster.local,mlflow-s3.rationai-mlflow",
                                },
                                {"name": "TMPDIR", "value": "/scratch"},
                                {"name": "HOME", "value": "/scratch"},
                                {"name": "UV_CACHE_DIR", "value": "/scratch/uv-cache"},
                                {
                                    "name": "GIT_CONFIG_GLOBAL",
                                    "value": "/scratch/gitconfig",
                                },
                                {"name": "HYDRA_FULL_ERROR", "value": "1"},
                                {
                                    "name": "VCS_USER",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": "gitlab-deploy-token",
                                            "key": "username",
                                        }
                                    },
                                },
                                {
                                    "name": "VCS_PASSWORD",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": "gitlab-deploy-token",
                                            "key": "password",
                                        }
                                    },
                                },
                            ],
                            "securityContext": {
                                "allowPrivilegeEscalation": False,
                                "capabilities": {"drop": ["ALL"]},
                            },
                            "volumeMounts": [
                                {
                                    "name": "data",
                                    "mountPath": "/mnt/data",
                                    "readOnly": True,
                                },
                                {"name": "projects", "mountPath": "/mnt/projects"},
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
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
