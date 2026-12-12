"""Render the E631 5-fold x 3-seed MIG-1g.10gb GPU Job manifest locally (E624 OOF follow-up). Never submits it."""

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
JOB = "mammaprint-e631-h1-abmil-antigrok-oof-mig10-20261211"
REPOSITORY = "https://github.com/RationAI/mammaprint.git"
REMOTE_BASE = "857b0cd8d730dfa280e94d88d813b0acb642ff19"
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml"
OUTPUT_ROOT = "/mnt/projects/mammaprint/grokking-diagnostics/e631-h1-abmil-antigrok-oof-20261211"
OVERLAY_PATHS = (
    "ml/models/aggregators/attention.py",
    "ml/models/attention_diagnostics.py",
    "ml/models/encoders/tile_projector.py",
    "ml/models/heads/linear.py",
    "scripts/ml/e563_ridge_helpers.py",
    "scripts/ml/grokking_fold_utils.py",
    "scripts/ml/run_e624_h1_abmil_antigrok_diag.py",
    "scripts/ml/run_e631_h1_abmil_antigrok_oof.py",
    CARD,
)
ARMS = ("e631_antigrok_512_cos", "e631_antigrok_512_repl_cos")
NUM_WORKERS = 4
PREFIX = "mammaprint.rationai.org/"


def build_overlay(root: Path = ROOT, base_commit: str = REMOTE_BASE) -> tuple[str, str]:
    """Build a base64+gzip git diff overlay from ``base_commit`` to HEAD for E631 files."""
    patch = subprocess.check_output(
        ["git", "diff", "--full-index", base_commit, "HEAD", "--", *OVERLAY_PATHS],
        cwd=root,
    )
    if not patch:
        raise ValueError("Expected non-empty E631 overlay patch against remote base")
    encoded = base64.b64encode(gzip.compress(patch, mtime=0)).decode("ascii")
    return encoded, hashlib.sha256(patch).hexdigest()


def render(root: Path = ROOT) -> dict:
    card_bytes = (Path(root) / CARD).read_bytes()
    uris = yaml.safe_load(card_bytes)["uris"]
    train_uri, val_uri = uris["train"], uris["val"]
    for split, uri in (("train", train_uri), ("val", val_uri)):
        if (
            not isinstance(uri, str)
            or not uri.startswith("mlflow-artifacts:/")
            or "<" in uri
        ):
            raise ValueError(f"Unpublished {split} URI in {CARD}")

    overlay_b64, overlay_sha = build_overlay(root)
    worker_launches = "\n".join(
        f'run_worker "{w}" &\nPIDS+=("$!")\nWORKERS+=("{w}")'
        for w in range(NUM_WORKERS)
    )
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
nvidia-smi --query-gpu=name,memory.total --format=csv || nvidia-smi -L
uv run --frozen python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
mkdir -p /scratch/shared-embeddings/train /scratch/shared-embeddings/val {OUTPUT_ROOT}/fits
uv run --frozen python - <<'PY'
from pathlib import Path
import mlflow

for split, uri in (("train", "{train_uri}"), ("val", "{val_uri}")):
    out = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=uri,
            dst_path=f"/scratch/shared-embeddings/{{split}}",
        )
    )
    parquets = list(out.glob("*.parquet"))
    if not parquets:
        nested = list(out.rglob("*.parquet"))
        if not nested:
            raise RuntimeError(f"No parquet files found under {{out}} for {{split}}")
        out = nested[0].parent
    print(f"Staged {{split}}: {{out}} ({{len(list(out.glob('*.parquet')))}} parquet files)", flush=True)
    Path(f"/scratch/shared-embeddings/{{split}}_dir.txt").write_text(str(out), encoding="utf-8")
PY
TRAIN_DIR="$(cat /scratch/shared-embeddings/train_dir.txt)"
VAL_DIR="$(cat /scratch/shared-embeddings/val_dir.txt)"
mkdir -p /scratch/memmap-embeddings/train /scratch/memmap-embeddings/val
uv run --frozen python -m scripts.ml.grokking_fold_utils \
  --convert-parquet-dir "${{TRAIN_DIR}}" \
  --dst-dir /scratch/memmap-embeddings/train \
  --workers 8
uv run --frozen python -m scripts.ml.grokking_fold_utils \
  --convert-parquet-dir "${{VAL_DIR}}" \
  --dst-dir /scratch/memmap-embeddings/val \
  --workers 8
rm -rf /scratch/shared-embeddings/train /scratch/shared-embeddings/val
TRAIN_DIR="/scratch/memmap-embeddings/train"
VAL_DIR="/scratch/memmap-embeddings/val"
run_worker() {{
  local IDX="$1"
  local RUN_DIR="/scratch/runs/worker_${{IDX}}"
  mkdir -p "${{RUN_DIR}}"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  uv run --frozen python -m scripts.ml.run_e631_h1_abmil_antigrok_oof \
    --train-dir "${{TRAIN_DIR}}" \
    --val-dir "${{VAL_DIR}}" \
    --fit-dir "{OUTPUT_ROOT}/fits" \
    --epochs 50 \
    --train-tile-cap 512 \
    --grad-accum-slides 8 \
    --worker-index "${{IDX}}" \
    --num-workers {NUM_WORKERS} \
    --workers 2 \
    > "${{RUN_DIR}}/train.log" 2>&1
}}
PIDS=()
WORKERS=()
{worker_launches}
FAIL=0
for idx in "${{!PIDS[@]}}"; do
  if ! wait "${{PIDS[$idx]}}"; then
    W="${{WORKERS[$idx]}}"
    echo "Worker ${{W}} failed; printing tail of log:" >&2
    tail -n 60 "/scratch/runs/worker_${{W}}/train.log" 2>/dev/null >&2 || true
    FAIL=1
  fi
done
if [ "${{FAIL}}" -ne 0 ]; then
  exit "${{FAIL}}"
fi
uv run --frozen python -m scripts.ml.run_e631_h1_abmil_antigrok_oof \
  --train-dir "${{TRAIN_DIR}}" \
  --val-dir "${{VAL_DIR}}" \
  --fit-dir "{OUTPUT_ROOT}/fits" \
  --workers 8 \
  --aggregate \
  --output-json "{OUTPUT_ROOT}/aggregate.json"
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
                PREFIX + "scope": "e631-h1-l1-cm5-residual90-abmil-antigrok-5fold-3seed-oof-mig10-dev-only",
                PREFIX + "remote-base-commit": REMOTE_BASE,
                PREFIX + "overlay-sha256": overlay_sha,
                PREFIX + "card-sha256-h1-residual90": hashlib.sha256(
                    card_bytes
                ).hexdigest(),
                PREFIX + "arms": ",".join(ARMS),
                PREFIX + "parallel-workers": str(NUM_WORKERS),
                PREFIX + "total-fits": "30",
                PREFIX + "storage-cache": "shared-float32-npy-memmap",
                PREFIX + "output-root": OUTPUT_ROOT,
            },
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 604800,
            "template": {
                "metadata": {"labels": {"app": JOB}},
                "spec": {
                    "restartPolicy": "Never",
                    "securityContext": {
                        "runAsNonRoot": True,
                        "runAsUser": 1000,
                        "runAsGroup": 1000,
                        "seccompProfile": {"type": "RuntimeDefault"},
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
                            "emptyDir": {"medium": "Memory", "sizeLimit": "4Gi"},
                        },
                        {"name": "scratch", "emptyDir": {}},
                    ],
                    "containers": [
                        {
                            "name": "e631-h1-abmil-antigrok-oof",
                            "image": IMAGE,
                            "imagePullPolicy": "IfNotPresent",
                            "command": ["/bin/bash", "-c", script],
                            "resources": {
                                "requests": {
                                    "cpu": "8",
                                    "memory": "36Gi",
                                    "nvidia.com/mig-1g.10gb": "1",
                                },
                                "limits": {
                                    "cpu": "8",
                                    "memory": "36Gi",
                                    "nvidia.com/mig-1g.10gb": "1",
                                },
                            },
                            "env": [
                                {
                                    "name": "PYTORCH_CUDA_ALLOC_CONF",
                                    "value": "expandable_segments:True",
                                },
                                {
                                    "name": "MLFLOW_TRACKING_URI",
                                    "value": "https://mlflow-s3.rationai.cloud.trusted.e-infra.cz",
                                },
                                {
                                    "name": "MLFLOW_TRACKING_USERNAME",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": "mlflow-credentials",
                                            "key": "MLFLOW_TRACKING_USERNAME",
                                        }
                                    },
                                },
                                {
                                    "name": "MLFLOW_TRACKING_PASSWORD",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": "mlflow-credentials",
                                            "key": "MLFLOW_TRACKING_PASSWORD",
                                        }
                                    },
                                },
                                {
                                    "name": "AWS_ACCESS_KEY_ID",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": "mlflow-credentials",
                                            "key": "AWS_ACCESS_KEY_ID",
                                        }
                                    },
                                },
                                {
                                    "name": "AWS_SECRET_ACCESS_KEY",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": "mlflow-credentials",
                                            "key": "AWS_SECRET_ACCESS_KEY",
                                        }
                                    },
                                },
                                {
                                    "name": "VCS_USER",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": "gitlab-token",
                                            "key": "VCS_USER",
                                        }
                                    },
                                },
                                {
                                    "name": "VCS_PASSWORD",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": "gitlab-token",
                                            "key": "VCS_PASSWORD",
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
