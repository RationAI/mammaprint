"""Render the E626 3-arm parallel A40 GPU Job manifest locally (E608 Prov-GigaPath LP-FT). Never submits it.

Hard safety gate: refuses to emit a submittable manifest until the prerequisite I06
Prov-GigaPath L1 CM5 residual90 dataset YAML card exists with verified MLflow URIs
(no '<run_id>' placeholders) and gated Hugging Face access is confirmed.
Pass --allow-placeholder ONLY for offline structural preview/testing.
"""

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
JOB = "mammaprint-e626-gigapath-longnet-antigrok-a40-20261211"
REPOSITORY = "https://github.com/RationAI/mammaprint.git"
REMOTE_BASE = "857b0cd8d730dfa280e94d88d813b0acb642ff19"
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
DEFAULT_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_prov_gigapath/l1.yaml"
OUTPUT_ROOT = "/mnt/projects/mammaprint/grokking-diagnostics/e626-gigapath-longnet-antigrok-20261211"
GIGAPATH_PIP_SPEC = "git+https://github.com/prov-gigapath/prov-gigapath.git"
TORCHSCALE_PIP_SPEC = "torchscale==0.3.0"
GIGAPATH_EXTRA_DEPS = ("einops>=0.8.0", "fairscale>=0.4.13")
OVERLAY_PATHS = (
    "ml/models/heads/linear.py",
    "scripts/ml/grokking_fold_utils.py",
    "scripts/ml/run_e626_gigapath_longnet_antigrok_diag.py",
)
ARMS = (
    "e608_baseline_single_stage",
    "e626_lpft_antigrok",
    "e626_lpft_high_wd",
)
PREFIX = "mammaprint.rationai.org/"


def build_overlay(root: Path = ROOT, base_commit: str = REMOTE_BASE) -> tuple[str, str]:
    """Build a base64+gzip git diff overlay from ``base_commit`` to HEAD for E626 files."""
    patch = subprocess.check_output(
        ["git", "diff", base_commit, "HEAD", "--", *OVERLAY_PATHS],
        cwd=root,
    )
    if not patch:
        raise ValueError("Expected non-empty E626 overlay patch against remote base")
    encoded = base64.b64encode(gzip.compress(patch, mtime=0)).decode("ascii")
    return encoded, hashlib.sha256(patch).hexdigest()


def resolve_gigapath_uris(
    *,
    root: Path = ROOT,
    card_path: Path | None = None,
    allow_placeholder: bool = False,
) -> tuple[str, str, str]:
    """Read and validate published I06 Prov-GigaPath train/val MLflow URIs."""
    resolved = card_path if card_path is not None else Path(root) / DEFAULT_CARD
    if not resolved.is_file():
        if allow_placeholder:
            return (
                "mlflow-artifacts:/3/<i06_run_id>/artifacts/prov_gigapath_residual90/embeddings_train",
                "mlflow-artifacts:/3/<i06_run_id>/artifacts/prov_gigapath_residual90/embeddings_val",
                "placeholder-missing-i06-card",
            )
        raise ValueError(
            f"Prerequisite I06 dataset card missing: {resolved}. "
            "Create and commit the Prov-GigaPath L1 CM5 residual90 dataset card "
            "with verified train/val MLflow URIs (and confirm gated Hugging Face "
            "licence/access for prov-gigapath/prov-gigapath) before rendering E626."
        )
    card_bytes = resolved.read_bytes()
    uris = yaml.safe_load(card_bytes).get("uris", {})
    train_uri, val_uri = uris.get("train"), uris.get("val")
    for split, uri in (("train", train_uri), ("val", val_uri)):
        unpublished = (
            not isinstance(uri, str)
            or not uri.startswith("mlflow-artifacts:/")
            or "<" in uri
        )
        if unpublished and not allow_placeholder:
            raise ValueError(
                f"Unpublished {split} URI in {resolved}: {uri!r}. "
                "Complete prerequisite I06 embedding production first."
            )
    return str(train_uri), str(val_uri), hashlib.sha256(card_bytes).hexdigest()


def render(
    *,
    root: Path = ROOT,
    card_path: Path | None = None,
    hf_secret_name: str = "huggingface-secret",
    allow_placeholder: bool = False,
) -> dict:
    train_uri, val_uri, card_sha = resolve_gigapath_uris(
        root=root, card_path=card_path, allow_placeholder=allow_placeholder
    )
    overlay_b64, overlay_sha = build_overlay(root)
    arm_launches = "\n".join(
        f'run_arm "{arm}" &\nPIDS+=("$!")\nARM_NAMES+=("{arm}")' for arm in ARMS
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
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --frozen python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
mkdir -p /scratch/shared-embeddings/train /scratch/shared-embeddings/val {OUTPUT_ROOT}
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
# Pre-warm torchscale + gigapath + gated Hugging Face weights once before launching parallel arms.
uv pip install --no-deps {" ".join(f'"{dep}"' for dep in GIGAPATH_EXTRA_DEPS)} "{TORCHSCALE_PIP_SPEC}" "{GIGAPATH_PIP_SPEC}"
uv run --no-sync python -c 'from scripts.ml.run_e626_gigapath_longnet_antigrok_diag import build_prov_gigapath_slide_encoder; build_prov_gigapath_slide_encoder()'
run_arm() {{
  local ARM="$1"
  local RUN_DIR="/scratch/runs/${{ARM}}"
  mkdir -p "${{RUN_DIR}}"
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 \
  uv run --no-sync python -m scripts.ml.run_e626_gigapath_longnet_antigrok_diag \
    --arm "${{ARM}}" \
    --train-dir "${{TRAIN_DIR}}" \
    --val-dir "${{VAL_DIR}}" \
    --outer-fold 1 \
    --epochs 30 \
    --grad-accum-slides 32 \
    --seed 0 \
    --output-json "{OUTPUT_ROOT}/${{ARM}}_summary.json" \
    --trajectory-jsonl "{OUTPUT_ROOT}/${{ARM}}_trajectory.jsonl" \
    > "${{RUN_DIR}}/train.log" 2>&1
}}
PIDS=()
ARM_NAMES=()
{arm_launches}
FAIL=0
for idx in "${{!PIDS[@]}}"; do
  if ! wait "${{PIDS[$idx]}}"; then
    ARM="${{ARM_NAMES[$idx]}}"
    echo "Arm ${{ARM}} failed; printing tail of log:" >&2
    tail -n 60 "/scratch/runs/${{ARM}}/train.log" 2>/dev/null >&2 || true
    FAIL=1
  fi
done
for ARM in "${{ARM_NAMES[@]}}"; do
  echo "=== Arm ${{ARM}} summary ==="
  cat "{OUTPUT_ROOT}/${{ARM}}_summary.json" 2>/dev/null || tail -n 20 "/scratch/runs/${{ARM}}/train.log" 2>/dev/null || true
done
exit "${{FAIL}}"
"""

    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "scope": "e626-prov-gigapath-longnet-lpft-antigrok-3arm-parallel-a40-dev-only",
        PREFIX + "remote-base-commit": REMOTE_BASE,
        PREFIX + "overlay-sha256": overlay_sha,
        PREFIX + "card-sha256-prov-gigapath-residual90": card_sha,
        PREFIX + "arms": ",".join(ARMS),
        PREFIX + "parallel-arms": str(len(ARMS)),
        PREFIX + "output-root": OUTPUT_ROOT,
    }
    if allow_placeholder:
        annotations[PREFIX + "submission-blocked"] = "missing-i06-prov-gigapath-uris"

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
                            "name": "e626-gigapath-longnet-antigrok",
                            "image": IMAGE,
                            "imagePullPolicy": "IfNotPresent",
                            "command": ["/bin/bash", "-c", script],
                            "resources": {
                                "requests": {
                                    "cpu": "12",
                                    "memory": "48Gi",
                                    "nvidia.com/gpu": "1",
                                },
                                "limits": {
                                    "cpu": "12",
                                    "memory": "48Gi",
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
                                {"name": "HF_HOME", "value": "/scratch/huggingface"},
                                {"name": "UV_CACHE_DIR", "value": "/scratch/uv-cache"},
                                {
                                    "name": "GIT_CONFIG_GLOBAL",
                                    "value": "/scratch/gitconfig",
                                },
                                {
                                    "name": "HF_TOKEN",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": hf_secret_name,
                                            "key": "token",
                                        }
                                    },
                                },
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
    parser.add_argument(
        "--gigapath-card",
        type=Path,
        default=None,
        help=f"Published I06 Prov-GigaPath dataset YAML card (default: {DEFAULT_CARD})",
    )
    parser.add_argument(
        "--hf-secret-name",
        default="huggingface-secret",
        help="Cluster Secret name holding the gated Hugging Face token under key 'token'",
    )
    parser.add_argument(
        "--allow-placeholder",
        action="store_true",
        help="Allow preview rendering with placeholder URIs when I06 card is not yet published",
    )
    parser.add_argument("--write", type=Path, help="Write the manifest to this path")
    args = parser.parse_args()
    text = (
        json.dumps(
            render(
                card_path=args.gigapath_card,
                hf_secret_name=args.hf_secret_name,
                allow_placeholder=args.allow_placeholder,
            ),
            indent=2,
        )
        + "\n"
    )
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
