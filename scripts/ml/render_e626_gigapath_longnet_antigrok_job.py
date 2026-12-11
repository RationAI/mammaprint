"""Render the E626 3-arm parallel A40 GPU Job manifest locally (E608 Prov-GigaPath LP-FT).

Never submits it. Hard safety gate: refuses to emit a submittable manifest until
the prerequisite E573 (I06) Prov-GigaPath L1 CM5 residual90 dataset YAML card
has verified published MLflow run IDs / URIs (no ``<run_id>`` placeholders).
Pass ``--allow-placeholder`` ONLY to render a committed draft manifest or for
offline structural verification.

References dedicated immutable Secret ``<job-name>-hf`` (key ``token``), to be
created ONLY at submission time with ``scripts/preprocessing/hf_job_auth.py``.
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

from scripts.ml.prov_gigapath_longnet import (
    DEFAULT_TILE_CARD,
    GIGAPATH_CODE_COMMIT,
    GIGAPATH_HF_REPO,
    GIGAPATH_HF_REVISION,
    GIGAPATH_MODEL_ARCH,
    GIGAPATH_PIP_SPECS,
    resolve_gigapath_tile_card,
)


ROOT = Path(__file__).resolve().parents[2]
CONTEXT = "kubas-cluster"
NAMESPACE = "rationai-jobs-ns"
JOB = "mammaprint-e626-gigapath-longnet-antigrok-a40-20261211"
REPOSITORY = "https://github.com/RationAI/mammaprint.git"
REMOTE_BASE = "857b0cd8d730dfa280e94d88d813b0acb642ff19"
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
DEFAULT_CARD = DEFAULT_TILE_CARD
OUTPUT_ROOT = (
    "/mnt/projects/mammaprint/grokking-diagnostics/"
    "e626-gigapath-longnet-antigrok-20261211"
)
WEIGHTS_CACHE = "/scratch/gigapath-weights"
OVERLAY_PATHS = (
    "ml/models/heads/linear.py",
    "scripts/ml/grokking_fold_utils.py",
    "scripts/ml/prov_gigapath_longnet.py",
    "scripts/ml/run_e626_gigapath_longnet_antigrok_diag.py",
)
ARMS = (
    "e608_baseline_single_stage",
    "e626_lpft_antigrok",
    "e626_lpft_high_wd",
)
PREFIX = "mammaprint.rationai.org/"


def build_overlay(root: Path = ROOT, base_commit: str = REMOTE_BASE) -> tuple[str, str]:
    """Build a base64+gzip git diff overlay from ``base_commit`` to working tree for E626 files."""
    tracked: list[str] = []
    untracked: list[str] = []
    for rel_path in OVERLAY_PATHS:
        chk = subprocess.run(
            ["git", "ls-files", "--error-unmatch", rel_path],
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if chk.returncode == 0:
            tracked.append(rel_path)
        else:
            untracked.append(rel_path)
    chunks: list[bytes] = []
    if tracked:
        chunks.append(
            subprocess.check_output(
                ["git", "diff", base_commit, "--", *tracked],
                cwd=root,
            )
        )
    for rel_path in untracked:
        res = subprocess.run(
            ["git", "diff", "--no-index", "--", "/dev/null", rel_path],
            cwd=root,
            capture_output=True,
        )
        if res.returncode not in (0, 1):
            raise subprocess.CalledProcessError(
                res.returncode, res.args, res.stdout, res.stderr
            )
        chunks.append(res.stdout)
    patch = b"".join(chunks)
    if not patch:
        raise ValueError("Expected non-empty E626 overlay patch against remote base")
    encoded = base64.b64encode(gzip.compress(patch, mtime=0)).decode("ascii")
    return encoded, hashlib.sha256(patch).hexdigest()


def _staging_python(card_info: dict) -> str:
    if card_info["layout"] == "sharded":
        shards_json = json.dumps(card_info["shards"], sort_keys=True)
        return f"""from pathlib import Path
import json, shutil
import mlflow

shards = json.loads({shards_json!r})
dest = Path("/scratch/shared-embeddings/all")
dest.mkdir(parents=True, exist_ok=True)
seen = 0
for shard, base_uri in sorted(shards.items(), key=lambda kv: int(kv[0])):
    stage = Path(f"/scratch/shared-embeddings/shard_{{shard}}")
    stage.mkdir(parents=True, exist_ok=True)
    out = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=f"{{base_uri}}/embeddings",
            dst_path=str(stage),
        )
    )
    parquets = sorted(out.rglob("*.parquet"))
    if not parquets:
        raise RuntimeError(f"No parquet files found for shard {{shard}} under {{out}}")
    for pq_file in parquets:
        target = dest / pq_file.name
        if target.exists():
            raise RuntimeError(f"Duplicate slide parquet across E573 shards: {{pq_file.name}}")
        shutil.move(str(pq_file), str(target))
        seen += 1
    print(f"Staged shard {{shard}}: {{len(parquets)}} parquet files", flush=True)
print(f"Staged all E573 shards into {{dest}} ({{seen}} parquet files)", flush=True)
Path("/scratch/shared-embeddings/train_dir.txt").write_text(str(dest), encoding="utf-8")
Path("/scratch/shared-embeddings/val_dir.txt").write_text(str(dest), encoding="utf-8")"""

    train_uri = card_info["train_uri"]
    val_uri = card_info["val_uri"]
    return f"""from pathlib import Path
import mlflow

for split, uri in (("train", {train_uri!r}), ("val", {val_uri!r})):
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
    Path(f"/scratch/shared-embeddings/{{split}}_dir.txt").write_text(str(out), encoding="utf-8")"""


def render(
    *,
    root: Path = ROOT,
    card_path: Path | None = None,
    hf_secret_name: str = f"{JOB}-hf",
    allow_placeholder: bool = False,
) -> dict:
    card_info = resolve_gigapath_tile_card(
        root=root, card_path=card_path, allow_placeholder=allow_placeholder
    )
    card_sha = card_info["card_sha256"]
    pending = bool(card_info["pending"])
    overlay_b64, overlay_sha = build_overlay(root)
    arm_launches = "\n".join(
        f'run_arm "{arm}" &\nPIDS+=("$!")\nARM_NAMES+=("{arm}")' for arm in ARMS
    )
    pip_install = shlex.join(("uv", "pip", "install", "--no-deps", *GIGAPATH_PIP_SPECS))
    prewarm_code = (
        "from scripts.ml.prov_gigapath_longnet import "
        "build_prov_gigapath_slide_encoder, download_slide_encoder_weights; "
        f"p = download_slide_encoder_weights(cache_dir={WEIGHTS_CACHE!r}); "
        "model, dim = build_prov_gigapath_slide_encoder(weights_path=p); "
        "print(f'Verified pinned Prov-GigaPath LongNet ({dim}-d) from {p}', flush=True)"
    )
    script = f"""set +x
set -euo pipefail
umask 077
unset MLFLOW_RUN_ID
git config --global --replace-all url."https://${{VCS_USER}}:${{VCS_PASSWORD}}@gitlab.ics.muni.cz/".insteadOf "ssh://git@gitlab.ics.muni.cz/"
git config --global --add url."https://${{VCS_USER}}:${{VCS_PASSWORD}}@gitlab.ics.muni.cz/".insteadOf "https://gitlab.ics.muni.cz/"
git clone --no-checkout {REPOSITORY} /scratch/mammaprint
cd /scratch/mammaprint
git checkout --detach {REMOTE_BASE}
printf '%s' {overlay_b64} | base64 --decode | gzip -dc | git apply
uv sync --frozen
unset VCS_USER VCS_PASSWORD
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --no-sync python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; assert "A40" in torch.cuda.get_device_name(0), "Expected an A40"'
mkdir -p /scratch/shared-embeddings {WEIGHTS_CACHE} {OUTPUT_ROOT}
uv run --no-sync python - <<'PY'
{_staging_python(card_info)}
PY
TRAIN_DIR="$(cat /scratch/shared-embeddings/train_dir.txt)"
VAL_DIR="$(cat /scratch/shared-embeddings/val_dir.txt)"
# Install pinned Prov-GigaPath + deps (vendored torchscale; PyTorch 2.11 native FlashAttention-2 LSE shim).
{pip_install}
# Pre-warm pinned slide_encoder.pth once before launching parallel arms (race-free).
uv run --no-sync python -c {shlex.quote(prewarm_code)}
run_arm() {{
  local ARM="$1"
  local RUN_DIR="/scratch/runs/${{ARM}}"
  mkdir -p "${{RUN_DIR}}"
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 \
  uv run --no-sync python -m scripts.ml.run_e626_gigapath_longnet_antigrok_diag \
    --arm "${{ARM}}" \
    --train-dir "${{TRAIN_DIR}}" \
    --val-dir "${{VAL_DIR}}" \
    --weights-path "{WEIGHTS_CACHE}/slide_encoder.pth" \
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
        PREFIX + "stage": "e626-prov-gigapath-longnet-lpft-antigrok-diag",
        PREFIX + "scope": "e626-prov-gigapath-longnet-lpft-antigrok-3arm-parallel-a40-dev-only",
        PREFIX + "prerequisite-jobs": "E573 embedding shards (4 x A40), E579 frozen slide-encoder ridge (1 x A40)",
        PREFIX + "remote-base-commit": REMOTE_BASE,
        PREFIX + "overlay-sha256": overlay_sha,
        PREFIX + "encoder": f"{GIGAPATH_HF_REPO}@{GIGAPATH_HF_REVISION}",
        PREFIX + "gigapath-code-commit": GIGAPATH_CODE_COMMIT,
        PREFIX + "architecture": GIGAPATH_MODEL_ARCH,
        PREFIX + "input-tile-card": DEFAULT_CARD,
        PREFIX + "input-card-layout": card_info["layout"],
        PREFIX + "card-sha256-prov-gigapath-residual90": card_sha,
        PREFIX + "input-cards-published": "false" if pending else "true",
        PREFIX + "hf-secret": f"{hf_secret_name} (create at submission with hf_job_auth)",
        PREFIX + "arms": ",".join(ARMS),
        PREFIX + "parallel-arms": str(len(ARMS)),
        PREFIX + "output-root": OUTPUT_ROOT,
    }
    if pending:
        annotations[PREFIX + "submission-blocked"] = "unpublished-e573-prov-gigapath-uris"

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
                                    "name": "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR",
                                    "value": "false",
                                },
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
                                {"name": "UV_PYTHON_INSTALL_DIR", "value": "/scratch/uv-python"},
                                {"name": "XDG_CACHE_HOME", "value": "/scratch/.cache"},
                                {
                                    "name": "GIT_CONFIG_GLOBAL",
                                    "value": "/scratch/gitconfig",
                                },
                                {"name": "PYTHONDONTWRITEBYTECODE", "value": "1"},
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
        help=f"Published E573 (I06) Prov-GigaPath dataset YAML card (default: {DEFAULT_CARD})",
    )
    parser.add_argument(
        "--hf-secret-name",
        default=f"{JOB}-hf",
        help="Cluster Secret name holding the gated Hugging Face token under key 'token'",
    )
    parser.add_argument(
        "--allow-placeholder",
        action="store_true",
        help="Allow draft rendering with placeholder URIs when E573 card is not yet published",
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
