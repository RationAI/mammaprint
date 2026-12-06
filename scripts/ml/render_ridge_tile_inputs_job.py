"""Render the CPU-only Job that writes the ridge tile-report inputs to the projects volume.

Renders JSON only; it never contacts the cluster.

Usage: python scripts/ml/render_ridge_tile_inputs_job.py --checkpoint <ridge.ckpt> --output <job.json>
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
CACHE = "/results/ridge-screening/ridge-screening/cache"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--job-name", default="mammaprint-ridge-tile-inputs-20261206")
    parser.add_argument("--output-root", default="/results/confidence-report/ridge-tile-report-inputs")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.read_bytes()
    config = {
        "output_root": args.output_root,
        "feature_dim": 2560,
        "expected_training_slides": 1428,
        "checkpoint_b64": "inputs/checkpoint.b64",
        "checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
        "mapping": {"path": "/results/data_mapping.csv",
                    "sha256": "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"},
        "dev_stats": {"path": f"{CACHE}/stats/dev/l2/cancer_mask_5.parquet",
                      "sha256": "1f5342ab09633dc54b8427d97e75a6aac1442b567cc55b35e3adb73544e2247a"},
    }
    files = {
        "scripts/ml/prepare_ridge_tile_report_inputs.py":
            (ROOT / "scripts/ml/prepare_ridge_tile_report_inputs.py").read_text(),
        "inputs/checkpoint.b64": base64.b64encode(checkpoint).decode(),
        "prep-config.json": json.dumps(config, indent=2),
    }
    payload = gzip.compress(json.dumps(files, sort_keys=True).encode(), mtime=0)
    digest = hashlib.sha256(payload).hexdigest()
    decode = (
        "import base64, gzip, hashlib, json, os\n"
        "from pathlib import Path\n"
        "payload = base64.b64decode(os.environ.pop('RIDGE_INPUTS_PAYLOAD'), validate=True)\n"
        f"if hashlib.sha256(payload).hexdigest() != '{digest}':\n"
        "    raise ValueError('Worker payload checksum mismatch')\n"
        "for name, text in json.loads(gzip.decompress(payload)).items():\n"
        "    path = Path(name)\n"
        "    if path.is_absolute() or '..' in path.parts:\n"
        "        raise ValueError(f'Invalid payload file: {name}')\n"
        "    path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    path.write_text(text, encoding='utf-8')\n"
    )
    script = (
        "set -euo pipefail\numask 007\n"
        "mkdir -p /scratch/worker\ncd /scratch/worker\n"
        f"python3 -c {shlex.quote(decode)}\n"
        "unset RIDGE_INPUTS_PAYLOAD\n"
        "exec uv run --no-project --python 3.12 --with numpy==2.4.4 --with pyarrow==23.0.1 "
        "--with pandas==2.3.3 python -m scripts.ml.prepare_ridge_tile_report_inputs --config prep-config.json\n"
    )
    job = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": args.job_name,
            "namespace": "rationai-jobs-ns",
            "annotations": {
                "mammaprint.rationai.org/target-context": "kubas-cluster",
                "mammaprint.rationai.org/stage": "ridge-tile-report-inputs",
                "mammaprint.rationai.org/source-payload-sha256": digest,
                "mammaprint.rationai.org/output-root": args.output_root,
            },
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 604800,
            "template": {"spec": {
                "restartPolicy": "Never",
                "automountServiceAccountToken": False,
                "securityContext": {"runAsNonRoot": True, "seccompProfile": {"type": "RuntimeDefault"}},
                "containers": [{
                    "name": "ridge-tile-inputs",
                    "image": IMAGE,
                    "command": ["/bin/bash", "-c"],
                    "args": [script],
                    "securityContext": {"runAsUser": 1000, "runAsGroup": 1000,
                                        "allowPrivilegeEscalation": False,
                                        "capabilities": {"drop": ["ALL"]}},
                    "env": [
                        {"name": "HTTPS_PROXY", "value": "http://proxy.ics.muni.cz:3128"},
                        {"name": "NO_PROXY", "value": "mlflow-s3.rationai-mlflow,svc.cluster.local,localhost,127.0.0.1"},
                        {"name": "UV_CACHE_DIR", "value": "/scratch/uv-cache"},
                        {"name": "TMPDIR", "value": "/scratch"},
                        {"name": "CUDA_VISIBLE_DEVICES", "value": ""},
                        {"name": "NVIDIA_VISIBLE_DEVICES", "value": "void"},
                        {"name": "RIDGE_INPUTS_PAYLOAD", "value": base64.b64encode(payload).decode()},
                    ],
                    "resources": {"requests": {"cpu": "1", "memory": "2Gi", "ephemeral-storage": "1Gi"},
                                  "limits": {"cpu": "1", "memory": "2Gi"}},
                    "volumeMounts": [
                        {"name": "results", "mountPath": "/results", "subPath": "mammaprint"},
                        {"name": "scratch", "mountPath": "/scratch"},
                    ],
                }],
                "volumes": [
                    {"name": "results", "persistentVolumeClaim": {"claimName": "projects-rw"}},
                    {"name": "scratch", "emptyDir": {}},
                ],
            }},
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(job, indent=2))
    print(json.dumps({"job": args.job_name, "payload_sha256": digest,
                      "checkpoint_sha256": config["checkpoint_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
