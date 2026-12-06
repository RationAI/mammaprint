"""Render the CPU-only Kubernetes Job that builds the L2 CM5 confidence bucket reports.

Renders JSON only; it never contacts the cluster. Submit the printed manifest with
kubectl after explicit approval.

Usage:
  python scripts/ml/render_test_confidence_report_job.py \
    --parameters <E49 parameters.npz> --validation-predictions <locked validation_predictions.csv> \
    --viewer-source <test slides.parquet with viewer_url> --output <job.json>
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import shlex
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
CACHE = "/results/ridge-screening/ridge-screening/cache"
CODE_FILES = [
    "scripts/ml/bucket_report/__init__.py",
    "scripts/ml/bucket_report/builder.py",
    "scripts/ml/bucket_report/report.css",
    "scripts/ml/bucket_report/report.js",
    "scripts/ml/bucket_report/review.js",
    "scripts/ml/bucket_report/template.html",
    "scripts/ml/run_test_confidence_report.py",
    "configs/reports/regression_confidence_buckets.yaml",
]
LOCKS = {
    "parameters_sha256": "e8226addfc9091fe0b5fd42380c700546158c9b7b3099a2bb085eb8466781db3",
    "mapping": {"path": "/results/data_mapping.csv",
                "sha256": "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"},
    "dev_stats": {"path": f"{CACHE}/stats/dev/l2/cancer_mask_5.parquet",
                  "sha256": "1f5342ab09633dc54b8427d97e75a6aac1442b567cc55b35e3adb73544e2247a"},
    "test_stats": {"path": f"{CACHE}/stats/test/l2/cancer_mask_5.parquet",
                   "sha256": "a910b49143e217d7dc71809d123ff720f9b0cfe4d25d2320cd039e9b5cc2d501"},
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", required=True, type=Path)
    parser.add_argument("--validation-predictions", required=True, type=Path)
    parser.add_argument("--viewer-source", required=True, type=Path)
    parser.add_argument("--job-name", default="mammaprint-confidence-report-20261206")
    parser.add_argument("--output-root", default="/results/confidence-report/20261206-l2-cm5-test")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    params = args.parameters.read_bytes()
    if hashlib.sha256(params).hexdigest() != LOCKS["parameters_sha256"]:
        raise SystemExit("Unexpected E49 parameter checksum")
    validation = pd.read_csv(args.validation_predictions)
    reference = validation[["slide_id", "L2 CM5"]].rename(columns={"L2 CM5": "reference_prediction"})
    viewer = pd.read_parquet(args.viewer_source, columns=["slide_id", "viewer_url", "viewer_status"])
    viewer = viewer[viewer["viewer_status"] == "ok"][["slide_id", "viewer_url"]]

    def csv_text(frame: pd.DataFrame) -> str:
        buffer = io.StringIO()
        frame.to_csv(buffer, index=False)
        return buffer.getvalue()

    files = {name: (ROOT / name).read_text(encoding="utf-8") for name in CODE_FILES}
    files["inputs/parameters.b64"] = base64.b64encode(params).decode()
    files["inputs/validation_reference.csv"] = csv_text(reference)  # predictions only, no labels
    files["inputs/viewer_links.csv"] = csv_text(viewer)
    config = {
        **LOCKS,
        "output_root": args.output_root,
        "scratch": "/scratch/confidence-report",
        "parameters_b64": "inputs/parameters.b64",
        "validation_reference": "inputs/validation_reference.csv",
        "viewer_links": "inputs/viewer_links.csv",
        "report_config": "configs/reports/regression_confidence_buckets.yaml",
        "parity_tolerance": 0.001,
    }
    files["job-config.json"] = json.dumps(config, indent=2)
    payload = gzip.compress(json.dumps(files, sort_keys=True).encode(), mtime=0)
    digest = hashlib.sha256(payload).hexdigest()

    decode = (
        "import base64, gzip, hashlib, json, os\n"
        "from pathlib import Path\n"
        "payload = base64.b64decode(os.environ.pop('CONFIDENCE_REPORT_PAYLOAD'), validate=True)\n"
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
        "set -euo pipefail\numask 077\n"
        "mkdir -p /scratch/worker /scratch/confidence-report\ncd /scratch/worker\n"
        f"python3 -c {shlex.quote(decode)}\n"
        "unset CONFIDENCE_REPORT_PAYLOAD\n"
        "exec uv run --no-project --python 3.12 --with numpy==2.4.4 --with pyarrow==23.0.1 "
        "--with pyyaml==6.0.3 --with pandas==2.3.3 "
        "python -m scripts.ml.run_test_confidence_report --config job-config.json\n"
    )
    env = [
        {"name": "HTTPS_PROXY", "value": "http://proxy.ics.muni.cz:3128"},
        {"name": "NO_PROXY", "value": "mlflow-s3.rationai-mlflow,svc.cluster.local,localhost,127.0.0.1"},
        {"name": "UV_CACHE_DIR", "value": "/scratch/uv-cache"},
        {"name": "TMPDIR", "value": "/scratch"},
        {"name": "OPENBLAS_NUM_THREADS", "value": "2"},
        {"name": "OMP_NUM_THREADS", "value": "2"},
        {"name": "CUDA_VISIBLE_DEVICES", "value": ""},
        {"name": "NVIDIA_VISIBLE_DEVICES", "value": "void"},
        {"name": "CONFIDENCE_REPORT_PAYLOAD", "value": base64.b64encode(payload).decode()},
    ]
    job = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": args.job_name,
            "namespace": "rationai-jobs-ns",
            "annotations": {
                "mammaprint.rationai.org/target-context": "kubas-cluster",
                "mammaprint.rationai.org/stage": "l2-cm5-confidence-report",
                "mammaprint.rationai.org/source-payload-sha256": digest,
                "mammaprint.rationai.org/output-root": args.output_root,
            },
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 604800,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "automountServiceAccountToken": False,
                    "securityContext": {"runAsNonRoot": True, "seccompProfile": {"type": "RuntimeDefault"}},
                    "containers": [{
                        "name": "confidence-report",
                        "image": IMAGE,
                        "command": ["/bin/bash", "-c"],
                        "args": [script],
                        "securityContext": {
                            "runAsUser": 1000,
                            "runAsGroup": 1000,
                            "allowPrivilegeEscalation": False,
                            "capabilities": {"drop": ["ALL"]},
                        },
                        "env": env,
                        "resources": {
                            "requests": {"cpu": "2", "memory": "4Gi", "ephemeral-storage": "2Gi"},
                            "limits": {"cpu": "2", "memory": "4Gi"},
                        },
                        "volumeMounts": [
                            {"name": "results", "mountPath": "/results", "subPath": "mammaprint"},
                            {"name": "scratch", "mountPath": "/scratch"},
                        ],
                    }],
                    "volumes": [
                        {"name": "results", "persistentVolumeClaim": {"claimName": "projects-rw"}},
                        {"name": "scratch", "emptyDir": {}},
                    ],
                }
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(job, indent=2))
    print(json.dumps({"job": args.job_name, "payload_sha256": digest, "payload_bytes": len(payload),
                      "validation_reference_rows": len(reference), "viewer_links": len(viewer),
                      "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
