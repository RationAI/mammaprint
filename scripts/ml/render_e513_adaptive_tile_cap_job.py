"""Render the CPU-only E513 Job without submitting it."""

import base64
import hashlib
import json
import lzma
import shlex

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, RUNTIME
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES, PROJECT
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    POOL_REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e513-h1-adaptive-cap-20261207"
ENTRY = "scripts.ml.run_e513_adaptive_tile_cap"
CAP_WORKER = "scripts/ml/run_h1_l1_cap_ridge.py"
CAP_WORKER_SHA256 = "bd79810e4375e7c5f2817db5c1c67841ad7cd0e0726989012db3c08b86925cf9"
CAP_RECEIPT = (
    "outputs/experiment-overview/evidence/h1-l1-cm5-tile-cap-result-20261207.json"
)


def package(sources, config):
    files = {path: (ROOT / path).read_text(encoding="utf-8") for path in sources}
    files[CONFIG_NAME] = json.dumps(config, sort_keys=True)
    archive = lzma.compress(json.dumps(files, sort_keys=True).encode())
    payload = base64.b64encode(archive).decode()
    if len(payload) > 120 * 1024:
        raise ValueError("The E513 payload exceeds the environment value limit")
    return payload, hashlib.sha256(archive).hexdigest()


def bootstrap(command, checksum):
    decode = f"""import base64, hashlib, json, lzma, os
from pathlib import Path
archive = base64.b64decode(os.environ.pop({PAYLOAD_ENV!r}), validate=True)
if hashlib.sha256(archive).hexdigest() != {checksum!r}:
    raise ValueError('Worker payload checksum mismatch')
for name, text in json.loads(lzma.decompress(archive)).items():
    path = Path(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Invalid worker payload file')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
"""
    return "\n".join(
        (
            "set -euo pipefail",
            "umask 077",
            "unset MLFLOW_RUN_ID",
            "mkdir -p /scratch/worker /scratch/artifacts",
            "cd /scratch/worker",
            shlex.join(("python3", "-c", decode)),
            f"unset {PAYLOAD_ENV}",
            "exec " + shlex.join(command),
        )
    )


def render() -> dict:
    if (
        hashlib.sha256((ROOT / CAP_WORKER).read_bytes()).hexdigest()
        != CAP_WORKER_SHA256
    ):
        raise ValueError("The published cap worker changed")
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    sources = (
        *PACKAGE,
        "scripts/ml/export_h1_mil_validation.py",
        "scripts/ml/fit_l1_cm5_encoder_fusion.py",
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/pool_optimus_matched.py",
        CAP_WORKER,
        CAP_RECEIPT,
        ENTRY.replace(".", "/") + ".py",
    )
    payload, archive_sha = package(sources, config)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            ENTRY,
            "--config",
            CONFIG_NAME,
            "--output",
            f"/fit-output/{JOB}",
            "--scratch",
            "/scratch/artifacts",
        )
    )
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    job = _cpu_manifest(
        JOB,
        {
            "mammaprint.rationai.org/target-context": CONTEXT,
            "mammaprint.rationai.org/source-payload-sha256": archive_sha,
            "mammaprint.rationai.org/output-root": f"/mnt/projects/{PROJECT}/{JOB}",
            "mammaprint.rationai.org/scope": "e513-h1-cm5-original-training-oof-only",
        },
        {"cpu": "4", "memory": "12Gi", "ephemeral-storage": "10Gi"},
        settings,
        bootstrap(command, archive_sha),
        "8Gi",
        JOB,
    )
    job["spec"]["activeDeadlineSeconds"] = 43200
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": path,
            "readOnly": True,
        }
        for filename, path, _ in inputs.values()
    ] + [
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
