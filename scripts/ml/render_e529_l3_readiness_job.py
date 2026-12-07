"""Render the CPU-only E529 verification Job without accessing its inputs."""

import base64
import hashlib
import json
import subprocess
from pathlib import Path

from scripts.ml.render_magnification_mask_screen_jobs import (
    CONTEXT,
    PAYLOAD_ENV,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e529-l3-data-readiness-20261207"
WORKER = Path(__file__).with_name("e529_l3_readiness.py")
MAPPING_MOUNT = "/input/data-mapping.csv"
MAPPING_SUBPATH = "mammaprint/data_mapping.csv"


def render(worker):
    digest = hashlib.sha256(worker).hexdigest()
    prefix = "mammaprint.rationai.org/"
    command = f"""set -euo pipefail
umask 077
printf '%s' "$E529_WORKER_B64" | base64 --decode > /scratch/e529_l3_readiness.py
printf '%s  %s\n' '{digest}' /scratch/e529_l3_readiness.py | sha256sum --check --status
unset E529_WORKER_B64
exec uv run --no-project --python 3.12 --with pyarrow==23.0.1 \
    python -B /scratch/e529_l3_readiness.py --mapping {MAPPING_MOUNT}
"""
    subprocess.run(["bash", "-n"], input=command.encode(), check=True)
    env = _cpu_settings("1", "", mlflow=False)
    env.pop(PAYLOAD_ENV)
    env.update(
        E529_WORKER_B64=base64.b64encode(worker).decode(),
        HOME="/scratch",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
        PYTHONDONTWRITEBYTECODE="1",
    )
    job = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": "exact-l3-train-val-listing-footer-metadata-only",
            prefix + "source-payload-sha256": digest,
        },
        {"cpu": "4", "memory": "6Gi", "ephemeral-storage": "6Gi"},
        env,
        command,
        "4Gi",
        "e529-l3-readiness",
    )
    job["spec"]["activeDeadlineSeconds"] = 3600
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    (container,) = pod["containers"]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": MAPPING_MOUNT,
            "subPath": MAPPING_SUBPATH,
            "readOnly": True,
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


if __name__ == "__main__":
    print(json.dumps(render(WORKER.read_bytes()), indent=2))
