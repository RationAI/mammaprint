"""Render only E529's read-only mapping recovery phase."""

import base64
import hashlib
import json
import subprocess
from pathlib import Path

from scripts.ml import e529_l3_readiness as frozen
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONTEXT,
    PAYLOAD_ENV,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e529-l3-mapping-retry-20261207"
RECOVERY = Path(__file__).with_name("e529_l3_readiness_recovery.py")
FROZEN_HASH = "9d59b167765d237e50e0d6940c81981397b81e7009d6e461f7f5de9252d0484d"
MAPPING_MOUNT = "/input/data-mapping.csv"
MAPPING_SUBPATH = "mammaprint/data_mapping.csv"


def render(worker, primitive):
    digest = hashlib.sha256(worker).hexdigest()
    if hashlib.sha256(primitive).hexdigest() != FROZEN_HASH:
        raise ValueError("The original metadata primitives changed")
    prefix = "mammaprint.rationai.org/"
    command = f"""set -euo pipefail
umask 077
mkdir -p /scratch/scripts/ml
cd /scratch
printf '%s' "$E529_RECOVERY_B64" | base64 --decode > scripts/ml/e529_l3_readiness_recovery.py
printf '%s' "$E529_ORIGINAL_B64" | base64 --decode > scripts/ml/e529_l3_readiness.py
printf '%s  %s\n' '{digest}' scripts/ml/e529_l3_readiness_recovery.py '{FROZEN_HASH}' scripts/ml/e529_l3_readiness.py | sha256sum --check --status
unset E529_RECOVERY_B64 E529_ORIGINAL_B64
exec uv run --no-project --python 3.12 --with pyarrow==23.0.1 \
    python -B -m scripts.ml.e529_l3_readiness_recovery mapping
"""
    subprocess.run(["bash", "-n"], input=command.encode(), check=True)
    env = _cpu_settings("1", "", mlflow=False)
    env.pop(PAYLOAD_ENV)
    env.update(
        E529_RECOVERY_B64=base64.b64encode(worker).decode(),
        E529_ORIGINAL_B64=base64.b64encode(primitive).decode(),
        HOME="/scratch",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
        PYTHONDONTWRITEBYTECODE="1",
    )
    job = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix
            + "scope": "exact-l3-train-val-internal-listing-mapping-metadata-only",
            prefix + "source-payload-sha256": digest,
            prefix + "mapping-sha256": frozen.MAPPING_SHA,
            prefix + "original-primitives-sha256": FROZEN_HASH,
        },
        {"cpu": "2", "memory": "4Gi", "ephemeral-storage": "4Gi"},
        env,
        command,
        "2Gi",
        "e529-l3-mapping",
    )
    job["spec"]["activeDeadlineSeconds"] = 600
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
    print(
        json.dumps(
            render(RECOVERY.read_bytes(), Path(frozen.__file__).read_bytes()), indent=2
        )
    )
