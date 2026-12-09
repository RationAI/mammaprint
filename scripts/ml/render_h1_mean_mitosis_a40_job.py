"""Render the fixed two-arm H1/FCOS replay Job locally."""

import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml.assemble_e492_train_inputs import LOCK_SHA
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mp-h1-mean-mitosis-a40-20261209"
ENTRY = "scripts.ml.run_h1_mean_mitosis_a40"
LOCK = "outputs/experiment-overview/evidence/e492-training-source-lock-20261206.json"


def render():
    e492.verify_pin(ROOT / LOCK, LOCK_SHA)
    config = {
        "binder": {
            "lock": {"path": LOCK, "sha256": LOCK_SHA},
            "sources": {name: pair[0] for name, pair in e492.SOURCE_MOUNTS.items()},
        },
    }
    files = (
        *(name for name in e492.BASE_FILES if name != e492.ATTESTATION),
        "scripts/ml/evaluate_e511_three_arm_endpoints.py",
        ENTRY.replace(".", "/") + ".py",
        LOCK,
    )
    parts, digest = e492.package_payload(files, json.dumps(config, sort_keys=True))
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in (*e492.REQUIREMENTS, "torch==2.11.0"):
        command.extend(("--with", requirement))
    command.extend(
        ("python", "-m", ENTRY, "--config", CONFIG_NAME, "--scratch", "/scratch/e492")
    )
    settings = _cpu_settings("1", "", mlflow=True)
    for key in (PAYLOAD_ENV, "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        settings.pop(key)
    settings.update(
        parts,
        HOME="/scratch",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
        PYTHONDONTWRITEBYTECODE="1",
    )
    prefix = "mammaprint.rationai.org/"
    job = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": "original-development-five-family-folds-h1-mean-vs-fcos",
            prefix + "e492-training-source-lock-sha256": LOCK_SHA,
            prefix + "source-payload-sha256": digest,
            prefix + "output": "aggregate-json-stdout",
        },
        {"cpu": "6", "memory": "12Gi", "nvidia.com/gpu": 1},
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        None,
        "h1-mean-mitosis",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"nvidia.com/gpu.product": "NVIDIA-A40"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {"name": "results", "mountPath": target, "subPath": source, "readOnly": True}
        for target, source in e492.SOURCE_MOUNTS.values()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
