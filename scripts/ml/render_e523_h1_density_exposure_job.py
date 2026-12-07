"""Render the planned E523 CPU-only training OOF Job."""

import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml.assemble_e492_train_inputs import LOCK_SHA
from scripts.ml.render_e516_cross_scale_density_job import LOCK
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)
from scripts.ml.run_e512_protected_density import E492_FIT_SHA


JOB = "mammaprint-e523-h1-density-exposure-20261207"
ENTRY = "scripts.ml.run_e523_h1_density_exposure"
OUTPUT = f"/scratch/{JOB}.json"


def render():
    e492.verify_pin(ROOT / LOCK, LOCK_SHA)
    config = {
        "binder": {
            "lock": {"path": LOCK, "sha256": LOCK_SHA},
            "sources": {name: pair[0] for name, pair in e492.SOURCE_MOUNTS.items()},
        },
        "e492_fit": "/e492-fit",
    }
    files = (
        *(name for name in e492.BASE_FILES if name != e492.ATTESTATION),
        "scripts/ml/evaluate_e511_three_arm_endpoints.py",
        "scripts/ml/run_e512_protected_density.py",
        "scripts/ml/run_e516_cross_scale_density.py",
        "scripts/ml/run_e520_h1_directional_loss.py",
        "scripts/ml/run_e521_l2_dropout_expectation.py",
        LOCK,
        ENTRY.replace(".", "/") + ".py",
    )
    parts, digest = e492.package_payload(
        files, json.dumps(config, sort_keys=True), preserve_newlines=True
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in e492.REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            ENTRY,
            "--config",
            CONFIG_NAME,
            "--output",
            OUTPUT,
            "--scratch",
            "/scratch/e492",
        )
    )
    settings = _cpu_settings("4", "", mlflow=True)
    settings.pop(PAYLOAD_ENV)
    settings.update(
        parts,
        HOME="/scratch",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
        PYTHONDONTWRITEBYTECODE="1",
    )
    prefix = "mammaprint.rationai.org/"
    limits = {"cpu": "4", "memory": "6Gi"}
    job = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": "original-training-grouped-oof-only",
            prefix + "source-payload-sha256": digest,
            prefix + "e492-training-source-lock-sha256": LOCK_SHA,
            prefix + "e492-fit-sha256": E492_FIT_SHA,
            prefix + "output-file": OUTPUT,
        },
        limits | {"ephemeral-storage": "4Gi"},
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        "4Gi",
        "e523-density-exposure",
        resource_limits=limits,
    )
    job["spec"]["activeDeadlineSeconds"] = 3600
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {"name": "results", "mountPath": mount, "subPath": source, "readOnly": True}
        for mount, source in e492.SOURCE_MOUNTS.values()
    ] + [
        {
            "name": "results",
            "mountPath": config["e492_fit"],
            "subPath": f"{e492.PROJECT}/{e492.OUTPUT_NAME}",
            "readOnly": True,
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
