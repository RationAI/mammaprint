"""Render the E518 CPU-only training OOF Job without submitting it."""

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


JOB = "mammaprint-e518-h1-density-veto-20261207"
ENTRY = "scripts.ml.run_e518_density_veto"
OUTPUT = f"{JOB}.json"


def render_training_policy(job_name, entry, stage, *, extra_files=()):
    output = f"{job_name}.json"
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
        LOCK,
        *extra_files,
        entry.replace(".", "/") + ".py",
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
            entry,
            "--config",
            CONFIG_NAME,
            "--output",
            f"/scratch/{output}",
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
        job_name,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": "original-training-grouped-oof-only",
            prefix + "source-payload-sha256": digest,
            prefix + "e492-training-source-lock-sha256": LOCK_SHA,
            prefix + "e492-fit-sha256": E492_FIT_SHA,
            prefix + "output-file": f"/scratch/{output}",
        },
        limits | {"ephemeral-storage": "4Gi"},
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        "4Gi",
        stage,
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


def render():
    return render_training_policy(JOB, ENTRY, "e518-density-veto")


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
