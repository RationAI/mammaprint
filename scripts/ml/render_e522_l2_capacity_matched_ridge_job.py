"""Render the planned E522 CPU-only Job without submitting it."""

import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import render_e521_l2_dropout_expectation_job as e521_job
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)
from scripts.ml.run_e522_l2_capacity_matched_ridge import REFERENCE_PATH, REFERENCE_SHA


JOB = "mammaprint-e522-l2-capacity-matched-ridge-20261207"
ENTRY = "scripts.ml.run_e522_l2_capacity_matched_ridge"
OUTPUT = f"/scratch/{JOB}.json"


def render():
    e492.verify_pin(ROOT / e521_job.LOCK, e521_job.LOCK_SHA)
    e492.verify_pin(ROOT / REFERENCE_PATH, REFERENCE_SHA)
    mounts = {name: f"/inputs/{name}" for name in e521_job.MOUNTS}
    config = {
        "e521_inputs": {"lock": e521_job.LOCK, **mounts},
        "e521_aggregate": REFERENCE_PATH,
    }
    files = (
        *(
            name
            for name in e492.BASE_FILES
            if name not in (e492.ATTESTATION, e492.BINDER_FILE, e492.OPERATOR_FILE)
        ),
        "scripts/ml/evaluate_e511_three_arm_endpoints.py",
        e521_job.LOCK,
        REFERENCE_PATH,
        e521_job.ENTRY.replace(".", "/") + ".py",
        ENTRY.replace(".", "/") + ".py",
    )
    parts, digest = e492.package_payload(
        files, json.dumps(config, sort_keys=True), preserve_newlines=True
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in e492.REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(("python", "-m", ENTRY, "--config", CONFIG_NAME, "--output", OUTPUT))
    settings = _cpu_settings("4", "", mlflow=False)
    settings.pop(PAYLOAD_ENV)
    settings.update(
        parts,
        HOME="/scratch",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
        PYTHONDONTWRITEBYTECODE="1",
    )
    prefix = "mammaprint.rationai.org/"
    resources = {"cpu": "4", "memory": "6Gi", "ephemeral-storage": "4Gi"}
    job = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": "original-training-family-fold-oof-only",
            prefix + "stage": "e522-capacity-matched-ridge",
            prefix + "source-payload-sha256": digest,
            prefix + "e521-aggregate-sha256": REFERENCE_SHA,
            prefix + "e87-pool-manifest-sha256": e521_job.BINDS["pool_manifest"],
            prefix + "e492-fit-manifest-sha256": e521_job.BINDS["e492_manifest"],
            prefix + "output-file": OUTPUT,
        },
        resources,
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        "4Gi",
        "e522-capacity-ridge",
    )
    job["spec"]["activeDeadlineSeconds"] = 3600
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": mounts[name],
            "subPath": source,
            "readOnly": True,
        }
        for name, source in e521_job.MOUNTS.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
