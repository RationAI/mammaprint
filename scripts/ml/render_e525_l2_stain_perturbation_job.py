"""Render the planned E525 CPU perturbation diagnostic without submitting it."""

import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import render_e521_l2_dropout_expectation_job as e521_job
from scripts.ml import render_e522_l2_capacity_matched_ridge_job as e522_job
from scripts.ml import run_e525_l2_stain_perturbation as e525
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e525-l2-stain-perturbation-20261207"
ENTRY = "scripts.ml.run_e525_l2_stain_perturbation"
OUTPUT = f"/scratch/{JOB}.json"
EXTRA_MOUNTS = {
    "e84_coverage": f"{e521_job.PROJECT}/20261205-e84-tiling-values-card-coverage/local-augmentation-coverage.json",
    e525.PRIMARY: f"{e521_job.POOL}/augmentations/stain.npz",
    e525.CONTROL: f"{e521_job.POOL}/augmentations/rotation.npz",
}


def render():
    e492.verify_pin(ROOT / e521_job.LOCK, e521_job.LOCK_SHA)
    e492.verify_pin(ROOT / e522_job.REFERENCE_PATH, e522_job.REFERENCE_SHA)
    e492.verify_pin(ROOT / e525.RECIPE_FILE, e525.RECIPE_SHA)
    if set(EXTRA_MOUNTS) != set(e525.EXTRA_BINDS):
        raise ValueError("Added runtime mount and worker input pins differ")
    mounts = e521_job.MOUNTS | EXTRA_MOUNTS
    config = {
        "e521_inputs": {
            "lock": e521_job.LOCK,
            **{name: f"/inputs/{name}" for name in e521_job.MOUNTS},
        },
        "e521_aggregate": e522_job.REFERENCE_PATH,
        "producer_recipe": e525.RECIPE_FILE,
        "added_inputs": {name: f"/inputs/{name}" for name in EXTRA_MOUNTS},
    }
    files = (
        *(
            name
            for name in e492.BASE_FILES
            if name not in (e492.ATTESTATION, e492.BINDER_FILE, e492.OPERATOR_FILE)
        ),
        "scripts/ml/evaluate_e511_three_arm_endpoints.py",
        e521_job.LOCK,
        e522_job.REFERENCE_PATH,
        e525.RECIPE_FILE,
        e521_job.ENTRY.replace(".", "/") + ".py",
        e522_job.ENTRY.replace(".", "/") + ".py",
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
            prefix + "scope": "original-training-held-view-perturbation-only",
            prefix + "stage": "e525-stain-perturbation",
            prefix + "source-payload-sha256": digest,
            prefix + "e521-aggregate-sha256": e522_job.REFERENCE_SHA,
            prefix + "e84-coverage-sha256": e525.EXTRA_BINDS["e84_coverage"],
            prefix + "producer-recipe-sha256": e525.RECIPE_SHA,
            prefix + "output-file": OUTPUT,
        },
        resources,
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        "4Gi",
        "e525-stain-perturbation",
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
            "mountPath": f"/inputs/{name}",
            "subPath": source,
            "readOnly": True,
        }
        for name, source in mounts.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
