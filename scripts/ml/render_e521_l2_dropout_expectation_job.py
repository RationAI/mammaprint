"""Render the planned E521 CPU-only Job without submitting it."""

import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)
from scripts.ml.run_e521_l2_dropout_expectation import BINDS, LOCK_SHA


JOB = "mammaprint-e521-l2-dropout-expectation-20261207"
ENTRY = "scripts.ml.run_e521_l2_dropout_expectation"
OUTPUT = f"/scratch/{JOB}.json"
LOCK = "outputs/experiment-overview/evidence/e492-training-source-lock-20261206.json"
PROJECT = "mammaprint/magnification-mask-screen"
POOL = f"{PROJECT}/20261206-e87-l2-augmentation-pool"
E492_FIT = f"{PROJECT}/{e492.OUTPUT_NAME}"
MOUNTS = {
    "roster": f"{PROJECT}/20261204/report/roster.csv",
    "pool_manifest": f"{POOL}/manifest.json",
    "fit_manifest": f"{PROJECT}/20261206-e87-l2-augmentation-ridge-fit/manifest.json",
    "clean_manifest": f"{POOL}/clean/manifest.json",
    "augmented_manifest": f"{POOL}/augmentations/manifest.json",
    "clean": f"{POOL}/clean/clean.npz",
    "combined": f"{POOL}/augmentations/stain-rotation.npz",
    "e492_manifest": f"{E492_FIT}/manifest.json",
    "e492_receipt": f"{E492_FIT}/training-input-receipt.json",
    "e492_scores": f"{E492_FIT}/predictions.private.npz",
}


def render():
    e492.verify_pin(ROOT / LOCK, LOCK_SHA)
    if set(MOUNTS) | {"lock"} != set(BINDS):
        raise ValueError("Worker input pins and exact mounts differ")
    mounts = {name: f"/inputs/{name}" for name in MOUNTS}
    config = {"lock": LOCK, **mounts}
    files = (
        *(
            name
            for name in e492.BASE_FILES
            if name
            not in (
                e492.ATTESTATION,
                e492.BINDER_FILE,
                e492.OPERATOR_FILE,
            )
        ),
        "scripts/ml/evaluate_e511_three_arm_endpoints.py",
        LOCK,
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
            prefix + "stage": "e521-expected-dropout",
            prefix + "source-payload-sha256": digest,
            prefix + "e87-pool-manifest-sha256": BINDS["pool_manifest"],
            prefix + "e87-fit-manifest-sha256": BINDS["fit_manifest"],
            prefix + "e492-fit-manifest-sha256": BINDS["e492_manifest"],
            prefix + "output-file": OUTPUT,
        },
        resources,
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        "4Gi",
        "e521-dropout-expectation",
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
        for name, source in MOUNTS.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
