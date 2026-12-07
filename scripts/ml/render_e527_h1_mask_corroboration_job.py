"""Render the planned E527 compact CPU Job without submitting it."""

import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import run_e527_h1_mask_corroboration as e527
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e527-h1-mask-corroboration-20261207"
ENTRY = "scripts.ml.run_e527_h1_mask_corroboration"
OUTPUT = f"/scratch/{JOB}.json"
PROJECT = "mammaprint/magnification-mask-screen"
E508 = f"{PROJECT}/20261206-next-research/e508-fit/inputs"
MOUNTS = {
    "roster": f"{PROJECT}/20261204/report/roster.csv",
    "e508_lock": f"{E508}/fit-lock.json",
    "e503_training": f"{E508}/e503-training.npz",
    "e90_fit": f"{PROJECT}/20261206-e90-l1-optimus-ridge-fit/manifest.json",
    **{
        f"{group}_{kind}": f"{PROJECT}/20261205-e90-l1-optimus-{group}-split-pool/{name}"
        for group in ("cm5", "tissue")
        for kind, name in (("manifest", "manifest.json"), ("pool", "pooled.npz"))
    },
}


def render():
    e492.verify_pin(ROOT / e527.LOCK, e527.binder.LOCK_SHA)
    if set(MOUNTS) != set(e527.BINDS):
        raise ValueError("Worker input pins and exact mounts differ")
    mount_paths = {name: f"/inputs/{name}" for name in MOUNTS}
    files = (
        *(
            name
            for name in e492.BASE_FILES
            if name not in (e492.ATTESTATION, e492.OPERATOR_FILE)
        ),
        "scripts/ml/evaluate_e511_three_arm_endpoints.py",
        e527.LOCK,
        ENTRY.replace(".", "/") + ".py",
    )
    parts, digest = e492.package_payload(
        files, json.dumps(mount_paths, sort_keys=True), preserve_newlines=True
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
            prefix + "stage": "e527-h1-mask-corroboration",
            prefix + "source-payload-sha256": digest,
            prefix + "e503-training-sha256": e527.BINDS["e503_training"],
            prefix + "e90-tissue-pool-sha256": e527.BINDS["tissue_pool"],
            prefix + "output-file": OUTPUT,
        },
        resources,
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        "4Gi",
        "e527-h1-mask-corroboration",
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
            "mountPath": mount_paths[name],
            "subPath": source,
            "readOnly": True,
        }
        for name, source in MOUNTS.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
