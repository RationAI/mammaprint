"""Render the fixed development-only E542 CPU Job without submitting it."""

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
from scripts.ml.run_e542_metadata_ablation import SCOPE


JOB = "mammaprint-e542-metadata-ablation-20261207"
ENTRY = "scripts.ml.run_e542_metadata_ablation"
FIT_PATH = f"{e492.PROJECT}/{e492.OUTPUT_NAME}"
FIT_FILES = ("manifest.json", "training-input-receipt.json", "predictions.private.npz")
SCRATCH = "/scratch/e492"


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
        ("python", "-m", ENTRY, "--config", CONFIG_NAME, "--scratch", SCRATCH)
    )
    settings = _cpu_settings("4", "", mlflow=True)
    settings.pop(PAYLOAD_ENV)
    settings.update(
        parts,
        HOME="/scratch",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
        PYTHONHASHSEED="20261206",
        PYTHONDONTWRITEBYTECODE="1",
    )
    prefix = "mammaprint.rationai.org/"
    resources = {"cpu": "4", "memory": "6Gi"}
    job = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": SCOPE,
            prefix + "source-payload-sha256": digest,
            prefix + "e492-training-source-lock-sha256": LOCK_SHA,
            prefix + "e492-fit-sha256": E492_FIT_SHA,
            prefix + "output": "aggregate-json-stdout",
        },
        resources,
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        None,
        "e542-metadata-ablation",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    mounts = (
        *e492.SOURCE_MOUNTS.values(),
        *((f"{config['e492_fit']}/{name}", f"{FIT_PATH}/{name}") for name in FIT_FILES),
    )
    container["volumeMounts"] = [
        {"name": "results", "mountPath": target, "subPath": source, "readOnly": True}
        for target, source in mounts
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
