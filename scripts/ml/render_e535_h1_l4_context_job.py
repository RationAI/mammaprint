"""Render the fixed E535 training-only CPU Job offline."""

import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import render_e527_h1_mask_corroboration_job as e527
from scripts.ml import run_e535_h1_l4_context as e535
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e535-h1-l4-context-20261207"
ENTRY = "scripts.ml.run_e535_h1_l4_context"
OUTPUT = f"/scratch/{JOB}.json"
L4 = f"{e527.PROJECT}/20261205-l4-cm5-count-match-r1"
MOUNTS = {
    **{name: e527.MOUNTS[name] for name in e535.BINDS if name in e527.MOUNTS},
    "e492_receipt": f"{e492.PROJECT}/{e492.OUTPUT_NAME}/training-input-receipt.json",
    "l4_manifest": f"{L4}/manifest.json",
    "l4_pool": f"{L4}/pooled.npz",
}


def render():
    h1 = e535.h1_source
    e492.verify_pin(ROOT / h1.LOCK, h1.binder.LOCK_SHA)
    if set(MOUNTS) != set(e535.BINDS):
        raise ValueError("Fixed E535 mounts differ from the worker pins")
    paths = {name: f"/inputs/{name}" for name in MOUNTS}
    files = (
        *(
            name
            for name in e492.BASE_FILES
            if name not in (e492.ATTESTATION, e492.OPERATOR_FILE)
        ),
        "scripts/ml/evaluate_e511_three_arm_endpoints.py",
        "scripts/ml/run_e527_h1_mask_corroboration.py",
        h1.LOCK,
        ENTRY.replace(".", "/") + ".py",
    )
    parts, digest = e492.package_payload(
        files, json.dumps(paths, sort_keys=True), preserve_newlines=True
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
            prefix + "scope": e535.SCOPE,
            prefix + "source-payload-sha256": digest,
            prefix + "e503-training-sha256": e535.BINDS["e503_training"],
            prefix + "e40-manifest-sha256": e535.BINDS["l4_manifest"],
            prefix + "e40-pool-sha256": e535.BINDS["l4_pool"],
            prefix + "output-file": OUTPUT,
        },
        resources,
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        "4Gi",
        "e535-h1-l4-context",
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
            "mountPath": paths[name],
            "subPath": source,
            "readOnly": True,
        }
        for name, source in MOUNTS.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
