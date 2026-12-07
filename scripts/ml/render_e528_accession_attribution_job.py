"""Render the predefined E528 CPU Job without submitting it."""

import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import render_e526_accession_transfer_job as e526
from scripts.ml import run_e528_accession_attribution as e528
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e528-accession-attribution-20261207"
ENTRY = "scripts.ml.run_e528_accession_attribution"
OUTPUT = f"/scratch/{JOB}.json"


def render():
    e492.verify_pin(ROOT / e526.LOCK, e526.LOCK_SHA)
    e492.verify_pin(ROOT / e528.E526_AGGREGATE, e528.E526_AGGREGATE_SHA)
    config = {
        "lock": e526.LOCK,
        "sources": {name: pair[0] for name, pair in e492.SOURCE_MOUNTS.items()},
        "e492_fit": "/e492-fit",
        "e508_lock": "/witness/fit-lock.json",
        "e503_training": "/witness/e503-training.npz",
    }
    files = (
        *(name for name in e492.BASE_FILES if name != e492.ATTESTATION),
        "scripts/ml/evaluate_e511_three_arm_endpoints.py",
        "scripts/ml/run_e512_protected_density.py",
        "scripts/ml/run_e516_cross_scale_density.py",
        "scripts/ml/run_e520_h1_directional_loss.py",
        "scripts/ml/run_e521_l2_dropout_expectation.py",
        "scripts/ml/run_e523_h1_density_exposure.py",
        "scripts/ml/run_e526_accession_transfer.py",
        e526.LOCK,
        e528.E526_AGGREGATE,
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
            prefix
            + "scope": "original-training-accession-2023-24-to-2025-reused-attribution",
            prefix + "source-payload-sha256": digest,
            prefix + "e492-training-source-lock-sha256": e526.LOCK_SHA,
            prefix + "e526-published-aggregate-sha256": e528.E526_AGGREGATE_SHA,
            prefix + "output-file": OUTPUT,
        },
        resources,
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        "4Gi",
        "e528-accession-attribution",
    )
    job["spec"]["activeDeadlineSeconds"] = 3600
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    mounts = (
        *e492.SOURCE_MOUNTS.values(),
        *(
            (f"{config['e492_fit']}/{name}", f"{e526.FIT_PATH}/{name}")
            for name in (
                "manifest.json",
                "training-input-receipt.json",
                "predictions.private.npz",
            )
        ),
        (config["e508_lock"], f"{e526.WITNESS_PATH}/fit-lock.json"),
        (config["e503_training"], f"{e526.WITNESS_PATH}/e503-training.npz"),
    )
    container["volumeMounts"] = [
        {"name": "results", "mountPath": target, "subPath": source, "readOnly": True}
        for target, source in mounts
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
