"""Render the planned E526 CPU Job for exact submission review."""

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
from scripts.ml.run_e512_protected_density import E492_FIT_SHA, E508_LOCK_SHA
from scripts.ml.run_e526_accession_transfer import E503_TRAINING_SHA, YEAR_SHA


JOB = "mammaprint-e526-accession-transfer-20261207"
ENTRY = "scripts.ml.run_e526_accession_transfer"
OUTPUT = f"/scratch/{JOB}.json"
FIT_PATH = f"{e492.PROJECT}/{e492.OUTPUT_NAME}"
WITNESS_PATH = f"{e492.PROJECT}/20261206-next-research/e508-fit/inputs"


def render():
    e492.verify_pin(ROOT / LOCK, LOCK_SHA)
    config = {
        "binder": {
            "lock": {"path": LOCK, "sha256": LOCK_SHA},
            "sources": {name: pair[0] for name, pair in e492.SOURCE_MOUNTS.items()},
        },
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
            prefix + "scope": "original-training-accession-2023-24-to-2025",
            prefix + "source-payload-sha256": digest,
            prefix + "e492-training-source-lock-sha256": LOCK_SHA,
            prefix + "e492-fit-sha256": E492_FIT_SHA,
            prefix + "e508-training-lock-sha256": E508_LOCK_SHA,
            prefix + "e503-training-witness-sha256": E503_TRAINING_SHA,
            prefix + "accession-year-array-sha256": YEAR_SHA,
            prefix + "output-file": OUTPUT,
        },
        limits | {"ephemeral-storage": "4Gi"},
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        "4Gi",
        "e526-accession-transfer",
        resource_limits=limits,
    )
    job["spec"]["activeDeadlineSeconds"] = 3600
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    mounts = [
        *e492.SOURCE_MOUNTS.values(),
        *(
            (f"{config['e492_fit']}/{name}", f"{FIT_PATH}/{name}")
            for name in (
                "manifest.json",
                "training-input-receipt.json",
                "predictions.private.npz",
            )
        ),
        (config["e508_lock"], f"{WITNESS_PATH}/fit-lock.json"),
        (config["e503_training"], f"{WITNESS_PATH}/e503-training.npz"),
    ]
    container["volumeMounts"] = [
        {"name": "results", "mountPath": mount, "subPath": source, "readOnly": True}
        for mount, source in mounts
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
