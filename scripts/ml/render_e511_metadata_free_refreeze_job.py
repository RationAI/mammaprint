"""Render the E554 metadata-free E511 re-freeze CPU Job offline."""

import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import render_e526_accession_transfer_job as e526
from scripts.ml import run_e533_training_head_compiler as e533
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)
from scripts.ml.run_e511_metadata_free_refreeze import SCOPE


JOB = "mammaprint-e554-e511-metadata-free-refreeze-20261208"
ENTRY = "scripts.ml.run_e511_metadata_free_refreeze"
OUTPUT_NAME = "20261208-e511-metadata-free-refreeze"
OUT_MOUNT = "/freeze-output"
STORAGE = f"/mnt/projects/{e492.PROJECT}/{OUTPUT_NAME}"
SCRATCH = "/scratch/e554"


def render():
    e492.verify_pin(ROOT / e526.LOCK, e526.LOCK_SHA)
    config = {
        "binder": {
            "lock": {"path": e526.LOCK, "sha256": e526.LOCK_SHA},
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
        "scripts/ml/run_e526_accession_transfer.py",
        "scripts/ml/run_e533_training_head_compiler.py",
        "scripts/ml/run_e542_metadata_ablation.py",
        "scripts/ml/run_e547_metadata_free_h1_compiler.py",
        e526.LOCK,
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
            "--scratch",
            SCRATCH,
            "--output",
            f"{OUT_MOUNT}/{OUTPUT_NAME}",
        )
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/e554.private.stderr; then '
        "printf '%s\\n' 'E511 metadata-free re-freeze failed.' >&2; exit 1; fi"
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
    job = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": SCOPE,
            prefix + "source-payload-sha256": digest,
            prefix + "e492-source-lock-sha256": e526.LOCK_SHA,
            prefix + "e503-published-manifest-sha256": e533.MANIFEST_PIN[1],
            prefix + "e503-published-head-sha256": e533.HEAD_PIN[1],
            prefix + "output-root": STORAGE,
            prefix + "output": "protected-freeze-directory-and-aggregate-json-stdout",
        },
        {"cpu": "4", "memory": "6Gi"},
        settings,
        e492.bootstrap(
            ["/bin/bash", "-c", protected, "e554-protected-refreeze", *command],
            tuple(parts),
            digest,
        ),
        None,
        "e554-e511-metadata-free-refreeze",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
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
    ] + [
        {"name": "results", "mountPath": OUT_MOUNT, "subPath": e492.PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
