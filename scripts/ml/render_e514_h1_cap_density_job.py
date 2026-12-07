"""Render the isolated E514 CPU-only training OOF Job."""

import hashlib
import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import render_e513_adaptive_tile_cap_job as cap
from scripts.ml.assemble_e492_train_inputs import LOCK_SHA
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    POOL_REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e514-h1-cap-density-20261207"
ENTRY = "scripts.ml.run_e514_h1_cap_density"
OUTPUT = f"{JOB}.json"
LOCK = "outputs/experiment-overview/evidence/e492-training-source-lock-20261206.json"


def render():
    e492.verify_pin(ROOT / LOCK, LOCK_SHA)
    if (
        hashlib.sha256((ROOT / cap.CAP_WORKER).read_bytes()).hexdigest()
        != cap.CAP_WORKER_SHA256
    ):
        raise ValueError("The published cap worker changed")
    inputs = {key: cap.FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    config.update(source_lock=LOCK, e492_fit="/e492-fit")
    files = (
        *(
            path
            for path in e492.BASE_FILES
            if path not in (e492.ATTESTATION, e492.OPERATOR_FILE)
        ),
        "scripts/ml/evaluate_e511_three_arm_endpoints.py",
        "scripts/ml/export_h1_mil_validation.py",
        "scripts/ml/fit_l1_cm5_encoder_fusion.py",
        "scripts/ml/pool_optimus_matched.py",
        "scripts/ml/run_e512_protected_density.py",
        "scripts/ml/run_e513_adaptive_tile_cap.py",
        cap.CAP_WORKER,
        cap.CAP_RECEIPT,
        LOCK,
        ENTRY.replace(".", "/") + ".py",
    )
    parts, digest = e492.package_payload(files, json.dumps(config, sort_keys=True))
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*e492.REQUIREMENTS, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            ENTRY,
            "--config",
            CONFIG_NAME,
            "--output",
            f"/fit-output/{OUTPUT}",
            "--scratch",
            "/scratch/e492",
        )
    )
    settings = _cpu_settings("4", "", mlflow=True)
    settings.pop(PAYLOAD_ENV)
    settings.update(
        parts,
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    prefix = "mammaprint.rationai.org/"
    job = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": "original-training-grouped-oof-only",
            prefix + "source-payload-sha256": digest,
            prefix + "e492-training-source-lock-sha256": LOCK_SHA,
            prefix + "output-file": f"/mnt/projects/{e492.PROJECT}/{OUTPUT}",
        },
        {"cpu": "4", "memory": "12Gi", "ephemeral-storage": "10Gi"},
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        "8Gi",
        "e514-h1-cap-density",
    )
    job["spec"]["activeDeadlineSeconds"] = 43200
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": path,
            "readOnly": True,
        }
        for filename, path, _ in inputs.values()
    ] + [
        {
            "name": "results",
            "mountPath": "/e492-fit",
            "subPath": f"{e492.PROJECT}/{e492.OUTPUT_NAME}",
            "readOnly": True,
        },
        {"name": "results", "mountPath": "/fit-output", "subPath": e492.PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
