"""Render the original grouped L2 CM5 controls Job for Kubas review."""

import json

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml import run_e544_metadata_free_controls as worker
from scripts.ml.assemble_e492_train_inputs import LOCK_SHA
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e544-metadata-free-controls-20261207"
ENTRY = "scripts.ml.run_e544_metadata_free_controls"
LOCK = "outputs/experiment-overview/evidence/e492-training-source-lock-20261206.json"
OUTPUT = f"/scratch/{JOB}.json"
MOUNTS = {
    **{key: e492.SOURCE_MOUNTS[key] for key in ("roster", "mapping", "l2-pool")},
    "raw-witness": (
        "/fit-input/e492-raw-witness.npz",
        f"{e492.PROJECT}/{e492.OUTPUT_NAME}/predictions.private.npz",
    ),
}


def render():
    e492.verify_pin(ROOT / LOCK, LOCK_SHA)
    config = json.dumps(
        {
            "source_lock": LOCK,
            "sources": {key: pair[0] for key, pair in MOUNTS.items()},
        },
        sort_keys=True,
    )
    files = (
        *(
            name
            for name in e492.BASE_FILES
            if name not in (e492.ATTESTATION, e492.OPERATOR_FILE)
        ),
        "scripts/ml/run_e102_context_adaptive_fusion.py",
        "scripts/ml/run_e130_l2_nuisance_ridge.py",
        "scripts/ml/run_e133_mask_compartment_fusion.py",
        "scripts/ml/run_e143_sending_institution_calibration.py",
        "scripts/ml/run_l2_cm5_assay_year.py",
        ENTRY.replace(".", "/") + ".py",
        LOCK,
    )
    parts, digest = e492.package_payload(files, config, preserve_newlines=True)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in e492.REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(("python", "-m", ENTRY, "--config", CONFIG_NAME, "--output", OUTPUT))
    settings = _cpu_settings("4", "", mlflow=False)
    settings.pop(PAYLOAD_ENV)
    settings.update(
        parts,
        HOME="/scratch",
        PYTHONHASHSEED="20261205",
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    prefix = "mammaprint.rationai.org/"
    job = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": worker.SCOPE,
            prefix + "source-payload-sha256": digest,
            prefix + "e492-training-source-lock-sha256": LOCK_SHA,
            prefix + "e492-raw-training-witness-sha256": worker.RAW_WITNESS_SHA,
            prefix + "output-file": OUTPUT,
        },
        {"cpu": "4", "memory": "6Gi"},
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        None,
        "e544-metadata-free-controls",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {"name": "results", "mountPath": target, "subPath": source, "readOnly": True}
        for target, source in MOUNTS.values()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
