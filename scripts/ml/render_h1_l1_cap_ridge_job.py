"""Render the training-only H1 CM5 1,000 vs 3,000 tile-cap ridge Job."""

import json

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, RUNTIME
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES, PROJECT
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


JOB = "mp-l1-h1-cm5-cap-ridge-20261207"
ENTRY = "scripts.ml.run_h1_l1_cap_ridge"


def render() -> dict:
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    sources = (
        *PACKAGE,
        "scripts/ml/export_h1_mil_validation.py",
        "scripts/ml/fit_l1_cm5_encoder_fusion.py",
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/pool_optimus_matched.py",
        ENTRY.replace(".", "/") + ".py",
    )
    payload, archive_sha = _package_payload(sources, json.dumps(config, sort_keys=True))
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            ENTRY,
            "--config",
            CONFIG_NAME,
            "--output",
            f"/fit-output/{JOB}",
            "--scratch",
            "/scratch/artifacts",
        )
    )
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    job = _cpu_manifest(
        JOB,
        {
            "mammaprint.rationai.org/target-context": CONTEXT,
            "mammaprint.rationai.org/source-payload-sha256": archive_sha,
            "mammaprint.rationai.org/output-root": f"/mnt/projects/{PROJECT}/{JOB}",
            "mammaprint.rationai.org/scope": "h1-cm5-training-oof-tile-cap",
        },
        {"cpu": "4", "memory": "12Gi", "ephemeral-storage": "10Gi"},
        settings,
        _worker_bootstrap(command, archive_sha, "/scratch/artifacts"),
        "8Gi",
        JOB,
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
            "subPath": source,
            "readOnly": True,
        }
        for filename, source, _ in inputs.values()
    ] + [
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
