"""Render the frozen C16 validation scatter Job locally."""

import argparse
import json
from pathlib import Path

from preprocessing.slide_statistics import digest
from scripts.ml.render_e85_e86_storage_local_fit import RUNTIME
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_e636_test_followup_jobs import EVIDENCE, PREFIX, SCRATCH
from scripts.ml.render_e652_c16_validation_abstention_job import ENTRY, JOB_NAME, job_config
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


JOB = "mammaprint-c16-validation-scatter"
SOURCE = Path(__file__).with_name("c16_validation_plot.py")
E652_RECEIPT = EVIDENCE / "e652-c16-validation-abstention-result-20261214.json"


def render():
    config = job_config()
    config.pop("test")
    receipt = json.loads(E652_RECEIPT.read_bytes())
    if receipt["experiment"] != "E652" or receipt["frozen_model_sha256"] != config["frozen_model"]["sha256"]:
        raise ValueError("E652 receipt must identify the frozen C16 model")
    config["e652_validation_metrics"] = receipt["cohorts"]["validation"]["all_scores"]

    job = json.loads((EVIDENCE / "e652-c16-validation-abstention.job.json").read_bytes())
    if job["metadata"]["name"] != JOB_NAME:
        raise ValueError("Expected the approved E652 runtime manifest as the template")
    payload, archive_sha = _package_payload(
        _minimal_package(ENTRY), json.dumps(config, sort_keys=True),
        extra_files={SOURCE.name: SOURCE.read_text(encoding="utf-8")},
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS, "matplotlib==3.10.8")):
        command.extend(("--with", requirement))
    command.extend(("python", "-m", SOURCE.stem, "--config", CONFIG_NAME, "--scratch", SCRATCH))
    protected = (
        'if ! "$@" 2>/scratch/worker/worker.private.stderr; then '
        "stage=$(cat /scratch/artifacts/stage 2>/dev/null || echo startup); "
        'printf "C16 validation plot failed at stage %s.\\n" "$stage" >&2; exit 1; fi'
    )

    job["metadata"]["name"] = JOB
    job["metadata"]["annotations"] = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "scope": "frozen-e649-c16-validation-only-scatter",
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": digest(config),
        PREFIX + "output": "validation-scatter-png-without-identifiers-and-aggregate-metrics-stdout",
    }
    template = job["spec"]["template"]
    template["metadata"]["labels"]["app"] = JOB
    container = template["spec"]["containers"][0]
    mounts = container["volumeMounts"]
    container["volumeMounts"] = [mount for mount in mounts if not mount["mountPath"].startswith("/analysis-input/")]
    settings = _cpu_settings(container["resources"]["requests"]["cpu"], payload, mlflow=True)
    settings.update(
        HOME="/scratch", XDG_CACHE_HOME="/scratch/.cache", UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
    )
    container["name"] = "c16-validation-scatter"
    container["env"] = [{"name": name, "value": value} for name, value in settings.items()]
    container["args"] = [
        _worker_bootstrap(["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH)
    ]
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    args.write.write_text(json.dumps(render(), indent=2) + "\n", encoding="utf-8")
