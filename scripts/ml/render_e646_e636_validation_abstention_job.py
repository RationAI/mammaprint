"""Render the E646 validation-calibrated E636 abstention Job locally."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from preprocessing.slide_statistics import digest
from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_e636_test_followup_jobs import (
    EVIDENCE,
    JOB_NAMES,
    OUTPUT_MOUNT,
    PREFIX,
    SCRATCH,
    inference_config,
    output_dir,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    POOL_REQUIREMENTS,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e642_e636_test_inference import ARM, TEST_SLIDES


BASE = "e646-e636-validation-abstention"
JOB_NAME = f"mammaprint-{BASE}-20261213"
ENTRY = "scripts.ml.run_e646_e636_validation_abstention"
E642_JOB = EVIDENCE / "e642-e636-test-inference-r2.job.json"
E642_RECEIPT = EVIDENCE / "e642-e636-test-inference-result-20261213.json"


def job_config():
    receipt_bytes = E642_RECEIPT.read_bytes()
    receipt = json.loads(receipt_bytes)
    e642 = inference_config()
    if (
        receipt["experiment"] != "E642"
        or receipt["arm"] != ARM
        or receipt["config_sha256"] != digest(e642)
        or receipt["test_family_disjoint_slides"] != TEST_SLIDES
    ):
        raise ValueError("Expected the pinned, completed E642 test inference")
    return {
        **{
            key: e642[key]
            for key in ("reference_roster", "data_mapping", "fcos", "archive")
        },
        "witness": {
            key: e642["witness"][key]
            for key in ("validation_beta", "validation_metrics")
        },
        "expected_fit_slides": receipt["fit_slides"],
        "inference_directory": str(output_dir("inference")),
        "inference_manifest_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
    }


def render():
    # Keep the runtime image, node affinity, resource envelope and mounts of the
    # successful E642 retry so the validation replay uses the same environment.
    job = json.loads(E642_JOB.read_bytes())
    if job["metadata"]["name"] != JOB_NAMES["inference"]:
        raise ValueError("Expected the E642 retry manifest")
    config = job_config()
    payload, archive_sha = _package_payload(
        _minimal_package(ENTRY), json.dumps(config, sort_keys=True)
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys(
        (*RUNTIME, *POOL_REQUIREMENTS, "matplotlib==3.10.8")
    ):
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
            str(OUTPUT_MOUNT / BASE),
        )
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/worker.private.stderr; then '
        "stage=$(cat /scratch/artifacts/stage 2>/dev/null || echo startup); "
        'printf "E646 failed at stage %s.\n" "$stage" >&2; exit 1; fi'
    )
    template = job["spec"]["template"]
    container = template["spec"]["containers"][0]
    settings = _cpu_settings(
        container["resources"]["requests"]["cpu"], payload, mlflow=True
    )
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
    )
    job["metadata"]["name"] = JOB_NAME
    job["metadata"]["annotations"].update(
        {
            PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{BASE}",
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": digest(config),
            PREFIX + "depends-on": JOB_NAMES["inference"],
            PREFIX + "e642-manifest-sha256": config["inference_manifest_sha256"],
        }
    )
    template["metadata"]["labels"]["app"] = JOB_NAME
    container.update(
        name=BASE,
        env=[{"name": name, "value": value} for name, value in settings.items()],
        args=[
            _worker_bootstrap(
                ["/bin/bash", "-c", protected, BASE, *command], archive_sha, SCRATCH
            )
        ],
    )
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(render(), indent=2) + "\n"
    if args.write:
        args.write.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
