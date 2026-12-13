"""Render the E648 prototype review Job locally."""

import argparse
import json
from pathlib import Path

from preprocessing.slide_statistics import digest
from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e492_nested_optimus_mitosis_job import bootstrap, package_payload
from scripts.ml.render_e613_h1_concept_review_packet_job import (
    REQUIREMENTS as WSI_RUNTIME,
)
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_e636_test_followup_jobs import JOB_NAMES, PREFIX, SCRATCH
from scripts.ml.render_e646_e636_validation_abstention_job import E642_JOB, job_config
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    _cpu_settings,
)


BASE = "e648-e636-prototype-naming"
JOB_NAME = f"mammaprint-{BASE}-20261213"
ENTRY = "scripts.ml.run_e648_e636_prototype_naming"


def render():
    # E642 replay was verified on this exact node and runtime.
    job = json.loads(E642_JOB.read_bytes())
    if job["metadata"]["name"] != JOB_NAMES["inference"]:
        raise ValueError("Expected the successful E642 retry manifest")
    validation = job_config()
    config = {
        key: validation[key]
        for key in (
            "reference_roster",
            "data_mapping",
            "archive",
            "fcos",
            "expected_fit_slides",
        )
    }
    # Use the development-only replay witnesses from the approved E642 recipe.
    from scripts.ml.render_e636_test_followup_jobs import inference_config

    config["witness"] = inference_config()["witness"]
    payload, archive_sha = package_payload(
        _minimal_package(ENTRY), json.dumps(config, sort_keys=True)
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *WSI_RUNTIME)):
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
            f"/fit-output/{BASE}",
        )
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/worker.private.stderr; then '
        "stage=$(cat /scratch/artifacts/stage 2>/dev/null || echo startup); "
        'printf "E648 failed at stage %s.\n" "$stage" >&2; exit 1; fi'
    )
    template = job["spec"]["template"]
    pod = template["spec"]
    container = pod["containers"][0]
    settings = _cpu_settings("4", "", mlflow=True)
    del settings[PAYLOAD_ENV]
    settings.update(
        payload,
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
        GIT_TERMINAL_PROMPT="0",
    )
    job["metadata"]["name"] = JOB_NAME
    job["metadata"]["annotations"].update(
        {
            PREFIX
            + "scope": "e636-c24-development-replay-and-validation-naming-review",
            PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{BASE}",
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": digest(config),
            PREFIX + "e642-manifest-sha256": validation["inference_manifest_sha256"],
        }
    )
    template["metadata"]["labels"]["app"] = JOB_NAME
    pod["volumes"].append(
        {
            "name": "wsi-data",
            "persistentVolumeClaim": {"claimName": "data-ro", "readOnly": True},
        }
    )
    container["volumeMounts"].extend(
        [
            {
                "name": "wsi-data",
                "mountPath": "/mnt/data/MOU/breast/mammaprint",
                "subPath": "MOU/breast/mammaprint",
                "readOnly": True,
            },
            {
                "name": "results",
                "mountPath": "/mnt/projects/quality_control/resampled_mammaprint",
                "subPath": "quality_control/resampled_mammaprint",
                "readOnly": True,
            },
        ]
    )
    container.update(
        name=BASE,
        env=[{"name": name, "value": value} for name, value in settings.items()],
        args=[
            bootstrap(
                ["/bin/bash", "-c", protected, BASE, *command],
                tuple(payload),
                archive_sha,
                scratch=SCRATCH,
            )
        ],
    )
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
