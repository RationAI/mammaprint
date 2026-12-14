"""Render the E636 prototype review Jobs locally."""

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
from scripts.ml.render_e636_test_followup_jobs import (
    C16_REPLAY_TOLERANCES,
    E636_RESULTS,
    E649_BASE,
    E649_RETRY_JOB,
    JOB_NAMES,
    PREFIX,
    SCRATCH,
    inference_config,
)
from scripts.ml.render_e646_e636_validation_abstention_job import E642_JOB, job_config
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    _cpu_settings,
)
from scripts.ml.run_e649_e636_c16_prototype_naming import ARM as C16_ARM


BASE = "e648-e636-prototype-naming"
JOB_NAME = f"mammaprint-{BASE}-20261213"
ENTRY = "scripts.ml.run_e648_e636_prototype_naming"


def render(components=24, *, retry_1=False, retry_2=False):
    if retry_1 and retry_2:
        raise ValueError("Select one review retry")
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
    if components == 16:
        experiment = "E649"
        base = E649_BASE
        job_name = f"mammaprint-{base}-20261214"
        if retry_1:
            job_name += "-r1"
        if retry_2:
            job_name = E649_RETRY_JOB
            config["replay_tolerances"] = C16_REPLAY_TOLERANCES
        entry = "scripts.ml.run_e649_e636_c16_prototype_naming"
        evidence = json.loads(E636_RESULTS.read_bytes())
        config["witness"] = {
            "validation_beta": evidence["fcos_betas"]["validation_304"][
                "panther_c16_epi"
            ]["interaction"],
            "validation_metrics": evidence["cohorts"]["validation_304"]["arm_metrics"][
                C16_ARM
            ],
        }
    elif components == 24 and not (retry_1 or retry_2):
        experiment, base, job_name, entry = "E648", BASE, JOB_NAME, ENTRY
        config["witness"] = inference_config()["witness"]
    else:
        raise ValueError("The review supports the archived E636 C16 and C24 fits")
    payload, archive_sha = package_payload(
        _minimal_package(entry), json.dumps(config, sort_keys=True)
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *WSI_RUNTIME)):
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            entry,
            "--config",
            CONFIG_NAME,
            "--scratch",
            SCRATCH,
            "--output",
            f"/fit-output/{base}",
        )
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/worker.private.stderr; then '
        "stage=$(cat /scratch/artifacts/stage 2>/dev/null || echo startup); "
        f'printf "{experiment} failed at stage %s.\n" "$stage" >&2; exit 1; fi'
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
    job["metadata"]["name"] = job_name
    job["metadata"]["annotations"].update(
        {
            PREFIX
            + "scope": f"e636-c{components}-development-replay-and-validation-naming-review",
            PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{base}",
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": digest(config),
            PREFIX + "e642-manifest-sha256": validation["inference_manifest_sha256"],
        }
    )
    template["metadata"]["labels"]["app"] = job_name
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
        name=base,
        env=[{"name": name, "value": value} for name, value in settings.items()],
        args=[
            bootstrap(
                ["/bin/bash", "-c", protected, base, *command],
                tuple(payload),
                archive_sha,
                scratch=SCRATCH,
            )
        ],
    )
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", type=int, choices=(16, 24), default=24)
    parser.add_argument(
        "--retry-1", action="store_true", help="Render the revised C16 replay"
    )
    parser.add_argument(
        "--retry-2",
        action="store_true",
        help="Render C16 replay with bounded tolerances",
    )
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    text = (
        json.dumps(
            render(args.components, retry_1=args.retry_1, retry_2=args.retry_2),
            indent=2,
        )
        + "\n"
    )
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
