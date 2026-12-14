"""Render the validation-only E653 bootstrap Job locally."""

import argparse
import json
from pathlib import Path

from preprocessing.slide_statistics import digest
from scripts.ml.render_e85_e86_storage_local_fit import RUNTIME
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_e636_test_followup_jobs import (
    C16_REPLAY_TOLERANCES,
    E636_RESULTS,
    EVIDENCE,
    PREFIX,
    SCRATCH,
    inference_config,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e653_c16_validation_refinement_ci import ARMS


BASE = "e653-c16-validation-refinement-ci"
JOB_NAME = f"mammaprint-{BASE}-20261214"
ENTRY = "scripts.ml.run_e653_c16_validation_refinement_ci"


def job_config():
    original = json.loads(E636_RESULTS.read_bytes())
    if original["experiment"] != "E636" or original["test_inputs"]:
        raise ValueError("Expected the development-only E636 evidence")
    dev = inference_config()
    val = original["cohorts"]["validation_304"]
    return {
        **{
            key: dev[key]
            for key in ("reference_roster", "data_mapping", "archive", "fcos")
        },
        "replay_tolerances": C16_REPLAY_TOLERANCES,
        "witness": {
            "arm_metrics": {arm: val["arm_metrics"][arm] for arm in ARMS},
            "betas": original["fcos_betas"]["validation_304"][ARMS[0]],
            "bootstrap_draw_sha256": val["bootstrap_draw_sha256"],
        },
    }


def render_job(job, config, *, name, base, entry, scope, extra_mounts=()):
    payload, archive_sha = _package_payload(
        _minimal_package(entry), json.dumps(config, sort_keys=True)
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        ("python", "-m", entry, "--config", CONFIG_NAME, "--scratch", SCRATCH)
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/worker.private.stderr; then '
        "stage=$(cat /scratch/artifacts/stage 2>/dev/null || echo startup); "
        f'printf "{base.split("-", 1)[0].upper()} failed at stage %s.\n" "$stage" >&2; exit 1; fi'
    )
    job["metadata"]["name"] = name
    job["metadata"]["annotations"] = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "scope": scope,
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": digest(config),
        PREFIX + "output": "aggregate-contrasts-stdout",
    }
    template = job["spec"]["template"]
    template["metadata"]["labels"]["app"] = name
    container = template["spec"]["containers"][0]
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    required_mounts = {
        config["reference_roster"]["path"],
        config["data_mapping"]["path"],
        "/scratch",
    }
    container.update(
        name=base,
        env=[{"name": name, "value": value} for name, value in settings.items()],
        args=[
            _worker_bootstrap(
                ["/bin/bash", "-c", protected, base, *command], archive_sha, SCRATCH
            )
        ],
        resources={
            kind: {"cpu": "4", "memory": "16Gi"} for kind in ("requests", "limits")
        },
        volumeMounts=[
            mount
            for mount in container["volumeMounts"]
            if mount["mountPath"] in required_mounts
        ]
        + list(extra_mounts),
    )
    return job


def render():
    job = json.loads(
        (EVIDENCE / "e652-c16-validation-abstention.job.json").read_bytes()
    )
    return render_job(
        job,
        job_config(),
        name=JOB_NAME,
        base=BASE,
        entry=ENTRY,
        scope="c16-validation-only-paired-auroc-intervals",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", required=True, type=Path)
    args = parser.parse_args()
    args.write.write_text(json.dumps(render(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
