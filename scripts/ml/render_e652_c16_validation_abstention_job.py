"""Render the C16 validation abstention Job without submitting it."""

import argparse
import json
from pathlib import Path

from preprocessing.slide_statistics import digest
from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_e636_test_followup_jobs import (
    C16_REPLAY_TOLERANCES,
    E636_RESULTS,
    E649_BASE,
    EVIDENCE,
    INPUTS,
    JOB_NAMES,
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
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    FCOS_VAL_BYTES,
    FCOS_VAL_RUN,
    FCOS_VAL_SHA256,
)
from scripts.ml.run_e650_e636_c16_test_inference import ARM
from scripts.ml.run_e651_c16_abstention import PREDICTIONS


BASE = "e652-c16-validation-abstention"
JOB_NAME = f"mammaprint-{BASE}-20261214"
ENTRY = "scripts.ml.run_e652_c16_validation_abstention"
E650_RECEIPT = EVIDENCE / "e650-e636-c16-test-inference-result-20261214.json"
E649_RECEIPT = EVIDENCE / "e649-e636-c16-prototype-naming-result-20261214.json"


def job_config():
    e650 = json.loads(E650_RECEIPT.read_bytes())
    e649 = json.loads(E649_RECEIPT.read_bytes())
    witness = json.loads(E636_RESULTS.read_bytes())
    dev = inference_config()
    model = "frozen-c16.private.npz"
    if (
        e650["experiment"] != "E650"
        or e649["experiment"] != "E649"
        or e650["arm"] != ARM
        or e649["arm"] != ARM
        or e650["primary_test_cohort"] != "test"
        or e650["test_family_overlap_families"] != 0
        or e650["source_review_packet_id"] != e649["packet_id"]
        or e650["frozen_model_sha256"] != e649["artifacts"][model]
        or e649["replay"]["absolute_tolerances"] != C16_REPLAY_TOLERANCES
    ):
        raise ValueError("The E649 and E650 receipts do not identify the same C16 fit")
    test = e650["cohorts"]["test"]
    return {
        **{key: dev[key] for key in ("reference_roster", "data_mapping", "archive")},
        "val_fcos": {
            "run_id": FCOS_VAL_RUN,
            "bytes": FCOS_VAL_BYTES,
            "sha256": FCOS_VAL_SHA256,
        },
        "frozen_model": {
            "path": f"/review-input/{model}",
            "sha256": e650["frozen_model_sha256"],
        },
        "witness": {
            "validation_metrics": witness["cohorts"]["validation_304"]["arm_metrics"][
                ARM
            ],
            "validation_beta": witness["fcos_betas"]["validation_304"][
                "panther_c16_epi"
            ]["interaction"],
        },
        "replay_tolerances": C16_REPLAY_TOLERANCES,
        "test": {
            "predictions": {
                "path": f"/analysis-input/{PREDICTIONS}",
                "sha256": e650["artifacts"][PREDICTIONS],
            },
            "data_mapping": dev["data_mapping"],
            "slides": test["slides"],
            "families": test["families"],
            "wrong_signs": test["metrics"]["wrong_signs"],
        },
    }


def render():
    job = json.loads((EVIDENCE / "e650-e636-c16-test-inference.job.json").read_bytes())
    if job["metadata"]["name"] != JOB_NAMES["c16-test"]:
        raise ValueError("Expected the successful E650 runtime manifest")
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
        ("python", "-m", ENTRY, "--config", CONFIG_NAME, "--scratch", SCRATCH)
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/worker.private.stderr; then '
        "stage=$(cat /scratch/artifacts/stage 2>/dev/null || echo startup); "
        'printf "E652 failed at stage %s.\n" "$stage" >&2; exit 1; fi'
    )
    template = job["spec"]["template"]
    pod = template["spec"]
    container = pod["containers"][0]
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
    job["metadata"]["annotations"] = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "scope": "score-c16-validation-apply-cutoffs-to-existing-e650-test",
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": digest(config),
        PREFIX + "depends-on": JOB_NAMES["c16-test"],
        PREFIX + "output": "aggregate-validation-curve-and-fixed-cutoff-results-stdout",
    }
    template["metadata"]["labels"]["app"] = JOB_NAME
    mounts = {
        config["reference_roster"]["path"]: INPUTS["reference_roster"][1],
        config["data_mapping"]["path"]: INPUTS["data_mapping"][1],
        config["frozen_model"]["path"]: f"{PROJECT}/{E649_BASE}/frozen-c16.private.npz",
        config["test"]["predictions"]["path"]: (
            f"{PROJECT}/e650-e636-c16-test-inference/{PREDICTIONS}"
        ),
    }
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container.update(
        name=BASE,
        env=[{"name": name, "value": value} for name, value in settings.items()],
        args=[
            _worker_bootstrap(
                ["/bin/bash", "-c", protected, BASE, *command], archive_sha, SCRATCH
            )
        ],
        volumeMounts=[
            {"name": "results", "mountPath": path, "subPath": source, "readOnly": True}
            for path, source in mounts.items()
        ]
        + [{"name": "scratch", "mountPath": "/scratch"}],
    )
    container["securityContext"]["readOnlyRootFilesystem"] = True
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    args.write.write_text(json.dumps(render(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
