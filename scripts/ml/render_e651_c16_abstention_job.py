"""Render the read-only C16 historical test abstention Job."""

import argparse
import json
from pathlib import Path

from preprocessing.slide_statistics import digest
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_e636_test_followup_jobs import (
    EVIDENCE,
    INPUTS,
    JOB_NAMES,
    PREFIX,
    PROJECT,
    SCRATCH,
    output_dir,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e651_c16_abstention import PREDICTIONS


BASE = "e651-c16-test-abstention"
JOB_NAME = f"mammaprint-{BASE}-20261214"
ENTRY = "scripts.ml.run_e651_c16_abstention"


def render():
    receipt = json.loads(
        (EVIDENCE / "e650-e636-c16-test-inference-result-20261214.json").read_bytes()
    )
    if (
        receipt["experiment"] != "E650"
        or receipt["arm"] != "panther_c16_epi_plus_fcos_inter"
        or receipt["primary_test_cohort"] != "test"
        or receipt["test_family_overlap_families"] != 0
    ):
        raise ValueError("Expected the completed family-disjoint E650 test inference")
    filename, mapping_source, mapping_sha = INPUTS["data_mapping"]
    test = receipt["cohorts"]["test"]
    config = {
        "predictions": {
            "path": f"/analysis-input/{PREDICTIONS}",
            "sha256": receipt["artifacts"][PREDICTIONS],
        },
        "data_mapping": {"path": f"/analysis-input/{filename}", "sha256": mapping_sha},
        "arm": receipt["arm"],
        "slides": test["slides"],
        "families": test["families"],
        "wrong_signs": test["metrics"]["wrong_signs"],
    }
    payload, archive_sha = _package_payload(
        _minimal_package(ENTRY), json.dumps(config, sort_keys=True)
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in ("numpy==2.4.4", "pyarrow==23.0.1", "pyyaml==6.0.3"):
        command.extend(("--with", requirement))
    command.extend(("python", "-m", ENTRY, "aggregate", "--config", CONFIG_NAME))
    protected = (
        'if ! "$@" 2>/scratch/worker/worker.private.stderr; then '
        'printf "E651 aggregate sweep failed.\n" >&2; exit 1; fi'
    )
    settings = _cpu_settings("1", payload, mlflow=False)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    job = _cpu_manifest(
        JOB_NAME,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX + "scope": "read-only-e650-historical-test-coverage-agreement",
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": digest(config),
            PREFIX + "depends-on": JOB_NAMES["c16-test"],
            PREFIX + "output": "aggregate-coverage-counts-stdout",
        },
        {"cpu": "1", "memory": "1Gi"},
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, BASE, *command], archive_sha, SCRATCH
        ),
        None,
        BASE,
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    inference_base = output_dir("c16-test").name
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": spec["path"],
            "subPath": source,
            "readOnly": True,
        }
        for spec, source in (
            (config["predictions"], f"{PROJECT}/{inference_base}/{PREDICTIONS}"),
            (config["data_mapping"], mapping_source),
        )
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    args.write.write_text(json.dumps(render(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
