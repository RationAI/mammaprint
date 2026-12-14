"""Render E654 for paired validation AUROC comparisons with the E563 baseline."""

import argparse
import json
from pathlib import Path

from scripts.ml.e595_ridge_core import PREDICTIONS
from scripts.ml.render_e85_e86_storage_local_fit import PROJECT
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as BASELINE_JOB
from scripts.ml.render_e636_test_followup_jobs import E636_RESULTS, EVIDENCE
from scripts.ml.render_e653_c16_validation_refinement_ci_job import (
    job_config,
    render_job,
)


BASE = "e654-c16-validation-baseline-ci"
JOB_NAME = f"mammaprint-{BASE}-20261214"
ENTRY = "scripts.ml.run_e654_c16_validation_baseline_ci"
E563 = EVIDENCE / "e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"


def render():
    job = json.loads(
        (EVIDENCE / "e653-c16-validation-refinement-ci.job.json").read_bytes()
    )
    e563 = json.loads(E563.read_bytes())
    original = json.loads(E636_RESULTS.read_bytes())
    if e563["experiment"] != "E563" or e563["test_inputs"]:
        raise ValueError("Expected the development-only E563 baseline")
    config = job_config()
    source = f"{PROJECT}/{BASELINE_JOB}"
    manifest = "/baseline-input/manifest.json"
    predictions = f"/baseline-input/{PREDICTIONS}"
    config["baseline"] = {
        "manifest": {"path": manifest, "sha256": e563["manifest_sha256"]},
        "predictions": predictions,
        "metrics": original["cohorts"]["validation_304"]["arm_metrics"]["uniform"],
    }
    mounts = (
        {
            "name": "results",
            "mountPath": target,
            "subPath": f"{source}/{filename}",
            "readOnly": True,
        }
        for target, filename in (
            (manifest, "manifest.json"),
            (predictions, PREDICTIONS),
        )
    )
    return render_job(
        job,
        config,
        name=JOB_NAME,
        base=BASE,
        entry=ENTRY,
        scope="c16-validation-auroc-intervals-versus-mean-pooled-ridge-and-preceding-model",
        extra_mounts=mounts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", required=True, type=Path)
    args = parser.parse_args()
    args.write.write_text(json.dumps(render(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
