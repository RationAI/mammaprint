"""Render the single frozen C16 MLflow publication Job locally."""

import argparse
import json
from pathlib import Path

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_e636_test_followup_jobs import (
    E636_RESULTS,
    E649_BASE,
    PREFIX,
    SCRATCH,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e648_e636_prototype_naming import C16_FROZEN_MODEL
from scripts.ml.run_e650_e636_c16_test_inference import ARM


ENTRY = "scripts.ml.publish_e659_c16_mlflow"
JOB = "mammaprint-e659-publish-c16-mlflow-20261214"
EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
REVIEW = EVIDENCE / "e649-e636-c16-prototype-naming-result-20261214.json"
TEST = EVIDENCE / "e650-e636-c16-test-inference-result-20261214.json"
VAL = EVIDENCE / "e652-c16-validation-abstention-result-20261214.json"
MODEL_MOUNT = f"/model-input/{C16_FROZEN_MODEL}"


def config():
    review, test, val = (json.loads(path.read_bytes()) for path in (REVIEW, TEST, VAL))
    frozen_sha = review["artifacts"][C16_FROZEN_MODEL]
    if (
        review["fit_slides"] != 1427
        or review["review_slides"] != 304
        or review["arm"] != ARM
        or test["arm"] != ARM
        or test["source_review_packet_id"] != review["packet_id"]
        or test["frozen_model_sha256"] != frozen_sha
        or val["frozen_model_sha256"] != frozen_sha
        or test["primary_test_cohort"] != "test"
        or test["cohorts"]["test"]["slides"] != 308
        or test["test_family_overlap_families"] != 0
    ):
        raise ValueError(
            "Expected the archived E649 fit and its matching E650 and E652 receipts"
        )
    e636 = json.loads(E636_RESULTS.read_bytes())
    cohorts = {
        "development_oof": e636["cohorts"]["grouped_oof_1428"]["arm_metrics"][ARM],
        "validation": val["cohorts"]["validation"]["all_scores"],
        "test": test["cohorts"]["test"]["metrics"],
    }
    return {
        "params": {
            "encoder": "H-optimus-1",
            "encoder_revision": "73eae5560d9850d978f7289a1585a91a90dd7cf1",
            "model_arm": ARM,
            "fit_slides": str(review["fit_slides"]),
            "validation_slides": str(review["review_slides"]),
            "test_slides": str(test["cohorts"]["test"]["slides"]),
            "mask": "L1 CM5 Residual90",
            "pca_dimensions": "64",
            "panther_prototypes": "16",
            "ridge_alpha": "1",
            "frozen_model_sha256": frozen_sha,
        },
        "metrics": {
            f"{cohort}_{name}": value
            for cohort, values in cohorts.items()
            for name, value in values.items()
        },
        "provenance": {
            "publication_experiment": "E659",
            "fit_experiment": "E649",
            "review_packet_id": review["packet_id"],
            "fit_job_uid": review["execution"]["review_job_uid"],
            "test_job_uid": test["execution"]["job_uid"],
            "scoring_repo_revision": "acdfca355f3a457738ddce096b71f6fd53af93f0",
            "scoring_module": "scripts.ml.run_e650_e636_c16_test_inference",
            "evidence": {
                path.name: file_digest(path)
                for path in (E636_RESULTS, REVIEW, TEST, VAL)
            },
            "metric_lineage": {
                "development_oof": "E636 separate outer-fold fits",
                "validation": "E652 frozen E649 refit on 304 archived validation slides",
                "test": "E650 frozen E649 refit on 308 family-disjoint historical test slides",
            },
        },
    }


def render():
    inputs = config()
    payload, archive_sha = _package_payload(
        _minimal_package(ENTRY), json.dumps(inputs, sort_keys=True)
    )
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
            "--model",
            MODEL_MOUNT,
            "--scratch",
            SCRATCH,
        )
    )
    settings = _cpu_settings("1", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    job = _cpu_manifest(
        JOB,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX
            + "scope": "publish-exact-frozen-e649-model-and-aggregate-metrics-to-mlflow-experiment-3",
            PREFIX + "frozen-c16-sha256": inputs["params"]["frozen_model_sha256"],
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": digest(inputs),
        },
        {"cpu": "1", "memory": "2Gi"},
        settings,
        _worker_bootstrap(command, archive_sha, SCRATCH),
        None,
        "e659-publish-c16-mlflow",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": MODEL_MOUNT,
            "subPath": f"{PROJECT}/{E649_BASE}/{C16_FROZEN_MODEL}",
            "readOnly": True,
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", required=True, type=Path)
    args = parser.parse_args()
    args.write.write_text(json.dumps(render(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
