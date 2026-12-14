"""Publish the exact E649 C16 fit and verified aggregate metrics to MLflow."""

import argparse
import json
import math
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
from mlflow import MlflowClient

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.run_e650_e636_c16_test_inference import load_frozen_model


EXPERIMENT_ID = "3"
UI = "https://mlflow-s3.rationai.cloud.trusted.e-infra.cz"
RUN_NAME = "MammaPrint | H-optimus-1 PANTHER C16 + FCOS | frozen E649"
MODEL_TAG = "mammaprint.e649_frozen_model_sha256"
MODEL_FILE = "frozen-c16.npz"
MODEL_README = """# H-optimus-1 PANTHER C16 with FCOS interaction

The frozen E649 fit is the exact array bundle scored by E650. It includes the PCA,
diagonal Gaussian mixture, affine Ridge weights and FCOS interaction coefficients.
The metrics are aggregate receipts from the original evaluations.

## Inference

Use the repository's E650 loader `load_frozen_model` on `frozen-c16.npz` and
the E642 `encode` function on a slide's H-optimus-1 L1 CM5 Parquet tile bag.
The bag carries x, y, embedding, residual_overlap and epithelium_overlap.
The recipe keeps tiles with residual_overlap > 0.90 and assigns epithelial weight
0.5 + 0.5 × epithelium_overlap. Form the affine score from the pooled mean and
prototype block with the saved mean_weights, prototype_weights and ridge_offset.
Apply the E636 `apply_ols_fcos_interaction` function using the saved fcos_beta,
that score, and log1p of the slide's FCOS mitotic density per mm². The final score
is the predicted continuous MammaPrint index. The artifact `provenance.json`
identifies the repository revision and evaluation receipts.
"""


def stage(model, config, model_dir, metrics_path):
    model_dir.mkdir()
    staged = model_dir / MODEL_FILE
    shutil.copyfile(model, staged)
    sha = config["params"]["frozen_model_sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", sha) or file_digest(staged) != sha:
        raise ValueError("The mounted model does not match the E650 receipt")
    loaded, arrays = load_frozen_model(staged)
    with np.load(staged, allow_pickle=False) as raw:
        if set(raw.files) != arrays.keys() | {"pca_components"}:
            raise ValueError("Unexpected arrays in the frozen model")
    if loaded.components != 16:
        raise ValueError("Expected the fitted C16 model")
    if not config["metrics"] or not all(
        math.isfinite(x) for x in config["metrics"].values()
    ):
        raise ValueError("Expected finite aggregate metrics")
    (model_dir / "README.md").write_text(MODEL_README, encoding="utf-8")
    write_json(
        model_dir / "provenance.json",
        config["provenance"] | {"params": config["params"]},
    )
    write_json(metrics_path, config["metrics"])


def publish(client, config, staging):
    target = client.get_experiment(EXPERIMENT_ID)
    if (target.name, target.lifecycle_stage, target.artifact_location) != (
        "MammaPrint",
        "active",
        "mlflow-artifacts:/3",
    ):
        raise ValueError("Unexpected MammaPrint MLflow destination")
    sha = config["params"]["frozen_model_sha256"]
    matches = client.search_runs(
        [EXPERIMENT_ID], f"tags.`{MODEL_TAG}` = '{sha}'", max_results=2
    )
    if len(matches) > 1:
        raise ValueError("Multiple MLflow runs already claim this frozen model")
    run = (
        matches[0]
        if matches
        else client.create_run(
            EXPERIMENT_ID,
            run_name=RUN_NAME,
            tags={
                MODEL_TAG: sha,
                "mammaprint.publication": "E659",
                "mlflow.note.content": "Frozen E649-r2 H-optimus-1 PANTHER C16 fit with FCOS interaction. The attached model is the exact array bundle assessed in E650.",
            },
        )
    )
    run_id = run.info.run_id
    if run.info.artifact_uri != f"mlflow-artifacts:/3/{run_id}/artifacts":
        raise ValueError("Unexpected MLflow artifact location")
    url = f"{UI}/#/experiments/{EXPERIMENT_ID}/runs/{run_id}"
    print(
        json.dumps(
            {
                "experiment": "E659",
                "mlflow_run_id": run_id,
                "url": url,
                "stage": "run-open",
            }
        ),
        flush=True,
    )
    files = {
        path.relative_to(staging).as_posix(): path
        for path in staging.rglob("*")
        if path.is_file()
    }
    root = client.list_artifacts(run_id)
    if any(
        entry.path not in {"model", "aggregate-metrics.json"}
        or entry.is_dir != (entry.path == "model")
        for entry in root
    ):
        raise ValueError("Unexpected root artifacts on the candidate run")
    observed = {entry.path for entry in root if not entry.is_dir}
    if any(entry.path == "model" for entry in root):
        observed.update(entry.path for entry in client.list_artifacts(run_id, "model"))
    if observed - files.keys():
        raise ValueError("Unexpected model artifacts on the candidate run")
    for name in sorted(files.keys() - observed):
        folder = Path(name).parent.as_posix()
        client.log_artifact(
            run_id, str(files[name]), artifact_path=None if folder == "." else folder
        )
    verified = {}
    with TemporaryDirectory(prefix=".e659-verify-", dir=staging) as checked:
        for name, local in sorted(files.items()):
            remote = Path(client.download_artifacts(run_id, name, dst_path=checked))
            verified[name] = file_digest(remote)
            if verified[name] != file_digest(local):
                raise ValueError(f"MLflow readback differed for {name}")
    for key, value in config["params"].items():
        existing = run.data.params.get(key)
        if existing is None:
            client.log_param(run_id, key, value)
        elif existing != value:
            raise ValueError(f"Existing MLflow parameter differs for {key}")
    for key, value in config["metrics"].items():
        existing = run.data.metrics.get(key)
        if existing is None:
            client.log_metric(run_id, key, value)
        elif existing != value:
            raise ValueError(f"Existing MLflow metric differs for {key}")
    updated = client.get_run(run_id)
    if any(
        updated.data.metrics.get(k) != v for k, v in config["metrics"].items()
    ) or any(updated.data.params.get(k) != v for k, v in config["params"].items()):
        raise ValueError("MLflow metric or parameter readback differed")
    if updated.info.status != "FINISHED":
        client.set_terminated(run_id, status="FINISHED")
    if client.get_run(run_id).info.status != "FINISHED":
        raise ValueError("The verified MLflow run did not finish")
    return {
        "experiment": "E659",
        "mlflow_run_id": run_id,
        "url": url,
        "status": "FINISHED",
        "verified_artifacts": verified,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "model", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    config = json.loads(args.config.read_bytes())
    with TemporaryDirectory(prefix=".e659-stage-", dir=args.scratch) as root:
        staging = Path(root)
        stage(args.model, config, staging / "model", staging / "aggregate-metrics.json")
        result = publish(
            MlflowClient(tracking_uri=mlflow.get_tracking_uri()), config, staging
        )
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
