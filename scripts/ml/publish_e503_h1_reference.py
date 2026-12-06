"""Log the frozen E503 model and dissociated predictions in MammaPrint MLflow."""

from __future__ import annotations

import argparse
import csv
import json
import os
import secrets
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
from mlflow import MlflowClient

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.fit_magnification_mask_screen import write_rows


URI = "https://mlflow-s3.rationai.cloud.trusted.e-infra.cz"
EXPERIMENT = "3"
NAME = "E503 - L1 CM5 H-optimus-1 normalized ridge reference"
PUBLIC_FILES = {"reference-head.npz", "manifest.json", "metrics.csv", "folds.csv"}
PRIVATE_PREDICTIONS = "predictions.private.npz"
DETACHED_PREDICTIONS = "predictions.blinded.csv"
MAX_UPLOAD_BYTES = 200_000


def stage(source, expected, staging):
    manifest_path = source / "manifest.json"
    if source.stat().st_mode & 0o077 or file_digest(manifest_path) != expected:
        raise ValueError("The source must be the exact owner-only E503 freeze")
    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest["experiment"] != "E503"
        or manifest["test_rows_opened"] != 0
        or manifest["deployment_fit_slides"] != 1428
        or set(manifest["artifacts"])
        != (PUBLIC_FILES - {"manifest.json"}) | {PRIVATE_PREDICTIONS}
        or any(
            file_digest(source / name) != digest
            for name, digest in manifest["artifacts"].items()
        )
    ):
        raise ValueError("The frozen model artifact set or lineage changed")
    if staging.exists():
        plan = json.loads((staging / "staging.json").read_bytes())
        if plan["source_manifest_sha256"] != expected:
            raise ValueError("The existing publication stage belongs to another freeze")
        return plan
    if staging.parent.stat().st_mode & 0o077:
        raise ValueError("The staging directory needs an owner-only parent")
    with TemporaryDirectory(prefix=".e503-publish-", dir=staging.parent) as temp:
        folder = Path(temp) / "stage"
        artifacts = folder / "artifacts"
        artifacts.mkdir(mode=0o700, parents=True)
        for name in PUBLIC_FILES:
            shutil.copyfile(source / name, artifacts / name)
        with np.load(source / PRIVATE_PREDICTIONS, allow_pickle=False) as result:
            train = result["splits"] == "train"
            rows = [
                ("train_oof", slide, score)
                for slide, score in zip(
                    result["ids"][train], result["scores"][train], strict=True
                )
            ] + [
                ("reused_archive", slide, score)
                for slide, score in zip(
                    result["archive_ids"], result["archive_scores"], strict=True
                )
            ]
        if len(rows) != 1732 or not all(np.isfinite(score) for _, _, score in rows):
            raise ValueError("Unexpected development prediction coverage")
        secrets.SystemRandom().shuffle(rows)
        rows = [
            (secrets.token_hex(16), scope, slide, score) for scope, slide, score in rows
        ]
        if len({token for token, *_ in rows}) != len(rows):
            raise ValueError("The row token generator returned duplicate values")
        write_rows(
            artifacts / DETACHED_PREDICTIONS,
            [
                {"row_token": token, "scope": scope, "predicted_index": float(score)}
                for token, scope, _, score in rows
            ],
        )
        write_rows(
            folder / "prediction-row-join.private.csv",
            [{"row_token": token, "slide_id": slide} for token, _, slide, _ in rows],
        )
        summary = {
            "source_manifest_sha256": expected,
            "artifacts": {
                file.name: {"sha256": file_digest(file), "bytes": file.stat().st_size}
                for file in sorted(artifacts.iterdir())
            },
        }
        write_json(folder / "staging.json", summary)
        folder.rename(staging)
    return summary


def publish(staging, plan):
    artifacts = staging / "artifacts"
    expected_names = PUBLIC_FILES | {DETACHED_PREDICTIONS}
    if (
        {p.name for p in artifacts.iterdir()} != expected_names
        or set(plan["artifacts"]) != expected_names
        or sum(item["bytes"] for item in plan["artifacts"].values()) > MAX_UPLOAD_BYTES
        or any(
            file_digest(artifacts / name) != item["sha256"]
            for name, item in plan["artifacts"].items()
        )
    ):
        raise ValueError(
            "Publication packet is outside the verified files or byte limit"
        )
    mlflow.set_tracking_uri(URI)
    client = MlflowClient(tracking_uri=URI)
    experiment = client.get_experiment(EXPERIMENT)
    if (experiment.name, experiment.lifecycle_stage, experiment.artifact_location) != (
        "MammaPrint",
        "active",
        "mlflow-artifacts:/3",
    ):
        raise ValueError(
            "The experiment is not the verified existing MammaPrint destination"
        )
    digest = plan["source_manifest_sha256"]
    matches = client.search_runs(
        [EXPERIMENT], f"tags.`e503_source_manifest_sha256` = '{digest}'", max_results=2
    )
    if len(matches) > 1:
        raise ValueError("Multiple MLflow runs already claim this frozen model")
    run = (
        matches[0]
        if matches
        else client.create_run(
            EXPERIMENT,
            run_name=NAME,
            tags={
                "e503_source_manifest_sha256": digest,
                "prediction_privacy": "dissociated_random_tokens_no_labels_or_slide_ids",
                "scope": "train_oof_and_reused_archive",
            },
        )
    )
    run_id = run.info.run_id
    if run.info.artifact_uri != f"mlflow-artifacts:/3/{run_id}/artifacts":
        raise ValueError("The run resolved to an unexpected artifact location")
    write_json(
        staging / "remote-run.json", {"run_id": run_id, "experiment_id": EXPERIMENT}
    )
    remote = {entry.path for entry in client.list_artifacts(run_id)}
    if remote - expected_names:
        raise ValueError("Unexpected files already exist under the candidate run")
    for name in sorted(expected_names - remote):
        client.log_artifact(run_id, str(artifacts / name))
    remote_hashes = {}
    with TemporaryDirectory(prefix=".verify-", dir=staging) as temp:
        for name, item in plan["artifacts"].items():
            path = Path(client.download_artifacts(run_id, name, dst_path=temp))
            actual = file_digest(path)
            if actual != item["sha256"] or path.stat().st_size != item["bytes"]:
                raise ValueError(
                    "The MLflow artifact did not reproduce the local upload bytes"
                )
            remote_hashes[name] = actual
    if run.info.status != "FINISHED":
        for key, value in {
            "encoder": "h_optimus_1",
            "level": "L1",
            "mask": "CM5",
            "alpha": "1",
            "train_slides": "1428",
        }.items():
            client.log_param(run_id, key, value)
        with (artifacts / "metrics.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                for response in (
                    "auroc",
                    "index_mae",
                    "wrong_signs",
                    "strong_false_highs",
                ):
                    client.log_metric(
                        run_id, f"{row['scope']}_{response}", float(row[response])
                    )
        client.set_terminated(run_id, status="FINISHED")
    if client.get_run(run_id).info.status != "FINISHED":
        raise ValueError("The verified MLflow run did not finish")
    result = {
        "run_id": run_id,
        "status": "FINISHED",
        "url": f"{URI}/#/experiments/3/runs/{run_id}",
        "verified_artifacts": remote_hashes,
    }
    write_json(staging / "publication.json", result)
    print(json.dumps(result, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--staging", required=True, type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    result = stage(args.freeze, args.manifest_sha256, args.staging)
    if args.publish:
        publish(args.staging, result)
    else:
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
