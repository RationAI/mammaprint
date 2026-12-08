"""Re-embed a complete frozen L1 sample with Optimus in a separate MLflow run."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from preprocessing.embedding_selection import selection_digest
from preprocessing.resolution_embeddings import load_selection_manifest
from preprocessing.tile_encoders import ENCODERS


if TYPE_CHECKING:
    from mlflow import MlflowClient


WORKFLOW = "l1-optimus-reembedding"
SOURCE_WORKFLOWS = {
    "cancer_mask_5": "l1-virchow2-embedding",
    "tissue_only": "l1-prepare-tissue-selection",
}


def validate_selection(
    path: Path, dataset: str, expected_digest: str
) -> dict[str, Any]:
    """Check the full sample and every frozen tile table before creating a run."""
    manifest = load_selection_manifest(path)
    slides = manifest["slides"]
    ids = [slide["slide_id"] for slide in slides]
    if (
        manifest["digest"] != expected_digest
        or manifest["level"] != 1
        or manifest["shards"] != 1
        or (manifest["cap"], manifest["seed"]) != (3000, 42)
        or not slides
        or len(ids) != len(set(ids))
        or any(manifest["score_missing"].values())
    ):
        raise ValueError("Expected the pinned, fully scored, single-shard L1 sample")
    if dataset == "tissue_only":
        if (
            manifest.get("selection_kind") != "full_tissue"
            or "cancer_overlap" in manifest["source_gates"]
        ):
            raise ValueError("Tissue-only requires the full tissue selection")
    elif dataset == "cancer_mask_5":
        if (
            manifest.get("selection_kind") is not None
            or manifest["source_gates"].get("cancer_overlap") != 0.5
        ):
            raise ValueError("Cancer requires the original cancer > 0.5 selection")
    else:
        raise ValueError(f"Unknown source dataset {dataset!r}")
    for slide in slides:
        stem = slide["slide_id"]
        if (
            stem in ("", ".", "..")
            or Path(stem).name != stem
            or slide["split"] not in {"train", "val", "test"}
            or slide["shard"] != 0
            or not 0 <= slide["tile_count"] <= 3000
            or slide.get("full_tile_count", slide["tile_count"]) != slide["tile_count"]
            or (slide["tile_extent_x"], slide["tile_extent_y"]) != (224, 224)
        ):
            raise ValueError(f"Invalid full-sample identity or geometry for {stem}")
        table = pq.read_table(path.parent / "tiles" / f"{stem}.parquet")
        if (
            len(table) != slide["tile_count"]
            or selection_digest(table) != slide["selection_digest"]
        ):
            raise ValueError(f"Frozen tile rows changed for {stem}")
    return manifest


def _source(
    client: MlflowClient, args: argparse.Namespace, experiment_id: str
) -> tuple[Path, Path, dict[str, Any]]:
    source = client.get_run(args.selection_run_id)
    if (
        source.info.status != "FINISHED"
        or source.info.lifecycle_stage != "active"
        or source.info.experiment_id != experiment_id
        or source.data.tags.get("workflow") != SOURCE_WORKFLOWS[args.dataset]
    ):
        raise ValueError("Source must be the completed dataset's frozen-selection run")
    destination = args.work_dir / "source"
    destination.mkdir(parents=True)
    published = Path(
        client.download_artifacts(
            args.selection_run_id, "selection/manifest.json", str(destination)
        )
    )
    if load_selection_manifest(published)["digest"] != args.selection_digest:
        raise ValueError("Published source selection differs from the pinned digest")
    archive = Path(
        client.download_artifacts(
            args.selection_run_id, "selection/frozen.tar.gz", str(destination)
        )
    )
    extracted = args.work_dir / "input"
    extracted.mkdir()
    with tarfile.open(archive, "r:gz") as contents:
        contents.extractall(extracted, filter="data")
    path = extracted / "selection" / "manifest.json"
    manifest = validate_selection(path, args.dataset, args.selection_digest)
    return path, archive, manifest


def run(client: MlflowClient, args: argparse.Namespace) -> int:
    experiment = client.get_experiment_by_name("MammaPrint")
    if experiment is None:
        raise ValueError("MammaPrint MLflow experiment does not exist")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    manifest, archive, selection = _source(client, args, experiment.experiment_id)
    tags = {
        "workflow": WORKFLOW,
        "encoder": args.encoder,
        "encoder_revision": args.encoder_revision,
        "selection_run_id": args.selection_run_id,
        "selection_digest": args.selection_digest,
        "dataset": args.dataset,
        "runtime_id": args.runtime_id,
    }
    counts = {
        split: sum(
            slide["tile_count"]
            for slide in selection["slides"]
            if slide["split"] == split
        )
        for split in ("train", "val", "test")
    }
    print(
        json.dumps({**tags, "tiles": sum(counts.values()), "by_split": counts}),
        flush=True,
    )
    if args.dry_run:
        return 0
    if args.run_id:
        result = client.get_run(args.run_id)
        if (
            result.info.experiment_id != experiment.experiment_id
            or result.info.lifecycle_stage != "active"
            or any(result.data.tags.get(key) != value for key, value in tags.items())
        ):
            raise ValueError(
                "Resume run belongs to a different encoder, input or runtime"
            )
    else:
        result = client.create_run(
            experiment.experiment_id,
            run_name=f"L1 {args.dataset} {args.encoder}",
            tags=tags,
        )
    run_id = result.info.run_id
    print(f"MLflow run {run_id}: {result.info.artifact_uri}", flush=True)
    try:
        existing = {item.path for item in client.list_artifacts(run_id, "selection")}
        for source in (manifest, archive):
            if f"selection/{source.name}" not in existing:
                client.log_artifact(run_id, str(source), artifact_path="selection")
        command = [
            sys.executable,
            "-m",
            "preprocessing.resolution_embeddings",
            "--manifest",
            str(manifest),
            "--output",
            str(args.work_dir / "embed"),
            "--mlflow-run-id",
            run_id,
            "--shard",
            "0",
            "--encoder",
            args.encoder,
            "--encoder-revision",
            args.encoder_revision,
            "--runtime-id",
            args.runtime_id,
            "--batch-size",
            str(args.batch_size),
            "--workers",
            str(args.workers),
        ]
        status = subprocess.run(command, check=False).returncode
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED" if status == 0 else "FAILED")
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(SOURCE_WORKFLOWS), required=True)
    parser.add_argument("--selection-run-id", required=True)
    parser.add_argument("--selection-digest", required=True)
    parser.add_argument(
        "--encoder",
        choices=tuple(name for name in ENCODERS if name != "virchow2"),
        required=True,
    )
    parser.add_argument("--encoder-revision", required=True)
    parser.add_argument("--runtime-id", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--run-id", help="Resume only the same encoder, input and runtime"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read and validate the source without creating an MLflow run",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[a-fA-F0-9]{40}", args.encoder_revision) or not re.fullmatch(
        r"[a-fA-F0-9]{64}", args.selection_digest
    ):
        parser.error(
            "Pin a 40-character model revision and 64-character selection digest"
        )
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Use a positive batch size and nonnegative worker count")
    if args.work_dir.exists() and any(args.work_dir.iterdir()):
        parser.error("--work-dir must be empty; resume from MLflow in fresh scratch")
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        parser.error("Set MLFLOW_TRACKING_URI to the intended experiment destination")
    from mlflow import MlflowClient

    return run(MlflowClient(), args)


if __name__ == "__main__":
    sys.exit(main())
