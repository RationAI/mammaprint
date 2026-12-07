"""Verify and merge all successful detector shard summaries for one held split."""

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from mlflow import MlflowClient

from scripts.preprocessing import render_mitosis_heldout as plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=plan.COUNTS, required=True)
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="MLflow run IDs in shard index order.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    shards = len(args.runs)
    if (
        shards not in (1, plan.SHARDS)
        or len(set(args.runs)) != shards
        or any(not re.fullmatch(r"[a-f0-9]{32}", run) for run in args.runs)
    ):
        parser.error("Expected one split run or eight distinct shard run IDs.")
    client = MlflowClient()
    worker_sha = hashlib.sha256(plan.WORKER.read_bytes()).hexdigest()
    tables = []
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        path = client.download_artifacts(
            plan.SELECTION_RUN, "selection/manifest.json", str(root)
        )
        selection = json.loads(Path(path).read_bytes())
        roster = sorted(
            slide["slide_id"]
            for slide in selection["slides"]
            if slide["split"] == args.split and slide["tile_count"] > 0
        )
        if (
            selection["digest"] != plan.SELECTION_SHA
            or len(roster) != plan.COUNTS[args.split]
            or len(set(roster)) != len(roster)
        ):
            raise ValueError("Detector split differs from the frozen selection")
        for shard, run_id in enumerate(args.runs):
            run = client.get_run(run_id)
            expected = {
                "workflow": "mitosis-fcos-heldout-detection",
                "detector_split": args.split,
                "worker_sha256": worker_sha,
                "selection_run_id": plan.SELECTION_RUN,
                "selection_digest": plan.SELECTION_SHA,
                "shard": f"{shard}/{shards}",
                "smoke": "false",
                "failed_slides": "0",
            }
            if (
                run.info.experiment_id != "3"
                or run.info.status != "FINISHED"
                or any(
                    run.data.tags.get(key) != value for key, value in expected.items()
                )
            ):
                raise ValueError(
                    f"Run {run_id} does not match the successful shard {shard}"
                )
            destination = root / str(shard)
            destination.mkdir()
            summary = pq.read_table(
                client.download_artifacts(run_id, "summary.parquet", str(destination))
            )
            if sorted(summary["slide_id"].to_pylist()) != roster[shard::shards] or set(
                summary["split"].to_pylist()
            ) != {args.split}:
                raise ValueError(
                    f"Summary has incorrect slide coverage for shard {shard}"
                )
            density = summary["density_per_mm2"]
            if (
                density.null_count
                or not pc.all(pc.is_finite(density)).as_py()
                or pc.min(density).as_py() < 0
            ):
                raise ValueError(f"Summary has invalid density for shard {shard}")
            tables.append(summary)
    merged = pa.concat_tables(tables).sort_by([("slide_id", "ascending")])
    with args.output.open("xb") as stream:
        pq.write_table(merged, stream)


if __name__ == "__main__":
    main()
