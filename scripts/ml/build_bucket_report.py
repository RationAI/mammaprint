# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas>=2.2,<4", "pyarrow>=17", "PyYAML>=6", "mlflow-skinny>=2.17,<4"]
# ///
"""Build an offline prediction bucket report. See bucket_report/README.md."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


if __package__:
    from scripts.ml.bucket_report.builder import build_report
else:
    from bucket_report.builder import build_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input-dir",
        type=Path,
        help="Directory with slides.parquet and optional manifest.json",
    )
    source.add_argument("--run-id", help="Explanation run ID, not the training run")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    parser.add_argument(
        "--artifact-path",
        default="explanations",
        help="MLflow directory containing slides.parquet and manifest.json",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "configs/reports/regression_buckets.yaml",
    )
    parser.add_argument(
        "--selected-cases", type=Path, help="Optional JSON array of {slide_id, note}"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace generated files in an existing output directory",
    )
    args = parser.parse_args(argv)
    try:
        if args.run_id:
            if not args.tracking_uri:
                raise ValueError(
                    "--run-id requires --tracking-uri or MLFLOW_TRACKING_URI"
                )
            parts = args.artifact_path.split("/")
            if not args.artifact_path or any(part in ("", ".", "..") for part in parts):
                raise ValueError(
                    "--artifact-path must be a relative MLflow artifact directory"
                )
            from mlflow import MlflowClient

            client = MlflowClient(tracking_uri=args.tracking_uri)
            run = client.get_run(args.run_id)
            with tempfile.TemporaryDirectory(prefix="bucket-report-") as temporary:
                files = {
                    name: Path(
                        client.download_artifacts(
                            run.info.run_id, f"{args.artifact_path}/{name}", temporary
                        )
                    )
                    for name in ("slides.parquet", "manifest.json")
                }
                result = build_report(
                    files["slides.parquet"].parent,
                    args.config,
                    args.output,
                    selected_path=args.selected_cases,
                    force=args.force,
                    expected_run_id=run.info.run_id,
                    expected_experiment_id=str(run.info.experiment_id),
                )
        else:
            result = build_report(
                args.input_dir,
                args.config,
                args.output,
                selected_path=args.selected_cases,
                force=args.force,
            )
    except (ValueError, OSError, KeyError, ImportError) as error:
        parser.exit(2, f"Bucket report failed: {error}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
