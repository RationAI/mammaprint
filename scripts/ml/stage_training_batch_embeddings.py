"""Download and validate one copy of the train and validation bags for a job."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from ml.data.datasets._sources import download_artifacts_with_retries


def stage_split(uri: str, destination: Path) -> dict[str, int | str]:
    if destination.exists():
        raise FileExistsError(destination)
    if not uri.startswith("mlflow-artifacts:/"):
        raise ValueError(f"Expected a pinned MLflow artifact URI, got {uri!r}.")
    source = download_artifacts_with_retries(uri)
    paths = sorted(source.glob("*.parquet"))
    if not paths:
        raise ValueError(f"Found no slide Parquets in {uri!r}.")

    nonempty_slides = 0
    total_bytes = 0
    for path in paths:
        with pq.ParquetFile(path) as parquet:
            if not {"x", "y", "embedding"}.issubset(parquet.schema_arrow.names):
                raise ValueError(f"Missing embedding or coordinate columns in {path}.")
            nonempty_slides += int(parquet.metadata.num_rows > 0)
        total_bytes += path.stat().st_size
    if not nonempty_slides:
        raise ValueError(f"Found only empty slide bags in {uri!r}.")

    # The job sets TMPDIR on the same volume so publishing the cache is a rename.
    source.rename(destination)
    return {
        "uri": uri,
        "directory": str(destination),
        "files": len(paths),
        "nonempty_slides": nonempty_slides,
        "parquet_bytes": total_bytes,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-uri", required=True)
    parser.add_argument("--val-uri", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    for split, uri in (("train", args.train_uri), ("val", args.val_uri)):
        inventory = stage_split(uri, args.output / split)
        print(f"staged_embeddings={json.dumps(inventory)}", flush=True)


if __name__ == "__main__":
    main()
