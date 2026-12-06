"""Freeze broad L3 context as references into the existing tissue embedding bags."""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import (
    _list_files,
    _local_dir,
    _staged_file,
    file_digest,
    write_json,
)
from scripts.ml.screen_l3_context import (
    RADIUS,
    SPLITS,
    STRIDE,
    context_tiles,
    load_coordinates,
)


SCORE_URI = (
    "mlflow-artifacts:/3/c935b95981834081b7b9aeb2858e9b02/artifacts/"
    "mou_3_224_all_masks_threshold_scan"
)
MASK_SCORES = (
    "tissue_overlap",
    "blur_overlap",
    "folding_overlap",
    "residual_overlap",
    "epithelium_overlap",
    "cancer_overlap",
)
COUNTS = ("cm5_tiles", "tissue_tiles", "context_tiles")
FEATURE_COLUMNS = (
    "slide_id",
    "split",
    "record_num",
    "label",
    "recorded_index",
    *COUNTS,
    "cm5_mean",
    "context_mean",
)
TILE_SCHEMA = pa.schema(
    [("slide_id", pa.string()), ("split", pa.string())]
    + [(column, pa.int64()) for column in ("tissue_row", "x", "y")]
    + [(column, pa.float64()) for column in ("distance_to_cm5_l3", *MASK_SCORES)]
)


@dataclass(frozen=True)
class Archive:
    uri: str
    directory: Path | None
    files: dict

    @classmethod
    def open(cls, uri: str):
        directory = _local_dir(uri)
        return cls(uri, directory, _list_files(uri, directory))

    def coordinates(self, slide_id, scratch, range_endpoint, http):
        info = self.files[slide_id]
        name, size = info["name"], info["bytes"]
        if self.directory is not None or not range_endpoint:
            with _staged_file(self.uri, self.directory, name, size, scratch) as source:
                table = pq.ParquetFile(source).read(
                    columns=["x", "y"], use_threads=False
                )
        else:
            prefix = "mlflow-artifacts:/"
            if not self.uri.startswith(prefix) or not size:
                raise ValueError(
                    f"Range reads require a sized MLflow artifact: {self.uri}"
                )
            path = f"/secure_mlflow/{self.uri.removeprefix(prefix)}/{name}"
            url = f"{range_endpoint}?{urlencode({'path': path})}"
            for attempt in range(3):
                try:
                    with http.open(url, "rb", size=size, cache_type="none") as source:
                        table = pq.ParquetFile(source, pre_buffer=True).read(
                            columns=["x", "y"], use_threads=False
                        )
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    sleep(2**attempt)
        return load_coordinates(table, name)


def load_score_table(uri: str, roster: set[str], scratch: Path):
    directory = _local_dir(uri)
    digests = {}
    geometry = {
        "level": 3,
        "tile_extent_x": 224,
        "tile_extent_y": 224,
        "stride_x": STRIDE,
        "stride_y": STRIDE,
    }
    with _staged_file(uri, directory, "slides.parquet", None, scratch) as source:
        slides = pd.read_parquet(source, columns=["id", "path", *geometry])
        digests["slides.parquet"] = file_digest(source)
    slides["stem"] = slides.path.map(lambda path: Path(path).stem)
    slides = slides[slides.stem.isin(roster)]
    if (
        slides.id.isna().any()
        or slides.id.duplicated().any()
        or slides.stem.duplicated().any()
    ):
        raise ValueError(
            "The score artifact has missing or duplicate slide identifiers"
        )
    if any(not slides[key].eq(expected).all() for key, expected in geometry.items()):
        raise ValueError("The score artifact uses different L3 geometry")
    id_by_stem = slides.set_index("stem")["id"].to_dict()
    with _staged_file(uri, directory, "tiles.parquet", None, scratch) as source:
        columns = pq.ParquetFile(source).schema_arrow.names
        present = [column for column in MASK_SCORES if column in columns]
        scores = pd.read_parquet(
            source,
            columns=["slide_id", "x", "y", *present],
            filters=[("slide_id", "in", list(id_by_stem.values()))],
        )
        digests["tiles.parquet"] = file_digest(source)
    for column in present:
        values = scores[column].dropna()
        if not values.between(-1e-8, 1 + 1e-8).all():
            raise ValueError(f"The score artifact has out-of-range values in {column}")
    return (
        scores,
        scores.groupby("slide_id", sort=False).indices,
        id_by_stem,
        present,
        digests,
    )


def load_cohort(
    run_dir: Path,
    *,
    inputs_path: Path | None = None,
    features_file: str = "features.parquet",
):
    inputs = json.loads((inputs_path or run_dir / "inputs.json").read_text())
    features = pq.read_table(run_dir / features_file, columns=list(FEATURE_COLUMNS))
    roster = features.select(FEATURE_COLUMNS[:8]).to_pandas()
    counts = roster.split.value_counts().to_dict()
    if (
        set(counts) != set(SPLITS)
        or counts != inputs["reference_slide_counts"]
        or inputs["context_radius_l3"] != RADIUS
        or roster.isna().any().any()
        or roster.slide_id.duplicated().any()
        or not roster.label.isin([0, 1]).all()
        or not np.isfinite(roster.recorded_index).all()
        or not roster.label.eq(roster.recorded_index.ge(0)).all()
        or (roster.groupby("record_num").split.nunique() != 1).any()
    ):
        raise ValueError("Invalid or changed frozen L3 cohort")
    training = roster[roster.split.eq("train")].set_index("slide_id")["record_num"]
    folds = pd.read_csv(run_dir / "training_folds.csv", dtype={"record_num": str})
    if (
        folds.isna().any().any()
        or set(folds.columns) != {"slide_id", "record_num", "fold"}
        or not folds.slide_id.is_unique
        or set(folds.slide_id) != set(training.index)
        or not folds.set_index("slide_id")
        .loc[training.index, "record_num"]
        .equals(training)
        or set(folds.fold) != set(range(5))
        or (folds.groupby("record_num").fold.nunique() != 1).any()
    ):
        raise ValueError("Invalid frozen training fold assignments")
    return inputs, features, roster


def build(run_dir, score_uri, output, scratch, workers, range_endpoint):
    if output.exists():
        raise FileExistsError(output)
    scratch.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs, features, roster = load_cohort(run_dir)
    archives = {}
    for split in SPLITS:
        expected = set(roster.loc[roster.split.eq(split), "slide_id"])
        for variant in ("cm5", "tissue"):
            uri = inputs["sources"][split][variant]
            if _local_dir(uri) is None and not uri.endswith(f"/embeddings_{split}"):
                raise ValueError(f"Expected a {split}-only embedding archive")
            archive = Archive.open(uri)
            if expected - archive.files.keys():
                raise ValueError(f"Missing frozen roster slides in {split}/{variant}")
            archives[split, variant] = archive

    http = None
    if range_endpoint:
        import fsspec

        http = fsspec.filesystem("https", client_kwargs={"trust_env": True})
    scores, groups, ids, present, score_digests = load_score_table(
        score_uri, set(roster.slide_id), scratch
    )
    counters = {
        split: {
            "slides": 0,
            "slides_without_context": 0,
            "context_tiles": 0,
            "matched_score_coordinates": 0,
            "available_by_score": dict.fromkeys(MASK_SCORES, 0),
        }
        for split in SPLITS
    }

    def select(row):
        core, tissue = (
            archives[row.split, variant].coordinates(
                row.slide_id, scratch, range_endpoint, http
            )
            for variant in ("cm5", "tissue")
        )
        selected, distances = context_tiles(core, tissue)
        if (len(core), len(tissue), len(selected)) != (
            row.cm5_tiles,
            row.tissue_tiles,
            row.context_tiles,
        ):
            raise ValueError(
                f"Context counts disagree with the frozen cache for {row.slide_id}"
            )
        return row, selected, tissue[selected], distances[selected]

    with TemporaryDirectory(prefix=".l3-broad-context-", dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir(mode=0o700)
        with (
            ThreadPoolExecutor(max_workers=workers) as pool,
            pq.ParquetWriter(
                stage / "context_tiles.parquet", TILE_SCHEMA, compression="zstd"
            ) as writer,
        ):
            for i, (row, selected, xy, distances) in enumerate(
                pool.map(select, roster.itertuples(index=False)), start=1
            ):
                stats = counters[row.split]
                stats["slides"] += 1
                stats["slides_without_context"] += int(not len(selected))
                stats["context_tiles"] += len(selected)
                if len(selected):
                    index = pd.MultiIndex.from_arrays(xy.T, names=["x", "y"])
                    lookup = scores.iloc[
                        groups.get(ids.get(row.slide_id), [])
                    ].set_index(["x", "y"])
                    if lookup.index.has_duplicates:
                        raise ValueError(
                            f"Duplicate scored coordinates for {row.slide_id}"
                        )
                    matched = lookup.reindex(index)
                    stats["matched_score_coordinates"] += int(
                        index.isin(lookup.index).sum()
                    )
                    values = {
                        "slide_id": [row.slide_id] * len(selected),
                        "split": [row.split] * len(selected),
                        "tissue_row": selected,
                        "x": xy[:, 0],
                        "y": xy[:, 1],
                        "distance_to_cm5_l3": distances,
                    }
                    for column in MASK_SCORES:
                        column_values = (
                            pa.array(matched[column], type=pa.float64())
                            if column in present
                            else pa.nulls(len(selected), type=pa.float64())
                        )
                        stats["available_by_score"][column] += (
                            len(selected) - column_values.null_count
                        )
                        values[column] = column_values
                    writer.write_table(pa.Table.from_pydict(values, schema=TILE_SCHEMA))
                if i % 100 == 0 or i == len(roster):
                    print(f"Verified {i}/{len(roster)} embedding pairs", flush=True)
        pq.write_table(features, stage / "slide_features.parquet", compression="zstd")
        shutil.copyfile(run_dir / "training_folds.csv", stage / "training_folds.csv")
        write_json(stage / "score_coverage.json", counters)
        write_json(
            stage / "manifest.json",
            {
                "schema_version": 1,
                "context_rule": {
                    "minimum_exclusive_l3": 0,
                    "maximum_inclusive_l3": RADIUS,
                },
                "stride_l3": STRIDE,
                "additional_mask_filter": None,
                "embedding_sources": inputs["sources"],
                "embedding_reference": "tissue_row is zero-based in the tissue bag identified by split and slide_id",
                "mask_score_uri": score_uri,
                "mask_score_sha256": score_digests,
                "frozen_input_sha256": {
                    name: file_digest(run_dir / name)
                    for name in (
                        "inputs.json",
                        "features.parquet",
                        "training_folds.csv",
                    )
                },
                "outputs_sha256": {
                    file.name: file_digest(file) for file in sorted(stage.iterdir())
                },
            },
        )
        stage.rename(output)
    print(json.dumps(counters, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--score-uri", default=SCORE_URI)
    parser.add_argument(
        "--range-endpoint", help="Optional xOpat /api/raw URL for coordinate-only reads"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    build(
        args.run_dir,
        args.score_uri,
        args.output,
        args.scratch,
        args.workers,
        args.range_endpoint,
    )


if __name__ == "__main__":
    main()
