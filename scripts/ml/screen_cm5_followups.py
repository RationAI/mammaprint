"""Run CM5-only follow-ups from a completed L3 context development cache."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _local_dir,
    _matrix,
    _staged_file,
    file_digest,
    write_json,
)
from scripts.ml.screen_l3_context import WIDTH


@dataclass(frozen=True)
class DevelopmentData:
    x: np.ndarray
    labels: np.ndarray
    index: np.ndarray
    ids: np.ndarray
    records: np.ndarray
    train: np.ndarray
    val: np.ndarray
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    frozen_p: np.ndarray


def _reference_probabilities(
    path: Path,
    expected_sha: str,
    slide_ids: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    if file_digest(path) != expected_sha:
        raise ValueError("The archived frozen predictions failed their checksum")
    frame = pd.read_parquet(
        path, columns=["slide_id", "label", "target", "original_raw"]
    )
    if (
        not frame.slide_id.is_unique
        or set(frame.slide_id) != set(slide_ids)
        or not frame.target.eq("luminal_a_probability").all()
    ):
        raise ValueError("The archived predictions and frozen validation roster differ")
    aligned = frame.set_index("slide_id").loc[slide_ids]
    logits = aligned.original_raw.to_numpy(dtype=float)
    if not np.array_equal(aligned.label, labels) or not np.isfinite(logits).all():
        raise ValueError("The archived validation predictions or labels are invalid")
    return expit(logits)


def load_development(
    run_dir: Path, scratch: Path, reference_file: Path | None = None
) -> DevelopmentData:
    inputs = json.loads((run_dir / "inputs.json").read_text())
    columns = ["slide_id", "split", "record_num", "label", "recorded_index", "cm5_mean"]
    table = pq.read_table(run_dir / "features.parquet", columns=columns)
    x = _matrix(table["cm5_mean"].combine_chunks(), WIDTH)
    rows = table.drop(["cm5_mean"]).to_pandas()
    ids = rows.slide_id.to_numpy(dtype=str)
    records = rows.record_num.to_numpy(dtype=str)
    labels = rows.label.to_numpy()
    index = rows.recorded_index.to_numpy(dtype=float)
    train, val = (np.flatnonzero(rows.split.eq(split)) for split in ("train", "val"))
    counts = {"train": len(train), "val": len(val)}
    if (
        rows.isna().any().any()
        or not rows.slide_id.is_unique
        or not np.isin(labels, (0, 1)).all()
        or not np.isfinite(index).all()
        or not np.array_equal(labels, index >= 0)
        or not (np.char.str_len(np.char.strip(records)) > 0).all()
        or not (np.char.str_len(np.char.strip(ids)) > 0).all()
        or len(train) + len(val) != len(rows)
        or counts != inputs["reference_slide_counts"]
        or set(records[train]) & set(records[val])
    ):
        raise ValueError("Invalid, incomplete, or overlapping development cache rows")
    labels = labels.astype(np.int64)
    if any(len(np.unique(labels[i])) != 2 for i in (train, val)):
        raise ValueError("Training and validation both require two classes")

    ledger = pd.read_csv(
        run_dir / "training_folds.csv", dtype={"slide_id": str, "record_num": str}
    )
    if (
        set(ledger.columns) != {"slide_id", "record_num", "fold"}
        or ledger.isna().any().any()
        or not ledger.slide_id.is_unique
        or set(ledger.slide_id) != set(ids[train])
        or set(ledger.fold) != set(range(5))
        or (ledger.groupby("record_num").fold.nunique() != 1).any()
    ):
        raise ValueError("Invalid or incomplete saved record-grouped training folds")
    aligned = ledger.set_index("slide_id").loc[ids[train]]
    if not np.array_equal(aligned.record_num, records[train]):
        raise ValueError("Saved training records differ from the cache")
    assignments = aligned.fold.to_numpy(dtype=int)
    folds = tuple((train[assignments != k], train[assignments == k]) for k in range(5))
    if any(len(np.unique(labels[part])) != 2 for fold in folds for part in fold):
        raise ValueError("A saved training fold has an empty class")

    name = "slide_outputs.parquet"
    expected_sha = inputs["reference_sha256"][name]
    if reference_file is None:
        uri = inputs["reference_uri"]
        with _staged_file(uri, _local_dir(uri), name, None, scratch) as path:
            frozen_p = _reference_probabilities(
                path, expected_sha, ids[val], labels[val]
            )
    else:
        frozen_p = _reference_probabilities(
            reference_file, expected_sha, ids[val], labels[val]
        )
    return DevelopmentData(x, labels, index, ids, records, train, val, folds, frozen_p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--reference-file", type=Path)
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=("regularization", "ridge", "joint"),
        default=("regularization", "ridge"),
    )
    args = parser.parse_args()
    if len(args.steps) != len(set(args.steps)):
        parser.error("Steps must be distinct")
    data = load_development(args.run_dir, args.scratch, args.reference_file)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "source": str(args.run_dir),
            "feature_columns": ["cm5_mean"],
            "files_sha256": {
                name: file_digest(args.run_dir / name)
                for name in ("features.parquet", "training_folds.csv", "inputs.json")
            },
            "train_slides": len(data.train),
            "validation_slides": len(data.val),
            "steps": list(args.steps),
        },
    )
    print(
        f"Verified cache and archived reference for {len(data.train)} train and {len(data.val)} validation slides",
        flush=True,
    )
    with threadpool_limits(2):
        for step in args.steps:
            print(f"Starting {step}", flush=True)
            if step == "regularization":
                from scripts.ml.cm5_regularization import run_regularization

                run_regularization(data, args.output / step)
            elif step == "ridge":
                from scripts.ml.cm5_objective import run_ridge

                run_ridge(data, args.output / step)
            else:
                from scripts.ml.cm5_objective import run_joint

                run_joint(data, args.output / step)
            print(f"Completed {step}", flush=True)


if __name__ == "__main__":
    main()
