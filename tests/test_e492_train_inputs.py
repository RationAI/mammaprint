import csv
import hashlib
import json
import sys

import numpy as np
import pytest

from scripts.ml import assemble_e492_train_inputs as binder


def distributed_runs(total, runs):
    base, extra = divmod(total, runs)
    return [base + (i < extra) for i in range(runs)]


def synthetic_splits():
    # Match the production size, prefix contamination, and 522 transitions.
    prefix_train = distributed_runs(1178, 215)
    prefix_val = distributed_runs(250, 214)
    suffix_train = distributed_runs(250, 47)
    suffix_val = distributed_runs(54, 47)
    pieces = []
    for train, val in zip(prefix_train[:-1], prefix_val, strict=True):
        pieces.extend(["train"] * train + ["val"] * val)
    pieces.extend(["train"] * prefix_train[-1])
    for val, train in zip(suffix_val, suffix_train, strict=True):
        pieces.extend(["val"] * val + ["train"] * train)
    return np.array(pieces)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def l1_source(tmp_path, monkeypatch):
    splits = synthetic_splits()
    assert len(splits) == binder.DEVELOPMENT
    assert np.count_nonzero(splits[1:] != splits[:-1]) == 522
    assert np.count_nonzero(splits[: binder.TRAIN] == "val") == 250
    training = np.flatnonzero(splits == "train")
    positions = np.arange(len(splits))
    ids = np.array([f"synthetic_{i:04d}" for i in positions[::-1]])
    records = np.array([f"P2026_{i:05d}" for i in positions])
    true_folds = 1 + positions % 5
    folds = np.where(splits == "train", true_folds, 0)
    counts = np.where(splits == "train", 1 + positions % 3000, -1)
    order = training[np.argsort(ids[training], kind="stable")]
    original = {
        "ids": ids[order],
        "records": records[order],
        "folds": folds[order].astype("<i8"),
    }

    roster = tmp_path / "roster.csv"
    with roster.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["slide_id", "split", "record_num", "fold"])
        writer.writerows(zip(ids, splits, records, folds, strict=True))
    monkeypatch.setattr(binder, "ROSTER_SHA", file_sha(roster))

    arrays = {
        "slide_ids": ids,
        "splits": splits,
        "records": records,
        "folds": folds.astype("<i8"),
        "counts": counts.astype("<i8"),
    }
    for key, width in (("virchow2", 2560), ("h_optimus_1", 1536)):
        # If any archive rows leak into the fit, their NaNs fail the finite check.
        matrix = np.full((len(splits), width), np.nan, dtype="<f4")
        matrix[training] = positions[training, None] + np.arange(width, dtype="<f4")
        arrays[key] = matrix
    pool = tmp_path / "pooled.npz"
    manifest = tmp_path / "manifest.json"
    coordinate_sha = "0" * 64

    def save():
        np.savez(pool, **arrays)
        pool_sha = file_sha(pool)
        receipt = {
            "group": "cm5",
            "coordinate_match": "exact_set",
            "coordinate_set_sha256": coordinate_sha,
            "pooled_sha256": pool_sha,
            "roster_sha256": binder.ROSTER_SHA,
            "split_counts": {
                "train": binder.TRAIN,
                "val": binder.DEVELOPMENT - binder.TRAIN,
            },
            "dimensions": {"virchow2": 2560, "h_optimus_1": 1536},
            "tiles_by_split": {"train": int(counts[training].sum())},
        }
        manifest.write_text(json.dumps(receipt))
        return {
            "e90_cm5_manifest_sha256": file_sha(manifest),
            "e90_cm5_coordinate_set_sha256": coordinate_sha,
            "e90_cm5_pool_sha256": pool_sha,
        }

    return pool, manifest, roster, original, save, arrays, order, training


def test_e90_pool_selects_only_training_runs(l1_source, monkeypatch):
    pool, manifest, roster, original, save, arrays, order, training = l1_source
    spans = {}
    read_member = binder.l1_member

    def record_member(archive, key, runs, *args, **kwargs):
        spans[key] = np.concatenate([np.arange(start, stop) for start, stop in runs])
        return read_member(archive, key, runs, *args, **kwargs)

    monkeypatch.setattr(binder, "l1_member", record_member)
    result = binder.l1_features(pool, manifest, roster, original, save())
    for key in ("slide_ids", "splits"):
        np.testing.assert_array_equal(spans[key], np.arange(binder.DEVELOPMENT))
    for key in ("records", "folds", "counts", "virchow2", "h_optimus_1"):
        np.testing.assert_array_equal(spans[key], training)
    np.testing.assert_array_equal(result["l1_virchow2"], arrays["virchow2"][order])
    np.testing.assert_array_equal(result["l1_optimus_1"], arrays["h_optimus_1"][order])


@pytest.mark.parametrize(
    ("field", "stage"),
    [
        ("splits", "l1_train_indices"),
        ("folds", "l1_train_indices"),
        ("virchow2", "l1_features"),
    ],
)
def test_e90_pool_binding_rejects_mismatches(l1_source, field, stage):
    pool, manifest, roster, original, save, arrays, _, training = l1_source
    arrays[field][training[0]] = arrays[field][
        np.flatnonzero(arrays["splits"] == "val")[0]
    ]
    with pytest.raises(binder.BindingError, match=f"^{stage}$"):
        binder.l1_features(pool, manifest, roster, original, save())


def test_e492_cli_failure_logs_only_safe_stage(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "assemble",
            "--roster",
            "private-roster.csv",
            "--mapping",
            "private-mapping.csv",
            "--l2-pool",
            "private-pool.npz",
            "--lock",
            "private-lock.json",
            "--detector-summary",
            "private-summary.parquet",
            "--local-preflight",
        ],
    )

    def fail(_):
        raise ValueError("private source detail that must stay out of logs")

    monkeypatch.setattr(binder, "load_lock", fail)
    assert binder.main() == 2
    output = capsys.readouterr()
    assert not output.out
    assert json.loads(output.err) == {
        "error": "e492_binding_failed",
        "stage": "source_lock",
    }
