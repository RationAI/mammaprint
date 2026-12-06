"""Verify stage resume and B-schema publication with fabricated Parquet bags."""

from __future__ import annotations

import json
import shutil
from contextlib import contextmanager

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml import pool_e150_cluster_feature_cache as worker
from scripts.ml.fit_e147_cluster_conditional_ridge import (
    Training,
    check_feature_manifest,
    compile_partitions,
    get_cluster_gram,
    lock_contents,
)
from scripts.ml.pool_e105_l2_conditional_evidence import verified_archives
from scripts.ml.pool_magnification_masks import Archive


@pytest.fixture
def fixture(tmp_path):
    source = tmp_path / "source"
    source.mkdir(mode=0o700)
    rng = np.random.default_rng(150)
    bags = []
    means = []
    names = [f"fabricated-{i:02d}" for i in range(10)]
    for i, name in enumerate(names):
        n = 21 + i
        xy = np.column_stack((np.arange(n) % 8, np.arange(n) // 8)) * 112 + 5
        raw = rng.standard_normal((n, 24), dtype=np.float32)
        permutation = rng.permutation(n)
        arrays = {
            "x": xy[permutation, 0],
            "y": xy[permutation, 1],
            "embedding": pa.FixedSizeListArray.from_arrays(
                pa.array(raw[permutation].ravel()), raw.shape[1]
            ),
        }
        pq.write_table(pa.table(arrays), source / f"{name}.parquet", row_group_size=11)
        means.append(raw.mean(axis=0, dtype=np.float64).astype(np.float32))
        bags.append(n)
    # This file may be listed, but decoding or copying it would fail the fixture.
    (source / "excluded-archive-sentinel.parquet").write_bytes(b"sentinel")
    folds = np.arange(10) % 5 + 1
    family = np.array([f"f{i}" if i != 1 else "f0" for i in range(10)])
    data = Training(
        np.array(names), family, folds, np.stack(means), np.array(bags, dtype=np.int64)
    )
    plan = lock_contents(data, compile_partitions(data))
    roster = {
        s: {"split": "train", "fold": int(f)} for s, f in zip(names, folds, strict=True)
    }
    full = Archive.open(str(source))
    sources = {"train": {"uri": full.uri, "inventory_sha256": digest(full.files)}}
    admitted, receipts = verified_archives(sources, roster)
    identity = worker.stage_identity(plan, "a" * 64, receipts["train"], "b" * 64)
    return (
        data,
        plan,
        roster,
        {
            "sources": sources,
            "archive": admitted["train"],
            "identity": identity,
        },
    )


def test_preflight_resume_and_exact_consumer_cache(tmp_path, fixture, monkeypatch):
    data, plan, roster, witness = fixture
    sources = {"train": witness["sources"]["train"] | {"inventory_sha256": "0" * 64}}
    with pytest.raises(ValueError, match="inventory"):
        verified_archives(sources, roster)
    archive, identity = witness["archive"], witness["identity"]
    original = worker._staged_file
    attempts = []
    stop_once = True

    @contextmanager
    def recorded(uri, folder, name, size, scratch):
        nonlocal stop_once
        attempts.append(name)
        if name == "fabricated-02.parquet" and stop_once:
            stop_once = False
            raise OSError("sensitive source object details")
        with original(uri, folder, name, size, scratch) as path:
            yield path

    monkeypatch.setattr(worker, "_staged_file", recorded)
    stage = tmp_path / "sealed-stage"
    with pytest.raises(RuntimeError, match="training ordinal 2") as exc:
        worker.stage_training(archive, data, identity, stage)
    assert exc.value.__suppress_context__
    assert not stage.exists()
    partial = tmp_path / ".sealed-stage.partial/objects"
    assert {p.name for p in partial.iterdir()} == {"0000", "0001"}
    orphan = partial / ".object-0002-12345678"
    orphan.mkdir(mode=0o700)
    (orphan / "unpublished.parquet").write_bytes(b"partial")
    stage_sha = worker.stage_training(archive, data, identity, stage)
    assert attempts[:4] == [
        "fabricated-00.parquet",
        "fabricated-01.parquet",
        "fabricated-02.parquet",
        "fabricated-02.parquet",
    ]
    assert len(attempts) == 11 and all("excluded" not in name for name in attempts)
    assert not partial.exists()
    assert stage.stat().st_mode & 0o077 == 0
    assert {p.name for p in (stage / "objects").iterdir()} == {
        f"{i:04d}" for i in range(10)
    }
    assert stage_sha == file_digest(stage / "manifest.json")
    assert "fabricated-" not in (stage / "manifest.json").read_text()
    with pytest.raises(ValueError, match="already exists"):
        worker.stage_training(archive, data, identity, stage)

    def unexpected_source(*args, **kwargs):
        raise AssertionError("Pooling a completed mount must never reopen the source")

    monkeypatch.setattr(worker, "_staged_file", unexpected_source)
    first, second = tmp_path / "features-1", tmp_path / "features-2"
    with threadpool_limits(limits=1, user_api="blas"):
        a = worker.pool_training(
            data, plan, "a" * 64, stage, stage_sha, identity, first, 9
        )
        b = worker.pool_training(
            data, plan, "a" * 64, stage, stage_sha, identity, second, 23
        )
    assert a == b
    manifest = check_feature_manifest(first / "manifest.json", a, plan, "a" * 64)
    assert manifest["source_stage_manifest_sha256"] == stage_sha
    assert len(manifest["dictionaries"]) == 15
    with threadpool_limits(limits=1, user_api="blas"):
        for name in plan["dictionary_names"]:
            assert file_digest(first / f"{name}.npz") == file_digest(
                second / f"{name}.npz"
            )
            gram = get_cluster_gram(first, manifest, name, data)
            assert gram.shape == (len(data.slide_ids), len(data.slide_ids))
            assert np.isfinite(gram).all()
    changed = stage / "objects/0001/bag.parquet"
    with changed.open("r+b") as p:
        p.seek(3)
        p.write(b"!")
    failed = tmp_path / "features-invalid"
    with pytest.raises(ValueError, match="Pinned bag bytes changed"):
        worker.pool_training(
            data, plan, "a" * 64, stage, stage_sha, identity, failed, 17
        )
    assert not failed.exists()


def test_stage_rejects_noncanonical_partition_and_symlink(tmp_path, fixture):
    data, _, _, witness = fixture
    stage = tmp_path / "sealed-stage"
    original = worker.stage_training(
        witness["archive"], data, witness["identity"], stage
    )
    path = stage / "manifest.json"
    changed = json.loads(path.read_bytes())
    changed["bags"][0]["fold"] = 4
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Unexpected protected manifest"):
        worker.verified_stage(stage, witness["identity"], original, data)
    with pytest.raises(ValueError, match="Invalid staged training ordinal 0"):
        worker.verified_stage(stage, witness["identity"], file_digest(path), data)
    changed["bags"][0]["fold"] = int(data.folds[0])
    path.write_text(json.dumps(changed))
    target = stage / "objects/0000/bag.parquet"
    target.rename(target.parent / "other-bag.parquet")
    target.symlink_to(target.parent / "other-bag.parquet")
    with pytest.raises(ValueError, match="Invalid staged training ordinal 0"):
        worker.verified_stage(stage, witness["identity"], file_digest(path), data)
    malformed = witness["identity"] | {"partition_lock_sha256": "c" * 64}
    with pytest.raises(ValueError, match="changes the training source or roster"):
        worker.verified_stage(stage, malformed, file_digest(path), data)


def test_staged_download_is_moved_once_without_source_copy(
    tmp_path, fixture, monkeypatch
):
    data, _, _, witness = fixture
    source = witness["archive"]
    admitted = Archive(source.uri, None, source.files)
    copied = []

    @contextmanager
    def fake_download(uri, folder, name, size, scratch):
        assert uri == source.uri and folder is None
        parcel = scratch / name
        shutil.copyfile(source.directory / name, parcel)
        assert parcel.stat().st_size == size
        yield parcel
        assert not parcel.exists()
        copied.append(name)

    monkeypatch.setattr(worker, "_staged_file", fake_download)
    protected = tmp_path / "synthetic-remote-then-staged"
    sha = worker.stage_training(admitted, data, witness["identity"], protected)
    assert len(set(copied)) == len(copied) == 10
    assert sha == file_digest(protected / "manifest.json")
