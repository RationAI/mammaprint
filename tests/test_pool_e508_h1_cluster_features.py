import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml import e147_cluster_feature_contract as contract
from scripts.ml import pool_e508_h1_cluster_features as worker


def parquet(path, vectors, *, shift=0):
    n = len(vectors)
    pq.write_table(
        pa.table(
            {
                "x": np.arange(n, dtype=np.int64) * 224
                + np.r_[shift, np.zeros(n - 1, dtype=np.int64)],
                "y": np.zeros(n, dtype=np.int64),
                "embedding": pa.FixedSizeListArray.from_arrays(
                    pa.array(vectors.ravel()), worker.WIDTH
                ),
            }
        ),
        path,
    )


def test_cache_pins_source_excludes_families_and_releases_raw(tmp_path, monkeypatch):
    archive = tmp_path / "source"
    scratch = tmp_path / "scratch"
    archive.mkdir()
    scratch.mkdir()
    rng = np.random.default_rng(20261206)
    ids = np.asarray([f"synthetic_{i:02}" for i in range(10)])
    families = np.asarray([f"family_{i:02}" for i in range(10)])
    families[2] = families[0]
    folds = np.repeat(np.arange(1, 6), 2)
    means = []
    inventory = {}
    for slide in ids:
        path = archive / f"{slide}.parquet"
        vectors = rng.normal(size=(10, worker.WIDTH)).astype(np.float32)
        parquet(path, vectors)
        means.append(vectors.mean(axis=0, dtype=np.float64).astype(np.float32))
        inventory[slide] = {"name": path.name, "bytes": path.stat().st_size}
    data = contract.Training(
        ids, families, folds, np.stack(means), np.repeat(10, len(ids))
    )
    expected_sizes = [source["bytes"] for source in inventory.values()]
    pins = {
        "reference_roster": {},
        "pool_manifest": {},
        "pool": {"sha256": "synthetic"},
        "archive": {
            "uri": str(archive),
            "inventory_sha256": digest(inventory),
            "compressed_listed_bytes": sum(expected_sizes),
            "largest_listed_file": max(expected_sizes),
            "exact_roster_matches": len(ids),
        },
    }
    pins["partition"] = worker.partition_contents(data, pins)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(pins))
    monkeypatch.setattr(worker, "load_training", lambda cfg: data)
    output = tmp_path / "ready"
    receipt = worker.run(config, output, scratch)
    result = json.loads((output / "manifest.json").read_bytes())
    assert receipt == file_digest(output / "manifest.json")
    assert result["assay_fit_run"] is False
    assert len(result["dictionaries"]) == 15
    assert not list(scratch.iterdir())
    assert (
        file_digest(output / "training-stage-manifest.json")
        == result["source_stage_manifest_sha256"]
    )
    assert result["dictionaries"]["o1"]["fit_families"] == 7
    with np.load(output / "o1.npz", allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["mean"], data.mean)
        np.testing.assert_allclose(cache["occupancy"].sum(axis=1), 1.0, atol=1e-14)
    with pytest.raises(ValueError, match="destination already exists"):
        worker.run(config, output, scratch)


def test_rejects_bad_native_geometry_and_mean(tmp_path):
    vectors = np.ones((3, worker.WIDTH), dtype=np.float32)
    path = tmp_path / "bag.parquet"
    parquet(path, vectors, shift=1)
    receipt = {"sha256": file_digest(path), "count": 3}
    with pytest.raises(ValueError, match="Off-grid"):
        worker.read_bag(path, receipt, vectors[0])
    parquet(path, vectors)
    receipt["sha256"] = file_digest(path)
    with pytest.raises(ValueError, match="pooled mean"):
        worker.read_bag(path, receipt, vectors[0] + 1)
