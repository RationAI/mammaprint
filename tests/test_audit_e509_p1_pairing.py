import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml import audit_e509_p1_pairing as worker
from scripts.ml.pool_magnification_masks import Archive


def write_bag(path, x):
    # This variable-list fixture deliberately has no actual embedding vectors.
    # The protected region audit only reads the coordinate columns.
    pq.write_table(
        pa.table(
            {
                "x": pa.array(x, type=pa.int64()),
                "y": pa.array([0] * len(x), type=pa.int64()),
                "embedding": pa.array([[]] * len(x), type=pa.list_(pa.float32())),
            }
        ),
        path,
    )


def test_absolute_grid_and_context_missing_counts(tmp_path):
    cm5, tissue = tmp_path / "cm5.parquet", tmp_path / "tissue.parquet"
    write_bag(cm5, [0, 448, 1344])
    write_bag(tissue, [0, 112, 1344])
    actual = worker.compare_grids(worker.load_grid(cm5), worker.load_grid(tissue))
    assert actual["paired_tile_coordinates"] == 2
    assert [
        actual["scales"][str(step)]["cm5_regions_without_tissue_context"]
        for step in (4, 8, 12)
    ] == [1, 0, 0]
    write_bag(cm5, [1, 113])
    with pytest.raises(ValueError, match="absolute original L2 grid"):
        worker.load_grid(cm5)


def test_audit_masks_sample_scope_and_rejects_inventory_drift(tmp_path, monkeypatch):
    roster = tmp_path / "roster.csv"
    roster.write_text(
        "slide_id,split,record_num,fold\n"
        + "".join(f"slide{i},train,2026/{i}, {i}\n" for i in worker.FOLDS)
        + "archive,val,2025/33,0\n"
    )
    archive_table, specs = {}, {}
    for label in ("cm5", "tissue"):
        directory = tmp_path / label
        directory.mkdir()
        files = {}
        for i in worker.FOLDS:
            name = f"slide{i}.parquet"
            path = directory / name
            write_bag(path, [0, 112, 448, 1344])
            files[path.stem] = {"name": name, "bytes": path.stat().st_size}
        # This excess inventory object never exists on disk. Opening it would fail.
        files["extra"] = {"name": "extra.parquet", "bytes": 1}
        uri = f"fixture:{label}"
        archive_table[uri] = Archive(uri, directory, files)
        sizes = [item["bytes"] for item in files.values()]
        specs[label] = {
            "uri": uri,
            "inventory_sha256": digest(files),
            "listed_bytes": sum(sizes),
            "largest_listed_file": max(sizes),
        }
    monkeypatch.setattr(worker, "SOURCES", specs)
    monkeypatch.setattr(worker, "TRAIN_ROWS", 5)
    monkeypatch.setattr(worker, "ROSTER_SHA", file_digest(roster))
    monkeypatch.setattr(worker.Archive, "open", lambda uri: archive_table[uri])
    config = {
        "reference_roster": {"path": str(roster), "sha256": file_digest(roster)},
        "sources": specs,
        "paired_slots_sha256": digest([f"slide{i}" for i in worker.FOLDS]),
    }
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    output = tmp_path / "out"
    r = worker.audit(config, output, scratch)
    assert r["all_sampled_regions_have_context"]
    published = output / "manifest.json"
    assert r["manifest_sha256"] == file_digest(published)
    full = published.read_text()
    assert all(f"slide{i}" not in full for i in worker.FOLDS)
    assert [item["fold"] for item in json.loads(full)["pairs"]] == list(worker.FOLDS)
    with pytest.raises(ValueError, match="already exists"):
        worker.audit(config, output, scratch)
    archive_table["fixture:tissue"].files["archive"] = {
        "name": "archive.parquet",
        "bytes": 1,
    }
    with pytest.raises(ValueError, match="inventory changed"):
        worker.audit(config, tmp_path / "reject", scratch)
