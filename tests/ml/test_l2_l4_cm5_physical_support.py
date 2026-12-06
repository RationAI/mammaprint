from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from preprocessing.slide_statistics import digest, file_digest, write_json
from scripts.ml import l2_l4_cm5_footprint as footprint
from scripts.ml.pool_l2_l4_cm5_physical_support import (
    POLICIES,
    SEEDS,
    Archive,
    ratios,
    run,
    shuffled_centered_weights,
    weighted_summaries,
)


FINE = np.array([[0, 0], [112, 0]])
COARSE = np.array([[0, 0], [112, 0], [224, 0]])
VECTORS = np.array([[1.0, -6.0], [3.0, 0.0], [9.0, 7.0]], dtype=np.float32)


def test_overlapping_fine_tiles_are_counted_once():
    support = footprint.covered_fraction(FINE, COARSE, np.array([2.0, 2.0]))
    np.testing.assert_array_equal(support, [0.375, 0.125, 0])
    shifted_grid = footprint.covered_fraction(
        np.array([[0, 0]]), np.array([[21, 64]]), np.array([2.5, 1.75])
    )
    expected = (224 - 21 * 2.5) * (224 - 64 * 1.75) / (224**2 * 2.5 * 1.75)
    np.testing.assert_allclose(shifted_grid, [expected], rtol=0, atol=1e-16)


def geometry_table(level, ratio, path="/mnt/projects/source/train.svs"):
    return pd.DataFrame(
        {
            "id": [0],
            "level": [level],
            "path": [path],
            "extent_x": [2240 // ratio],
            "extent_y": [2240 // ratio],
            "tile_extent_x": [224],
            "tile_extent_y": [224],
            "stride_x": [112],
            "stride_y": [112],
            "mpp_x": [0.5 * ratio],
            "mpp_y": [0.53 * ratio],
            "downsample": [ratio],
        }
    )


def test_physical_mapping_fails_closed_on_axis_error_and_source_path():
    fine = geometry_table(2, 1)
    coarse = geometry_table(4, 2, "projects/source/train.svs")
    result, _ = ratios(fine, coarse)
    np.testing.assert_array_equal(result, [[2.0, 2.0]])
    with pytest.raises(ValueError, match="spacing"):
        ratios(fine, coarse.assign(mpp_y=1.07))
    with pytest.raises(ValueError, match="native slide paths"):
        ratios(fine, coarse.assign(path="projects/other/train.svs"))


def test_complements_and_shuffles_match_direct_weights_and_row_order():
    ratio = np.array([2.0, 2.0])
    index = np.array([0, 1, 2])
    result = weighted_summaries(
        "synthetic", COARSE, VECTORS, COARSE, index, FINE, ratio
    )
    offset = shuffled_centered_weights("synthetic", np.array([0.375, 0.125, 0]))
    for pos, slot in enumerate(offset):
        for direction in (1, -1):
            weights = 1 + direction * slot
            np.testing.assert_array_equal(
                np.sort(weights), np.sort(1 + direction * offset[0])
            )
            expected = np.average(VECTORS, axis=0, weights=weights).astype(np.float32)
            arm = 1 + 2 * pos + int(direction < 0)
            np.testing.assert_array_equal(result[0][arm], expected)
    permutation = [2, 0, 1]
    shuffled = weighted_summaries(
        "synthetic",
        COARSE[permutation],
        VECTORS[permutation],
        COARSE,
        index,
        FINE,
        ratio,
    )
    np.testing.assert_array_equal(shuffled[0], result[0])
    np.testing.assert_array_equal(shuffled[1], result[1])
    assert shuffled[2:] == result[2:]
    assert result[3] < 5e-7
    np.testing.assert_array_equal(
        shuffled_centered_weights("synthetic", np.full(3, 0.5)), np.zeros((4, 3))
    )


def spec(path):
    return {"path": str(path), "sha256": file_digest(path)}


def tiling(tmp_path, name, xy, level, ratio):
    root = tmp_path / name
    root.mkdir()
    geometry_table(level, ratio).to_parquet(root / "slides.parquet")
    table = pd.DataFrame(xy, columns=["x", "y"]).assign(slide_id=0)
    table.to_parquet(root / "tiles.parquet")
    return {
        "uri": str(root),
        "sha256": {p.name: file_digest(p) for p in root.glob("*.parquet")},
    }


def test_train_only_worker_exports_protected_equal_counts(tmp_path):
    tilings = {
        "l2_cm5": tiling(tmp_path, "l2_cm5", FINE, 2, 1),
        "l4_tissue": tiling(tmp_path, "l4_tissue", COARSE, 4, 2),
        "l4_cm5": tiling(tmp_path, "l4_cm5", COARSE[:2], 4, 2),
    }
    roster = tmp_path / "roster.csv"
    roster.write_text("slide_id,split,record_num,fold\ntrain,train,a,1\nval,val,b,0\n")
    fine_reference = tmp_path / "fine-reference.npz"
    np.savez(
        fine_reference,
        slide_ids=["train", "val"],
        splits=["train", "val"],
        policy_ids=["cm5"],
        counts=[[2, 900]],
    )
    coarse_reference = tmp_path / "coarse-reference.npz"
    np.savez(
        coarse_reference,
        slide_ids=["train"],
        policy_ids=["tissue", "cm5"],
        features=np.array([[VECTORS.mean(0)], [VECTORS[:2].mean(0)]], dtype=np.float32),
        counts=[[3], [2]],
    )
    bags = tmp_path / "embeddings"
    bags.mkdir()
    pq.write_table(
        pa.table(
            {
                "x": COARSE[:, 0],
                "y": COARSE[:, 1],
                "embedding": pa.array(VECTORS.tolist(), type=pa.list_(pa.float32())),
            }
        ),
        bags / "train.parquet",
    )
    inventory = Archive.open(str(bags)).files
    archive = {
        "artifact_uri": str(bags),
        "files": 1,
        "bytes": (bags / "train.parquet").stat().st_size,
        "inventory_sha256": digest(inventory),
    }
    coarse_receipt = tmp_path / "coarse-receipt.json"
    upstream_sha = "a" * 64
    write_json(
        coarse_receipt,
        {
            "level": 4,
            "stride_px": 112,
            "tile_extent_px": 224,
            "embedding_width": 2,
            "scope": "training_only_label_free_pooling",
            "config_sha256": upstream_sha,
            "reference_roster_sha256": file_digest(roster),
            "pooled_sha256": file_digest(coarse_reference),
            "geometry_sha256": {
                k: tilings[f"l4_{k}"]["sha256"] for k in ("tissue", "cm5")
            },
            "embedding_inventory_sha256": digest(inventory),
            "native_geometry_equal": True,
            "stored_tissue_coordinates_reconciled": True,
            "all_original_counts_reproduced": True,
            "cm5_reference_comparison": {"mode": "common_source_descriptive"},
            "training_slides": 1,
            "excluded_slides": 0,
        },
    )
    target = tmp_path / "packed"
    config_path = tmp_path / "inputs.json"
    write_json(
        config_path,
        {
            "output_root": str(target),
            "embedding_width": 2,
            "random_seeds": SEEDS,
            "support_strength": 0.75,
            "expected": {
                "train_slides": 1,
                "l2_cm5_tiles": 2,
                "l4_tissue_tiles": 3,
                "l4_cm5_tiles": 2,
            },
            "reference_roster": spec(roster),
            "l2_reference_pool": spec(fine_reference),
            "l4_reference_pool": {
                "manifest": spec(coarse_receipt),
                "pooled": spec(coarse_reference),
            },
            "l4_upstream_config_sha256": upstream_sha,
            "geometry_crosscheck_sha256": upstream_sha,
            "l2_coordinate_acquisition_sha256": upstream_sha,
            "footprint_worker_sha256": file_digest(Path(footprint.__file__)),
            "geometry": tilings,
            "embedding_train": archive,
        },
    )
    run(config_path, tmp_path / "scratch", 1)
    assert sorted(p.name for p in target.iterdir()) == ["manifest.json", "pooled.npz"]
    with np.load(target / "pooled.npz", allow_pickle=False) as packed:
        np.testing.assert_array_equal(packed["policy_ids"], POLICIES)
        np.testing.assert_array_equal(packed["slide_ids"], ["train"])
        np.testing.assert_array_equal(packed["counts"], np.full((9, 1), 2))
        np.testing.assert_array_equal(packed["features"][0, 0], VECTORS[:2].mean(0))
        assert packed["features"].shape == (9, 1, 2)
