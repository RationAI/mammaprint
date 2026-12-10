import base64
import gzip
import hashlib
import json

import numpy as np
import pyarrow as pa
import pytest

from scripts.ml import run_e566_h1_spatial_tile_budget as e566
from scripts.ml.render_e566_h1_spatial_tile_budget_job import ENTRY, JOB, PREFIX, render
from scripts.ml.render_magnification_mask_screen_jobs import CONFIG_NAME, PAYLOAD_ENV


def test_spatial_sampling_spreads_tiles_across_cells_at_the_same_cap():
    stride = e566.STRIDE
    cluster = np.column_stack(
        (np.arange(1008) % 8 * stride, np.arange(1008) // 8 * stride)
    )
    rare = np.column_stack((np.full(30, 2 * e566.CELL_WIDTH), np.arange(30)))
    rare[:, 1] *= e566.CELL_WIDTH
    xy = np.vstack((cluster, rare))
    (full, random, spatial), cells = e566.sample_tiles(xy, "fixed-slide")
    assert len(full) == 1038
    assert len(np.unique(random)) == len(np.unique(spatial)) == 1000
    np.testing.assert_array_equal(np.unique(cells[spatial]), np.unique(cells))
    assert (spatial >= len(cluster)).sum() == len(rare)
    for replica, expected in zip(
        e566.sample_tiles(xy, "fixed-slide")[0], (full, random, spatial), strict=True
    ):
        np.testing.assert_array_equal(replica, expected)


def test_each_round_prioritizes_cells_with_fewer_selections(monkeypatch):
    monkeypatch.setattr(e566, "CAP", 5)
    points = np.column_stack(
        (
            np.array((0, 0, 0, 0, 8, 8, 8, 16)) * e566.STRIDE,
            np.array((0, 1, 2, 3, 0, 1, 2, 0)) * e566.STRIDE,
        )
    )
    picks, cells = e566.sample_tiles(points, "fixed-slide")
    np.testing.assert_array_equal(np.bincount(cells[picks[2]]), [2, 2, 1])


def test_pooling_stable_under_parquet_row_permutation_and_below_cap(monkeypatch):
    monkeypatch.setattr(e566, "CAP", 3)
    monkeypatch.setattr(e566, "WIDTH", 1)
    table = pa.table(
        {
            "x": [448, 0, 224, 1792],
            "y": [224, 224, 0, 0],
            "embedding": pa.array([[3], [1], [2], [4]], type=pa.list_(pa.float32())),
        }
    )
    result = e566.pool_slide(table, "fixture")
    reordered = e566.pool_slide(table.take(pa.array([2, 3, 1, 0])), "fixture")
    for expected, actual in zip(result, reordered, strict=True):
        np.testing.assert_array_equal(expected, actual)
    means, _, _ = e566.pool_slide(table.slice(0, 3), "fixture")
    np.testing.assert_array_equal(means[:, 0], [2, 2, 2])
    with pytest.raises(ValueError, match="duplicate"):
        e566.pool_slide(table.take(pa.array([0, 0, 1])), "fixture")


def test_summary_gates_baseline_and_counts_directional_changes(monkeypatch):
    monkeypatch.setattr(e566, "DRAWS", 20)
    target = np.array([-0.8, -0.5, 0.1, 0.5])
    families = np.array(["a", "b", "c", "d"])
    scores = {
        e566.FULL: np.array([-0.7, -0.4, 0.1, 0.4]),
        e566.RANDOM: np.array([0.3, -0.4, 0.1, 0.4]),
        e566.SPATIAL: np.array([-0.7, 0.3, 0.1, 0.4]),
    }
    metrics = e566.arm_metrics(target, scores[e566.FULL])
    result = e566.summarize(target, families, scores, {"auroc": metrics["auroc"]})
    paired = result["paired_family_bootstrap"]["spatial_1000_minus_random_1000"]
    assert paired["strong_high_risk_misses_corrected"] == 1
    assert paired["strong_high_risk_misses_introduced"] == 1
    assert np.isfinite(paired["delta_auroc_ci"]).all()
    with pytest.raises(ValueError, match="did not replay"):
        e566.summarize(target, families, scores, {"auroc": 0.5})


def test_render_carries_only_verified_development_inputs():
    job = render()
    assert job["metadata"]["name"] == JOB
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    assert job["metadata"]["annotations"][PREFIX + "target-context"] == "kubas-cluster"
    pod = job["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert container["resources"] == {
        key: {"cpu": "4", "memory": "8Gi"} for key in ("requests", "limits")
    }
    assert pod["volumes"][1] == {"name": "scratch", "emptyDir": {}}
    assert "activeDeadlineSeconds" not in job["spec"]
    assert "activeDeadlineSeconds" not in pod
    assert all(mount["readOnly"] for mount in container["volumeMounts"][:-1])
    env = {item["name"]: item["value"] for item in container["env"]}
    payload = base64.b64decode(env[PAYLOAD_ENV], validate=True)
    assert (
        hashlib.sha256(payload).hexdigest()
        == job["metadata"]["annotations"][PREFIX + "source-payload-sha256"]
    )
    files = json.loads(gzip.decompress(payload))
    assert ENTRY.replace(".", "/") + ".py" in files
    config = json.loads(files[CONFIG_NAME])
    assert set(config["archive"]["uris"]) == {"train", "val"}
    assert all("<run_id>" not in uri for uri in config["archive"]["uris"].values())
    assert config["coordinates"]["train"]["tiles"] == 4_132_220
    assert config["coordinates"]["val"]["tiles"] == 870_352
