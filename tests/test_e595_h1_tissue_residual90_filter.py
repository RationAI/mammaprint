"""Synthetic tests for the E595 H1 L1 tissue residual90 dataset filter and its offline Job."""

import base64
import gzip
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)
from scripts.preprocessing import filter_e595_h1_l1_tissue_residual90 as worker
from scripts.preprocessing import (
    render_e595_h1_tissue_residual90_filter_job as renderer,
)


WIDTH = 4
XS = [0, 224, 448, 672, 896]
YS = [0, 0, 224, 224, 448]
RESIDUAL = [0.95, 0.90, 0.2, 0.91, 1.0]  # the tile at exactly 0.90 is dropped
MANIFEST = (
    ROOT
    / "outputs/experiment-overview/evidence/e595-h1-l1-tissue-residual90-filter.job.json"
)


def bag(xs, ys, seed=0, width=WIDTH, native=None):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(len(xs), width)).astype(np.float32)
    columns = {
        "x": pa.array(xs, pa.int64()),
        "y": pa.array(ys, pa.int64()),
        "embedding": pa.array(list(vectors), pa.list_(pa.float32())),
    }
    if native is not None:
        columns["residual_overlap"] = pa.array(native, pa.float64())
    return pa.table(columns), vectors


def scores_for(xs, ys, residual):
    return pd.DataFrame(
        {"x": xs, "y": ys, "residual_overlap": np.asarray(residual, dtype=np.float64)}
    )


# ------------------------------------------------------------------ filter


def test_filter_keeps_strictly_greater_tiles_and_original_vectors():
    table, vectors = bag(XS, YS)
    filtered, counts = worker.filter_bag(
        table, scores_for(XS, YS, RESIDUAL), width=WIDTH
    )
    assert filtered.column_names == ["x", "y", "embedding"]
    assert filtered["x"].to_pylist() == [0, 672, 896]
    assert np.array_equal(
        np.stack(filtered["embedding"].to_pylist()), vectors[[0, 3, 4]]
    )
    assert counts == {
        "parent_tiles": 5,
        "kept_tiles": 3,
        "tiles_at_cutoff": 1,
        "native_residual_checked": 0,
    }


def test_filter_is_independent_of_score_row_order():
    table, vectors = bag(XS, YS)
    order = [4, 2, 0, 3, 1]
    shuffled = scores_for(
        [XS[i] for i in order], [YS[i] for i in order], [RESIDUAL[i] for i in order]
    )
    filtered, _ = worker.filter_bag(table, shuffled, width=WIDTH)
    assert np.array_equal(
        np.stack(filtered["embedding"].to_pylist()), vectors[[0, 3, 4]]
    )


def test_scored_and_embedded_coordinates_must_be_equal():
    table, _ = bag(XS, YS)
    with pytest.raises(worker.FilterError, match="coordinate sets differ"):
        worker.filter_bag(
            table, scores_for(XS[:-1], YS[:-1], RESIDUAL[:-1]), width=WIDTH
        )
    with pytest.raises(worker.FilterError, match="coordinate sets differ"):
        worker.filter_bag(
            table,
            scores_for([*XS[:-1], 5000], [*YS[:-1], 0], RESIDUAL),
            width=WIDTH,
        )


def test_native_h1_residual_scores_must_match_the_virchow2_scores():
    shuffled_native = list(RESIDUAL)
    table, _ = bag(XS, YS, native=shuffled_native)
    filtered, counts = worker.filter_bag(
        table, scores_for(XS, YS, RESIDUAL), width=WIDTH
    )
    assert counts["native_residual_checked"] == 1
    assert filtered.column_names == ["x", "y", "embedding"]
    wrong = list(RESIDUAL)
    wrong[2] = 0.3
    table, _ = bag(XS, YS, native=wrong)
    with pytest.raises(worker.FilterError, match="residual scores differ"):
        worker.filter_bag(table, scores_for(XS, YS, RESIDUAL), width=WIDTH)


def test_a_bag_with_no_kept_tile_becomes_an_empty_bag():
    table, _ = bag(XS[:2], YS[:2])
    filtered, counts = worker.filter_bag(
        table, scores_for(XS[:2], YS[:2], [0.5, 0.9]), width=WIDTH
    )
    assert filtered.num_rows == 0 and counts["kept_tiles"] == 0
    assert filtered.schema.field("embedding").type == pa.list_(pa.float32())


def test_vector_contract_and_score_validity():
    wide, _ = bag(XS, YS, width=WIDTH + 1)
    with pytest.raises(worker.FilterError, match="width"):
        worker.filter_bag(wide, scores_for(XS, YS, RESIDUAL), width=WIDTH)
    table, _ = bag(XS, YS)
    for broken in ([0.95, np.nan, 0.2, 0.91, 1.0], [0.95, 1.5, 0.2, 0.91, 1.0]):
        with pytest.raises(worker.FilterError, match="Residual scores"):
            worker.filter_bag(table, scores_for(XS, YS, broken), width=WIDTH)


def test_members_must_match_each_other_and_the_mapping():
    split_map = {"a": "train", "b": "val", "c": "test"}
    config = {"expected": {"slides": 3}}
    worker.check_members(["a", "b", "c"], {"a", "b", "c"}, split_map, config)
    with pytest.raises(worker.FilterError):
        worker.check_members(["a", "b", "c"], {"a", "b"}, split_map, config)
    with pytest.raises(worker.FilterError):
        worker.check_members(["a", "b", "d"], {"a", "b", "d"}, split_map, config)


# ------------------------------------------------------------------ publication


class FakeClient:
    def __init__(self):
        self.uploads = []
        self.status = None

    def create_run(self, experiment, tags, run_name):
        info = SimpleNamespace(
            run_id="f" * 32,
            experiment_id=experiment,
            artifact_uri=f"mlflow-artifacts:/{experiment}/{'f' * 32}/artifacts",
        )
        return SimpleNamespace(info=info)

    def log_artifact(self, run_id, path, artifact_path):
        self.uploads.append(
            (artifact_path, path.rsplit("/", 1)[-1], os.path.getsize(path))
        )

    def list_artifacts(self, run_id, part):
        return [
            SimpleNamespace(path=f"{part}/{name}", file_size=size, is_dir=False)
            for where, name, size in self.uploads
            if where == part
        ]

    def set_terminated(self, run_id, status):
        self.status = status


def write_sources(tmp_path):
    """Three slides, one per split; the val slide keeps no tile."""
    dirs = {name: tmp_path / name for name in ("scores", "h1")}
    for directory in dirs.values():
        directory.mkdir()
    layout = {"S1": RESIDUAL, "S2": [0.1, 0.9, 0.5, 0.2, 0.0], "S3": RESIDUAL}
    for i, (stem, residual) in enumerate(layout.items()):
        table, _ = bag(XS, YS, seed=i)
        pq.write_table(table, dirs["h1"] / f"{stem}.parquet")
        pq.write_table(
            pa.Table.from_pandas(scores_for(XS, YS, residual), preserve_index=False),
            dirs["scores"] / f"{stem}.parquet",
        )
    mapping = tmp_path / "mapping.csv"
    pd.DataFrame(
        {
            "path": ["/x/S1.mrxs", "/x/S2.mrxs", "/x/S3.mrxs"],
            "split": ["train", "val", "test"],
        }
    ).to_csv(mapping, index=False)
    return dirs, mapping


def test_run_publishes_every_slide_and_reports_no_slide_ids(tmp_path, monkeypatch):
    dirs, mapping = write_sources(tmp_path)
    monkeypatch.setattr(worker, "WIDTH", WIDTH)
    monkeypatch.setattr(worker, "refuse_placeholders", lambda config: None)
    config = {
        "scores": {"uri": str(dirs["scores"])},
        "h1_archive": {"uri": str(dirs["h1"])},
        "mapping": {"path": str(mapping)},
        "cutoff": 0.9,
        "publication": {"prefix": "prefix", "experiment": "3"},
        "expected": {"slides": 3, "parent_tiles": 15},
    }
    client = FakeClient()
    summary = worker.run(config, tmp_path / "state", tmp_path / "scratch", 2, client)
    assert client.status == "FINISHED"
    assert summary["totals"]["kept_tiles"] == 6
    assert summary["totals"]["slides_published"] == 3
    assert summary["per_split"]["val"]["empty_bags_published"] == 1
    assert summary["per_split"]["test"]["kept_tiles"] == 3
    parts = sorted({part for part, _, _ in client.uploads if part.startswith("prefix")})
    assert parts == [
        "prefix/embeddings",
        "prefix/embeddings_test",
        "prefix/embeddings_train",
        "prefix/embeddings_val",
    ]
    text = json.dumps(summary)
    assert not any(stem in text for stem in ("S1", "S2", "S3"))
    # A second run resumes from the journal and publishes nothing new.
    again = FakeClient()
    again.uploads = list(client.uploads)
    again.get_run = lambda run_id: client.create_run("3", {}, "")
    before = [u for u in again.uploads if u[0].startswith("prefix")]
    worker.run(config, tmp_path / "state", tmp_path / "scratch", 2, again)
    assert [u for u in again.uploads if u[0].startswith("prefix")] == before
    assert again.status == "FINISHED"


def test_aggregate_fails_when_the_archive_total_differs(tmp_path, monkeypatch):
    dirs, mapping = write_sources(tmp_path)
    monkeypatch.setattr(worker, "WIDTH", WIDTH)
    monkeypatch.setattr(worker, "refuse_placeholders", lambda config: None)
    config = {
        "scores": {"uri": str(dirs["scores"])},
        "h1_archive": {"uri": str(dirs["h1"])},
        "mapping": {"path": str(mapping)},
        "cutoff": 0.9,
        "publication": {"prefix": "prefix", "experiment": "3"},
        "expected": {"slides": 3, "parent_tiles": 16},
    }
    client = FakeClient()
    with pytest.raises(worker.FilterError, match="pinned archive"):
        worker.run(config, tmp_path / "state", tmp_path / "scratch", 1, client)
    assert client.status == "FAILED"


# ------------------------------------------------------------------ manifest


def payload_config(job):
    env = {
        e["name"]: e["value"]
        for e in job["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    files = json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))
    return files, json.loads(files[CONFIG_NAME])


def walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def test_published_config_refuses_placeholders_and_other_rules():
    _, config = payload_config(renderer.render())
    worker.refuse_placeholders(config)
    broken = json.loads(json.dumps(config))
    broken["h1_archive"]["uri"] = "mlflow-artifacts:/3/<run_id>/artifacts/embeddings"
    with pytest.raises(worker.FilterError, match="not a published"):
        worker.refuse_placeholders(broken)
    broken = json.loads(json.dumps(config))
    broken["comparison"] = ">="
    with pytest.raises(worker.FilterError, match=r"residual_overlap > 0\.90"):
        worker.refuse_placeholders(broken)


def test_offline_manifest_is_reproducible_and_follows_the_cluster_rules():
    job = renderer.render()
    assert MANIFEST.read_text() == json.dumps(job, indent=2) + "\n"
    assert job["metadata"]["name"] == renderer.JOB and len(renderer.JOB) <= 63
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    keys = {key for key, _ in walk(job)}
    assert not keys & {"activeDeadlineSeconds", "ephemeral-storage", "sizeLimit"}
    assert not any("gpu" in key.lower() for key in keys)
    assert job["spec"]["backoffLimit"] == 0
    container = job["spec"]["template"]["spec"]["containers"][0]
    assert container["resources"] == {
        "requests": {"cpu": "4", "memory": "8Gi"},
        "limits": {"cpu": "4", "memory": "8Gi"},
    }
    files, config = payload_config(job)
    assert "scripts/preprocessing/filter_e595_h1_l1_tissue_residual90.py" in files
    for key, card in (
        ("h1_archive", renderer.H1_CARD),
        ("scores", renderer.SCORE_CARD),
    ):
        uris = yaml.safe_load((ROOT / card).read_text())["uris"]
        assert config[key]["uri"] == uris["all"] and "<" not in uris["all"]
    assert config["expected"] == {"slides": 2042, "parent_tiles": 6_047_856}
    assert config["publication"]["prefix"] in (ROOT / renderer.OUTPUT_CARD).read_text()
    env = {e["name"]: e["value"] for e in container["env"]}
    assert len(env[PAYLOAD_ENV]) <= renderer.PAYLOAD_LIMIT


def test_output_card_holds_the_verified_publication_run():
    # The 2026-12-11 dataset run was verified against its aggregate and artifact
    # listing, so the card now names that run instead of <run_id>.
    card = yaml.safe_load((ROOT / renderer.OUTPUT_CARD).read_text())
    assert set(card["uris"]) == {"all", "train", "val", "test"}
    for uri in card["uris"].values():
        assert uri.startswith(
            "mlflow-artifacts:/3/5a1f9b8faef04858a054a634dce3faf0/artifacts/"
        )
        assert renderer.PUBLICATION_PREFIX in uri
