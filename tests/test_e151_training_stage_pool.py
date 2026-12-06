"""Check the confidential, atomic E151 launch around the real E150 fixture."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml import pool_e150_cluster_feature_cache as worker
from scripts.ml import run_e151_training_stage_pool as launch
from scripts.ml.fit_e147_cluster_conditional_ridge import (
    check_feature_manifest,
    get_cluster_gram,
)
from tests.test_e150_cluster_feature_cache import fixture as fixture


def test_publish_stage_pool_and_release_raw_pseudobags(
    fixture, tmp_path, monkeypatch, capsys
):
    data, plan, _, witness = fixture
    source_path = tmp_path / "fake-source.json"
    partition_path = tmp_path / "fake-partition.json"
    source_path.write_text("{}")
    partition_path.write_text(json.dumps(plan))
    source_sha, part_sha = file_digest(source_path), file_digest(partition_path)
    monkeypatch.setattr(launch, "SOURCE_LOCK_SHA", source_sha)
    monkeypatch.setattr(launch, "PARTITION_LOCK_SHA", part_sha)
    identity = worker.stage_identity(
        plan, part_sha, witness["identity"]["source"], source_sha
    )

    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    complete = tmp_path / "results"
    args = Namespace(
        source_lock=source_path,
        partition_lock=partition_path,
        reference_pool=tmp_path / "fixture-only.pool",
        roster=tmp_path / "fixture-only.roster",
        scratch=scratch,
        output=complete,
        threads=1,
        batch_rows=9,
    )
    calls = []

    def offline(mode, options, temporary):
        values = dict(zip(options[::2], options[1::2], strict=True))
        output = Path(values["--output"])
        assert Path(temporary).is_relative_to(scratch)
        assert not complete.exists()
        calls.append(mode)
        if mode == "stage":
            assert output.is_relative_to(scratch)
            return worker.stage_training(witness["archive"], data, identity, output)
        assert output.is_relative_to(complete.parent)
        return worker.pool_training(
            data,
            plan,
            part_sha,
            Path(values["--stage"]),
            values["--stage-manifest-sha256"],
            identity,
            output,
            int(values["--batch-rows"]),
        )

    monkeypatch.setattr(launch, "run_worker", offline)
    with threadpool_limits(limits=1, user_api="blas"):
        launch.run(args)
    receipt = json.loads((complete / "manifest.json").read_bytes())
    output = json.loads(capsys.readouterr().out)
    assert calls == ["stage", "pool"]
    assert output == {
        "status": "training_cluster_features_ready",
        "manifest_sha256": file_digest(complete / "manifest.json"),
    }
    assert not list(scratch.iterdir())
    assert not list(complete.rglob("*.parquet"))
    assert not receipt["assay_fit_run"]
    assert receipt["training_rows"] == 10 and receipt["feature_dictionaries"] == 15
    assert receipt["source_stage_manifest_sha256"] == file_digest(
        complete / "training-stage-manifest.json"
    )
    path = complete / receipt["feature_manifest"]
    manifest = check_feature_manifest(
        path, receipt["feature_manifest_sha256"], plan, part_sha
    )
    with threadpool_limits(limits=1, user_api="blas"):
        for name in manifest["dictionary_names"]:
            assert get_cluster_gram(path.parent, manifest, name, data).shape == (10, 10)
    assert complete.stat().st_mode & 0o077 == 0
    assert "fabricated-" not in (complete / "training-stage-manifest.json").read_text()
    with pytest.raises(ValueError, match="destination already exists"):
        launch.run(args)
