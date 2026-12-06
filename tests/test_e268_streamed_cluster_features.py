"""Verify exact protected cache parity under two-pass artifact streaming."""

import io
import json
import os
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path

import pytest
from mlflow.store.artifact import http_artifact_repo
from mlflow.utils import rest_utils
from requests import Response
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _list_files, file_digest
from scripts.ml import pool_e150_cluster_feature_cache as original
from scripts.ml import run_e151_training_stage_pool as launcher
from scripts.ml import run_e251_cluster_fit as fit
from scripts.ml import stream_e268_training_cluster_features as stream
from scripts.ml.pool_e105_l2_conditional_evidence import PINNED_SOURCES
from tests.test_e150_cluster_feature_cache import fixture as fixture


def original_output(data, plan, ref, scratch, identity, archive, monkeypatch):
    source_path = ref.parent / "source-pin.json"
    partition_path = ref.parent / "partition.json"
    original.save_json(source_path, {})
    original.save_json(partition_path, plan)
    source_sha = file_digest(source_path)
    partition_sha = file_digest(partition_path)
    monkeypatch.setattr(launcher, "SOURCE_LOCK_SHA", source_sha)
    monkeypatch.setattr(launcher, "PARTITION_LOCK_SHA", partition_sha)
    adjusted = original.stage_identity(
        plan, partition_sha, identity["source"], source_sha
    )

    def offline(mode, options, _scratch):
        opts = dict(zip(options[::2], options[1::2], strict=True))
        out = Path(opts["--output"])
        if mode == "stage":
            return original.stage_training(archive, data, adjusted, out)
        return original.pool_training(
            data,
            plan,
            partition_sha,
            Path(opts["--stage"]),
            opts["--stage-manifest-sha256"],
            adjusted,
            out,
            int(opts["--batch-rows"]),
        )

    monkeypatch.setattr(launcher, "run_worker", offline)
    launcher.run(
        Namespace(
            source_lock=source_path,
            partition_lock=partition_path,
            reference_pool=ref.parent / "fixture-only.pool",
            roster=ref.parent / "fixture-only.roster",
            scratch=scratch,
            output=ref,
            threads=1,
            batch_rows=9,
        )
    )
    return adjusted


def test_stream_publishes_all_bytes_identically_and_e251_accepts(
    tmp_path, fixture, monkeypatch
):
    data, plan, _, witness = fixture
    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    staged = tmp_path / "original"
    streamed = tmp_path / "streamed"
    archive = witness["archive"]
    copy = stream.fetch_original
    received = []
    peaks = []

    def tracked(source, item, destination):
        assert not list(scratch.rglob("*.parquet"))
        copy(source, item, destination)
        live = list(scratch.rglob("*.parquet"))
        assert live == [destination]
        peaks.append(live[0].stat().st_size)
        received.append(item["name"])
        assert not streamed.exists()

    monkeypatch.setattr(stream, "fetch_original", tracked)
    mask = os.umask(0o077)
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            identity = original_output(
                data, plan, staged, scratch, witness["identity"], archive, monkeypatch
            )
            sha = stream.build_streamed_cache(
                archive, data, plan, identity, streamed, scratch, 23
            )
    finally:
        os.umask(mask)
    names = [archive.files[slide]["name"] for slide in data.slide_ids]
    assert received == names + names
    assert max(peaks) == identity["source"]["largest_admitted_parquet_bytes"]
    assert sum(peaks) == 2 * identity["source"]["compressed_admitted_bytes"]
    assert not list(scratch.iterdir())
    old_files = {
        file.relative_to(staged) for file in staged.rglob("*") if file.is_file()
    }
    new_files = {
        file.relative_to(streamed) for file in streamed.rglob("*") if file.is_file()
    }
    assert old_files == new_files and len(new_files) == 19
    for path in old_files:
        assert (staged / path).read_bytes() == (streamed / path).read_bytes()
    assert sha == file_digest(staged / "manifest.json")

    # Use the actual E251 parser with only this fabricated fixture's fixed pins.
    for name, value in {
        "TRAIN": plan["n_train"],
        "TRAIN_TILES": plan["tiles"],
        "SOURCE_SHA": identity["source_lock_sha256"],
        "PARTITION_SHA": identity["partition_lock_sha256"],
    }.items():
        monkeypatch.setattr(fit, name, value)
    manifest_path = streamed / "features/manifest.json"
    completion = original.checked_json(streamed / "manifest.json", sha)
    monkeypatch.setattr(
        fit, "STAGE_FIELDS", {key: completion[key] for key in fit.STAGE_FIELDS}
    )
    assert fit.verify_stage(streamed, sha, plan) == file_digest(manifest_path)


def test_same_size_pass_2_change_cannot_publish(tmp_path, fixture, monkeypatch):
    data, plan, _, witness = fixture
    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    out = tmp_path / "streamed"
    copy = stream.fetch_original
    fetched = 0

    def drift(source, item, destination):
        nonlocal fetched
        fetched += 1
        copy(source, item, destination)
        if fetched == len(data.slide_ids) + 2:
            with destination.open("r+b") as changed:
                original_byte = changed.read(1)
                changed.seek(0)
                changed.write(bytes([original_byte[0] ^ 1]))
            assert destination.stat().st_size == item["bytes"]

    monkeypatch.setattr(stream, "fetch_original", drift)
    with (
        threadpool_limits(limits=1, user_api="blas"),
        pytest.raises(
            RuntimeError, match=r"pass 2 failed at ordinal 1.*source SHA differs"
        ),
    ):
        stream.build_streamed_cache(
            witness["archive"], data, plan, witness["identity"], out, scratch, 19
        )
    assert not out.exists() and not list(scratch.iterdir())
    assert not list(tmp_path.glob(".streamed-work-*"))


def test_stream_rejects_overlong_object_without_exceeding_bound(tmp_path):
    source = io.BytesIO(b"abcdef")
    output = tmp_path / "bounded"
    with pytest.raises(ValueError, match="pinned listed length"):
        stream.exact_copy(source, output, 3)
    assert output.stat().st_size == 3
    assert source.tell() == 4


def test_wrong_tracking_endpoint_stops_before_source_access(monkeypatch):
    import mlflow

    def forbidden(*_args):
        raise AssertionError("Unexpected source access")

    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "http://unapproved.invalid")
    monkeypatch.setattr(stream.contract, "read_training", forbidden)
    monkeypatch.setattr(stream, "verified_archives", forbidden)
    with pytest.raises(ValueError, match="Unexpected cluster MLflow tracking endpoint"):
        stream.run(None)


def test_installed_mlflow_metadata_and_body_routes_with_offline_http(
    tmp_path, monkeypatch
):
    uri = PINNED_SOURCES["train"]["uri"]
    root = uri.removeprefix("mlflow-artifacts:/")
    filename = "fabricated.parquet"
    payload = b"fixture body"
    requests = []
    monkeypatch.setenv("MLFLOW_TRACKING_URI", stream.TRACKING_URI)

    def list_metadata(credentials, endpoint, method, **kwargs):
        requests.append(("metadata", credentials.host, endpoint, method, kwargs))
        response = Response()
        response.status_code = 200
        response._content = json.dumps(
            {
                "files": [
                    {"path": filename, "is_dir": False, "file_size": len(payload)},
                    {"path": "ignored", "is_dir": True},
                ]
            }
        ).encode()
        return response

    @contextmanager
    def body(credentials, endpoint, method, **kwargs):
        requests.append(("body", credentials.host, endpoint, method, kwargs))
        with Response() as response:
            response.status_code = 200
            response.headers["Content-Length"] = str(len(payload))
            response.raw = io.BytesIO(payload)
            yield response

    monkeypatch.setattr(http_artifact_repo, "http_request", list_metadata)
    monkeypatch.setattr(rest_utils, "http_request", body)
    metadata = _list_files(uri, None)
    assert metadata == {"fabricated": {"name": filename, "bytes": len(payload)}}
    out = tmp_path / "copy"
    stream.fetch_original(
        Namespace(uri=uri, directory=None), metadata["fabricated"], out
    )
    assert out.read_bytes() == payload
    assert requests == [
        (
            "metadata",
            stream.TRACKING_URI + "/api/2.0",
            "/mlflow-artifacts/artifacts",
            "GET",
            {"params": {"path": root}},
        ),
        (
            "body",
            stream.TRACKING_URI + "/api/2.0/mlflow-artifacts/artifacts/" + root,
            "/" + filename,
            "GET",
            {
                "stream": True,
                "allow_redirects": False,
                "max_retries": 0,
                "extra_headers": {"Accept-Encoding": "identity"},
            },
        ),
    ]
