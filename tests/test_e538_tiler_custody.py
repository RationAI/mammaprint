import base64
import gzip
import json
from hashlib import sha256

import numpy as np
import pytest

from scripts.ml import render_e538_tiler_custody_job as renderer
from scripts.ml import run_e538_tiler_custody as e538
from tests.test_e536_coordinate_parity import Response, build_fixture, transport_for


@pytest.fixture
def trial(tmp_path, monkeypatch):
    paths, slides, tiles = build_fixture(tmp_path, monkeypatch)
    protected = {key: paths[key] for key in ("roster", "mapping")}
    # The fixture builds the old witness as a comparison aid. Remove it before E538.
    for key in ("membership_manifest", "membership_packet"):
        paths[key].unlink()
    paths["membership_manifest"].parent.rmdir()
    original = e538.scorer.original
    lock = original.binder.load_lock(original.LOCK)
    offsets = np.array([0, 2, 4], dtype="<i8")
    keys = original.native_keys(
        np.array([[0, 112], [112, 336], [0, 112], [112, 112]])
    ).astype("<u8")
    proof = {
        "experiment": "E537",
        "scope": "original_training_cm5_archive_coordinates_vs_original_tiler",
        "status": "verified",
        "training_bags": 2,
        "exact_sorted_coordinate_digest_matches": 2,
        "training_coordinates": 4,
        "canonical_training_order_sha256": lock["canonical_training_order_sha256"],
        "archive_inventory_sha256": e538.scorer.SOURCES["cm5"]["inventory_sha256"],
        "input_hashes": {
            "roster": lock["original_roster_sha256"],
            "slides": e538.transport.file_digest(slides),
            "tiles": e538.transport.file_digest(tiles),
        },
        "assay_values_decoded": False,
        "embedding_values_decoded": False,
        "coordinate_packet_persisted": False,
        "canonical_offsets_sha256": sha256(memoryview(offsets)).hexdigest(),
        "canonical_native_keys_sha256": sha256(memoryview(keys)).hexdigest(),
    }
    witness = tmp_path / "aggregate.json"
    witness.write_text(json.dumps(proof))
    monkeypatch.setattr(e538.scorer, "E537_AGGREGATE", witness)
    monkeypatch.setattr(
        e538.scorer, "E537_AGGREGATE_SHA", e538.transport.file_digest(witness)
    )
    monkeypatch.setattr(
        e538.scorer,
        "TILER_BYTES",
        {"slides": slides.stat().st_size, "tiles": tiles.stat().st_size},
    )
    return protected, slides, tiles, witness, proof, lock


def test_exact_two_gets_and_real_geometry_binder_emit_aggregate_only(tmp_path, trial):
    protected, slides, tiles, _, proof, _ = trial
    responses = [
        Response(slides.read_bytes()),
        Response(tiles.read_bytes(), headers=[("Transfer-Encoding", "chunked")]),
    ]
    connect, requests, closed = transport_for(responses)
    result = e538.run(tmp_path / "scratch", protected, connect)
    assert result["status"] == "verified"
    assert result["verified_training_bags"] == 2 and result["training_coordinates"] == 4
    assert (
        result["scorer_geometry_proof"]["e537_canonical_offsets_sha256"]
        == proof["canonical_offsets_sha256"]
    )
    assert (
        result["scorer_geometry_proof"]["e537_canonical_native_keys_sha256"]
        == proof["canonical_native_keys_sha256"]
    )
    assert result["staged_tiler_cleanup_verified"] is True
    assert not list((tmp_path / "scratch").iterdir())
    assert result["tiler_transport"] == {
        "requests": 2,
        "body_bytes_read": slides.stat().st_size + tiles.stat().st_size,
        "verified_body_bytes": slides.stat().st_size + tiles.stat().st_size,
        "accepted_framing": {"content_length": 1, "chunked": 1},
        "chunked_overrun_bytes": 0,
    }
    assert requests == [
        (
            "GET",
            f"{e538.transport.ARTIFACT_ROOT}/{name}",
            {"Accept-Encoding": "identity", "Connection": "close"},
        )
        for name in ("slides.parquet", "tiles.parquet")
    ]
    assert closed == [True, True]
    summary = json.dumps(result)
    assert not any(
        value in summary
        for value in (
            "fixturea",
            "fixtureb",
            "fixtureval",
            "fixturex",
            "assay_column_must_not_be_decoded",
        )
    )
    assert not any(
        result[key]
        for key in (
            "assay_values_decoded",
            "embedding_values_decoded",
            "coordinate_packet_persisted",
            "nontraining_coordinates_materialized",
            "model_fit_run",
            "project_writes",
        )
    )


@pytest.mark.parametrize("failure", ["mapping", "receipt", "nonregular"])
def test_bind_failure_stops_before_transport(tmp_path, trial, failure):
    protected, _, _, witness, _, _ = trial
    if failure == "mapping":
        protected["mapping"].write_text("invalid")
        reason = "protected_original_roster_or_mapping"
    elif failure == "receipt":
        witness.write_text("invalid")
        reason = "sealed_e537_geometry_receipt"
    else:
        protected["roster"].unlink()
        protected["roster"].mkdir()
        reason = "protected_roster_not_regular"
    connect, requests, _ = transport_for([])
    result = e538.run(tmp_path / "scratch", protected, connect)
    assert result["status"] == "blocked" and result["reason"] == reason
    assert result["tiler_transport"]["requests"] == 0
    assert requests == []


def test_bad_body_stops_before_geometry_and_removes_private_files(
    tmp_path, trial, monkeypatch
):
    protected, slides, tiles, _, _, _ = trial
    blob = tiles.read_bytes()
    responses = [
        Response(slides.read_bytes()),
        Response(bytes([blob[0] ^ 1]) + blob[1:]),
    ]
    connect, requests, _ = transport_for(responses)

    def forbidden(*_args):
        pytest.fail("geometry must only read both exact bodies")

    monkeypatch.setattr(e538.scorer, "load_geometry", forbidden)
    result = e538.run(tmp_path / "scratch", protected, connect)
    assert result["status"] == "blocked" and result["reason"] == "tiler_source_digest"
    assert len(requests) == 2
    assert result["tiler_transport"]["verified_body_bytes"] == slides.stat().st_size
    assert not list((tmp_path / "scratch").iterdir())


def test_both_good_bodies_still_require_the_exact_mapping_path(tmp_path, trial):
    protected, slides, tiles, _, _, lock = trial
    mapping = protected["mapping"]
    mapping.write_text(
        mapping.read_text().replace("/fixturea.mrxs", "/different/fixturea.mrxs")
    )
    lock["original_mapping_sha256"] = e538.transport.file_digest(mapping)
    connect, requests, _ = transport_for(
        [Response(slides.read_bytes()), Response(tiles.read_bytes())]
    )
    result = e538.run(tmp_path / "scratch", protected, connect)
    assert (
        result["status"] == "blocked"
        and result["reason"] == "e537_full_path_or_coordinate_parity"
    )
    assert len(requests) == 2
    assert not list((tmp_path / "scratch").iterdir())


def test_manifest_contains_two_ro_mounts_pinned_transport_and_geometry():
    job = renderer.render()
    spec = job["spec"]
    pod = spec["template"]["spec"]
    (container,) = pod["containers"]
    assert spec["activeDeadlineSeconds"] == 1200 and spec["backoffLimit"] == 0
    assert (
        pod["automountServiceAccountToken"] is False
        and pod["enableServiceLinks"] is False
    )
    assert pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] is True
    assert pod["volumes"][1]["emptyDir"] == {}
    assert container["resources"] == {
        "requests": {"cpu": "2", "memory": "4Gi", "ephemeral-storage": "2Gi"},
        "limits": {"cpu": "2", "memory": "4Gi"},
    }
    assert container["volumeMounts"] == [
        {
            "name": "results",
            "mountPath": str(path),
            "subPath": renderer.MOUNTS[role],
            "readOnly": True,
        }
        for role, path in e538.PROTECTED.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    env = {item["name"]: item["value"] for item in container["env"]}
    assert not any(key.startswith("MLFLOW_") for key in env)
    payload = base64.b64decode(
        "".join(
            value
            for name, value in env.items()
            if name.startswith(renderer.PAYLOAD_ENV)
        ),
        validate=True,
    )
    files = json.loads(gzip.decompress(payload))
    assert (
        sha256(payload).hexdigest()
        == job["metadata"]["annotations"][
            "mammaprint.rationai.org/source-payload-sha256"
        ]
    )
    for name, digest in [
        (renderer.TRANSPORT, renderer.TRANSPORT_SHA),
        (renderer.COMPANION, renderer.COMPANION_SHA),
        (renderer.E537_RECEIPT, e538.scorer.E537_AGGREGATE_SHA),
    ]:
        assert sha256(files[name].encode()).hexdigest() == digest
    assert not any(name.endswith("membership.npz") for name in files)
