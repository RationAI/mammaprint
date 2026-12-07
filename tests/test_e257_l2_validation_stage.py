"""Verify bounded artifact admission and dry-run-only protected publication."""

import base64
import csv
import gzip
import io
import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from scripts.ml import e257_volume_custody as custody
from scripts.ml import render_e257_l2_validation_stage_job as renderer
from scripts.ml import stage_e257_l2_validation as worker
from scripts.ml import stage_e257_l2_validation_protected as revised_storage_worker
from scripts.ml import stage_e257_l2_validation_r1 as storage_worker
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e492_protected_fit import FitStageError
from tests import test_replay_e241_l2_validation as fixture_lib


def response(payload, headers=None, status=200):
    return SimpleNamespace(
        status_code=status, headers=headers or {}, raw=io.BytesIO(payload)
    )


def test_body_reader_bounds_writes_and_rejects_bad_headers(tmp_path):
    payload = b"example body"
    out = tmp_path / "accepted"
    assert worker.exact_body(
        response(payload, {"Content-Length": str(len(payload))}), out, len(payload)
    ) == worker.metadata.sha256(payload)
    assert out.read_bytes() == payload
    for bad in (
        response(payload, {"Content-Length": "2"}),
        response(payload, {"Content-Encoding": "gzip"}),
        response(payload, status=302),
    ):
        dest = tmp_path / "header-rejection"
        with pytest.raises(ValueError, match="verified listing"):
            worker.exact_body(bad, dest, len(payload))
        assert not dest.exists()
    extra = response(payload + b"unexpected")
    too_long = tmp_path / "larger"
    with pytest.raises(OSError, match="longer"):
        worker.exact_body(extra, too_long, len(payload))
    assert too_long.stat().st_size == len(payload)
    assert extra.raw.tell() == len(payload) + 1
    with pytest.raises(OSError, match="length differs"):
        worker.exact_body(response(payload[:-1]), tmp_path / "shorter", len(payload))


def record_sources(fixture, remote, tmp_path, monkeypatch):
    e256 = worker.metadata
    labels = tmp_path / "frozen-roster.csv"
    ledger1 = tmp_path / "first.csv"
    ledger2 = tmp_path / "followup.csv"
    proof = tmp_path / "proof.json"
    words = {family: f"R{n + 1}/2025" for n, family in enumerate(set(fixture.families))}
    inputs = [
        (sid, words[family], target)
        for sid, family, target in zip(
            fixture.ids, fixture.families, fixture.y, strict=True
        )
    ]
    with labels.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("slide_id", "record_num", "split", "fold"))
        writer.writerows((sid, record, "val", "") for sid, record, target in inputs)
    labels_out = ("slide_id", "record_num", "target", "predicted_index")
    for file, sequence in ((ledger1, inputs), (ledger2, list(reversed(inputs)))):
        with file.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(labels_out)
            writer.writerows((*row, "ignored") for row in sequence)
    proof.write_text("{}\n")
    listing = {
        slide: {
            "name": f"{slide}.parquet",
            "bytes": remote[(worker.replay.SOURCE_URI, f"{slide}.parquet")]
            .stat()
            .st_size,
        }
        for slide in fixture.ids
    }
    listing["excluded_extra"] = {"name": "excluded_extra.parquet", "bytes": 1805}
    digest_listing = e256.sha256(
        json.dumps(listing, sort_keys=True, separators=(",", ":")).encode()
    )
    digest_proof = e256.sha256(proof.read_bytes())
    membership = {
        "source_uri": worker.replay.SOURCE_URI,
        "listed_slide_ids": sorted(listing),
        "historical_eligible_slide_ids": sorted(fixture.ids),
        "archive_listing_sha256": digest_listing,
        "historical_filter_receipt_sha256": digest_proof,
    }
    digest_membership = e256.sha256((json.dumps(membership, indent=2) + "\n").encode())
    seed = io.StringIO(newline="")
    writer = csv.writer(seed, lineterminator="\n")
    writer.writerow(("slide_id", "normalized_family", "target", "split"))
    writer.writerows(
        (sid, f"f_{canonical_family(record).encode().hex()}", target, "val")
        for sid, record, target in sorted(inputs)
    )
    digest_seed = e256.sha256(seed.getvalue().encode())
    for key, value in {
        "ROSTER_SHA": e256.sha256(labels.read_bytes()),
        "SCREEN_SHA": e256.sha256(ledger1.read_bytes()),
        "FOLLOWUP_SHA": e256.sha256(ledger2.read_bytes()),
        "LISTING_SHA": digest_listing,
        "PROOF_SHA": digest_proof,
        "MEMBERSHIP_SHA": digest_membership,
        "SEED_SHA": digest_seed,
        "VALIDATION_ROWS": len(fixture.ids),
        "FAMILIES": len(words),
    }.items():
        monkeypatch.setattr(e256, key, value)
    monkeypatch.setattr(worker.replay, "ARCHIVE_INVENTORY_SHA256", digest_listing)
    monkeypatch.setattr(worker.assembler, "MEMBERSHIP_SHA256", digest_membership)
    monkeypatch.setattr(worker.assembler, "SEED_SHA256", digest_seed)
    return (labels, ledger1, ledger2), proof, listing


@pytest.mark.parametrize("storage_revision", [0, 1, 2])
def test_e256_e253_e241_run_without_remote_data_or_forwards(
    tmp_path, monkeypatch, storage_revision
):
    fixture = fixture_lib.TestE241Replay()
    fixture.setUp()
    try:
        uri = worker.replay.SOURCE_URI
        remote = {
            (uri, f"{slide}.parquet"): fixture.stage / f"{slide}.parquet"
            for slide in fixture.ids
        }
        sizes = {}
        run_info = {}
        for name, arm in worker.replay.ARMS.items():
            path = f"mlflow-artifacts:/3/{arm.run_id}/artifacts"
            run_info[arm.run_id] = SimpleNamespace(
                info=SimpleNamespace(
                    run_id=arm.run_id,
                    experiment_id="3",
                    artifact_uri=path,
                    status="FINISHED",
                )
            )
            files = {
                worker.CONFIG: fixture.root / f"{name}.yaml",
                worker.CHECKPOINT: fixture.root / f"{name}.ckpt",
            }
            remote.update({(path, key): value for key, value in files.items()})
            sizes[name] = {key: value.stat().st_size for key, value in files.items()}
        sources, proof, listing = record_sources(fixture, remote, tmp_path, monkeypatch)
        calls = []

        def fake_list(uri, directory):
            assert uri == worker.replay.SOURCE_URI and directory is None
            return listing

        def fetch(where, name, destination, size):
            calls.append((where, name))
            payload = remote[(where, name)].read_bytes()
            return worker.exact_body(response(payload), destination, size)

        def forbidden(*_args):
            raise AssertionError("A staging dry run attempted slide inference")

        admitted_bytes = sum(
            item["bytes"] for slide, item in listing.items() if slide in fixture.ids
        )
        monkeypatch.setattr(worker, "BAG_BYTES", admitted_bytes)
        monkeypatch.setattr(worker, "ARM_BYTES", sizes)
        monkeypatch.setattr(
            worker, "ARTIFACT_BYTES", sum(p.stat().st_size for p in remote.values())
        )
        monkeypatch.setattr(worker, "get_tracking_uri", lambda: worker.TRACKING_URI)
        monkeypatch.setattr(
            worker,
            "MlflowClient",
            lambda **_: SimpleNamespace(get_run=run_info.__getitem__),
        )
        monkeypatch.setattr(worker, "_list_files", fake_list)
        monkeypatch.setattr(worker, "fetch_artifact", fetch)
        monkeypatch.setattr(worker.replay, "predict_rows", forbidden)

        def stage(project):
            if not storage_revision:
                worker.run(project, sources, proof)
                return project
            old_umask = os.umask(0o077)
            try:
                stage_worker = (
                    storage_worker if storage_revision == 1 else revised_storage_worker
                )
                receipt = stage_worker.stage_project(project.resolve(), sources, proof)
            finally:
                os.umask(old_umask)
            child = (
                custody.PROJECT_CHILD
                if storage_revision == 1
                else custody.R2_PROJECT_CHILD
            )
            protected = project.resolve() / child
            input_root, output_root = protected / "input", protected / "output"
            bundle_digest = receipt["dry_run"]["local_bundle_sha256"]
            storage_owner = input_root.stat().st_uid
            assert (
                custody.check_scoring_mounts(
                    input_root,
                    output_root,
                    receipt["custody_sha256"],
                    bundle_digest,
                    revision=storage_revision,
                )
                == storage_owner
            )
            assert storage_owner != os.geteuid()
            with pytest.raises(ValueError, match="disagrees"):
                custody.check_scoring_mounts(
                    input_root,
                    output_root,
                    "a" * 64,
                    bundle_digest,
                    revision=storage_revision,
                )
            bundle = input_root / "bundle.json"
            original = bundle.rename(input_root / "old-bundle.json")
            bundle.symlink_to(original)
            try:
                with pytest.raises(FitStageError, match="wrong_path_type"):
                    custody.check_scoring_mounts(
                        input_root,
                        output_root,
                        receipt["custody_sha256"],
                        bundle_digest,
                        revision=storage_revision,
                    )
            finally:
                bundle.unlink()
                original.rename(bundle)
            return protected

        if storage_revision:
            true_euid = os.geteuid()
            monkeypatch.setattr(os, "geteuid", lambda: true_euid + 1)

        failure = tmp_path / "failed-project-root"
        failure.mkdir(mode=0o700)

        def short_body(*_args):
            raise OSError("fabricated truncated body")

        monkeypatch.setattr(worker, "fetch_artifact", short_body)
        with pytest.raises(OSError, match="truncated"):
            stage(failure)
        if storage_revision:
            failure /= (
                custody.PROJECT_CHILD
                if storage_revision == 1
                else custody.R2_PROJECT_CHILD
            )
        assert not (failure / "input").exists()
        assert not list(failure.glob(".e257-staging-*"))
        assert not list(failure.glob(".e257-input-*"))

        monkeypatch.setattr(worker, "fetch_artifact", fetch)
        parent = tmp_path / "project-root"
        parent.mkdir(mode=0o700)
        project = stage(parent)
        assert len(calls) == len(remote) and set(calls) == set(remote)
        assert not list(project.glob(".e257-staging-*"))
        result = json.loads(
            (project / "input/e241-preflight/receipt.json").read_bytes()
        )
        assert result["historical_matches_locked_roster"] is True
        assert result["dataset_split_opened"] == "val"
        assert result["scored_slide_forwards"] == 0
        assert sorted((project / "input/e241-preflight").iterdir()) == [
            project / "input/e241-preflight/receipt.json"
        ]
        assert not list((project / "output").iterdir())
        if storage_revision:
            with pytest.raises(FileExistsError):
                stage(parent)
        else:
            with pytest.raises(ValueError, match="input already exists"):
                stage(parent)
    finally:
        fixture.doCleanups()


def test_exact_job_has_only_validated_scopes_and_deterministic_payload(tmp_path, monkeypatch):
    proof = tmp_path / "proof.json"
    proof.write_text("{}\n")
    monkeypatch.setattr(renderer, "PROOF_SHA", worker.metadata.sha256(proof.read_bytes()))
    job = renderer.render(proof)
    assert renderer.render(proof) == job
    assert job["spec"]["backoffLimit"] == 0
    assert "activeDeadlineSeconds" not in job["spec"]
    pod = job["spec"]["template"]["spec"]
    assert pod["volumes"][1]["emptyDir"] == {}
    container = pod["containers"][0]
    assert container["resources"] == {
        "requests": renderer.REQUESTS,
        "limits": renderer.LIMITS,
    }
    mounts = container["volumeMounts"]
    assert len(mounts) == 5 and all(m["readOnly"] for m in mounts[:3])
    assert mounts[3]["subPath"] == renderer.PROJECT_DIR
    assert mounts[3]["mountPath"] == worker.ROOT_MOUNT
    assert [m["mountPath"] for m in mounts[:3]] == list(worker.SOURCE_MOUNTS)
    env = {item["name"]: item["value"] for item in container["env"]}
    payload = json.loads(
        gzip.decompress(base64.b64decode(env["MAMMAPRINT_MASK_SCREEN_PAYLOAD"]))
    )
    assert set(payload) == {*renderer.PACKAGE, renderer.PROOF_PATH, "screen-config.json"}
    assert not any(name.endswith((".parquet", ".ckpt", ".csv")) for name in payload)
    assert env["MLFLOW_TRACKING_URI"] == worker.TRACKING_URI
    assert worker.ARTIFACT_BYTES == 24_257_345_185
    assert ".private.csv" not in container["args"][0]
    subprocess.run(["bash", "-n"], input=container["args"][0], text=True, check=True)
    subprocess.run(["bash", "-n"], input=renderer.PROTECTED, text=True, check=True)
