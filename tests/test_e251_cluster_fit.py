"""Verify exact E151 handoff, protected publication and CPU Job serialization."""

import base64
import gzip
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.ml import render_e251_cluster_fit_job as renderer
from scripts.ml import run_e251_cluster_fit as worker
from scripts.ml.pool_e150_cluster_feature_cache import feature_manifest_header


def protected_dir(path):
    path.mkdir(mode=0o700)
    return path


def write(path, value):
    path.write_text(json.dumps(value))
    path.chmod(0o600)
    return worker.file_digest(path)


def sealed_fixture(tmp_path, monkeypatch):
    cache = protected_dir(tmp_path / "cache")
    features_dir = protected_dir(cache / "features")
    labels = protected_dir(tmp_path / "labels")
    output = protected_dir(tmp_path / "output")
    label = labels / worker.LABEL_NAME
    labels_sha = write(label, {"fake": "test fixture labels"})
    roster = tmp_path / "roster"
    pool = tmp_path / "pool"
    roster_sha = write(roster, {"fake": "test fixture roster"})
    pool_sha = write(pool, {"fake": "test fixture pool"})
    monkeypatch.setattr(worker, "ROSTER_SHA", roster_sha)
    monkeypatch.setattr(worker, "CACHE_SHA", pool_sha)
    monkeypatch.setattr(worker, "TARGET_SHA", labels_sha)
    monkeypatch.setattr(
        worker,
        "PREFLIGHT_FIELDS",
        worker.PREFLIGHT_FIELDS
        | {
            "original_roster_sha256": roster_sha,
            "original_pool_sha256": pool_sha,
            "target_slice_sha256": labels_sha,
        },
    )
    args = SimpleNamespace(
        cache=cache,
        output=output,
        labels_dir=labels,
        pool=pool,
        roster=roster,
        partition_lock=renderer.ROOT / renderer.PARTITION_LOCK,
        attestation=renderer.ROOT / renderer.ATTESTATION,
        preflight=tmp_path / "preflight.json",
    )
    lock = json.loads(args.partition_lock.read_bytes())
    stage = {
        "status": "complete",
        "scope": "train_only",
        "source_lock_sha256": worker.SOURCE_SHA,
        "partition_lock_sha256": worker.PARTITION_SHA,
        "roster_sha256": roster_sha,
        "reference_pool_sha256": pool_sha,
        "n_train": worker.TRAIN,
        "tiles": worker.TRAIN_TILES,
        "canonical_slide_order_sha256": lock["canonical_slide_order_sha256"],
        "source": {
            "compressed_admitted_bytes": 1000,
            "admitted_slides": worker.TRAIN,
            "admitted_inventory_sha256": "e" * 64,
        },
    }
    stage_sha = write(cache / worker.STAGE_MANIFEST, stage)
    manifest = feature_manifest_header(lock, worker.PARTITION_SHA, stage_sha, stage)
    for name in lock["dictionary_names"]:
        file = f"{name}.npz"
        manifest["dictionaries"][name] = {
            "file": file,
            "sha256": write(features_dir / file, {"fake": name}),
            "allowed_families_sha256": lock["dictionaries"][name][
                "allowed_families_sha256"
            ],
        }
    features_sha = write(cache / worker.FEATURE_MANIFEST, manifest)
    completion = worker.STAGE_FIELDS | {
        "source_stage_manifest_sha256": stage_sha,
        "feature_manifest_sha256": features_sha,
        "compressed_source_stage_bytes": 1000,
    }
    return args, write(cache / "manifest.json", completion), features_sha


def test_e151_preflight_and_fit_publish_exact_scope_once(tmp_path, monkeypatch):
    args, completion, feature = sealed_fixture(tmp_path, monkeypatch)
    receipt = worker.preflight(args, completion)
    assert receipt["fit_started"] is False
    assert receipt["feature_manifest_sha256"] == feature
    assert receipt["e151_completion_sha256"] == completion
    write(args.preflight, receipt)
    assert not list(args.output.iterdir())
    calls = []

    def fake_fit(command, *, check):
        assert check is True
        assert "fit" in command
        assert command[command.index("--feature-manifest-sha256") + 1] == feature
        assert (
            command[command.index("--training-targets-sha256") + 1] == worker.TARGET_SHA
        )
        assert "--mapping" not in command
        calls.append(command)
        write(
            Path(command[-1]),
            {
                "scope": "training_grouped_oof_only",
                "cluster_fit_ran": True,
                "training_slides": worker.TRAIN,
                "partition_lock_sha256": worker.PARTITION_SHA,
                "feature_manifest_sha256": feature,
                "reference": {"e153_attestation_sha256": renderer.E153_ATTESTATION_SHA},
            },
        )

    monkeypatch.setattr(worker.subprocess, "run", fake_fit)
    worker.run_fit(args)
    assert len(calls) == 1
    assert sorted(p.name for p in args.output.iterdir()) == ["fit.json"]
    with pytest.raises(ValueError, match="already contains a result"):
        worker.run_fit(args)


def test_preflight_rejects_bad_completion_feature_and_mode(tmp_path, monkeypatch):
    args, completion, _ = sealed_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="failed its byte check"):
        worker.preflight(args, "0" * 64)
    label = args.labels_dir / worker.LABEL_NAME
    label.chmod(0o644)
    with pytest.raises(ValueError, match="owner-only"):
        worker.preflight(args, completion)
    label.chmod(0o600)
    changed = args.cache / "features/o1.npz"
    changed.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match=r"o1\.npz failed its byte check"):
        worker.preflight(args, completion)


def test_renderer_requires_exact_receipt_and_packages_read_only_inputs(tmp_path):
    path = tmp_path / "synthetic-preflight.json"
    record = worker.PREFLIGHT_FIELDS | {
        "e151_completion_sha256": "a" * 64,
        "feature_manifest_sha256": "b" * 64,
    }
    for mutation in (
        {"fit_started": 0},
        {"scope": "archive"},
        {"training_rows": 1427},
        {"feature_manifest_sha256": "bad"},
        {"unapproved": "extra"},
    ):
        write(path, record | mutation)
        with pytest.raises(ValueError, match="preflight receipt is required"):
            renderer.render(path)
    write(path, record)
    job = renderer.render(path)
    assert renderer.render(path) == job
    assert job["spec"]["backoffLimit"] == 0
    assert "activeDeadlineSeconds" not in job["spec"]
    pod = job["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert pod["volumes"][1]["emptyDir"] == {}
    assert container["resources"] == {
        "requests": renderer.REQUESTS,
        "limits": renderer.LIMITS,
    }
    for item in container["volumeMounts"][:4]:
        assert item["readOnly"] is True
    assert container["volumeMounts"][4]["readOnly"] is False
    env = {item["name"]: item["value"] for item in container["env"]}
    payload = json.loads(
        gzip.decompress(base64.b64decode(env["MAMMAPRINT_MASK_SCREEN_PAYLOAD"]))
    )
    assert set(payload) == {*renderer.PACKAGE, renderer.CONFIG_NAME}
    assert json.loads(payload[renderer.CONFIG_NAME]) == record
    assert all(not file.endswith((".npy", ".npz", ".csv")) for file in payload)
    subprocess.run(["bash", "-n"], input=container["args"][0], text=True, check=True)
    subprocess.run(["bash", "-n"], input=renderer.PROTECTED, text=True, check=True)
