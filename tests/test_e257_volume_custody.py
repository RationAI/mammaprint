"""Check receipt-pinned E257 and E244 revisions without cluster access."""

import base64
import gzip
import json
import os
import subprocess

import pytest

from scripts.ml import e257_volume_custody as custody
from scripts.ml import render_e244_l2_validation_job as old_score
from scripts.ml import render_e257_e244_storage_jobs as renderer
from scripts.ml import render_e257_l2_validation_stage_job as old_stage
from scripts.ml.run_e492_protected_fit import sha256_file


def unpack(job):
    container = job["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item["value"] for item in container["env"]}
    package = json.loads(gzip.decompress(base64.b64decode(env[renderer.PAYLOAD_ENV])))
    subprocess.run(["bash", "-n"], input=container["args"][0], text=True, check=True)
    return container, package


def test_log_hides_python_native_and_child_output(tmp_path, capfd):
    old_umask = os.umask(0o077)
    path = tmp_path / "private.log"
    try:
        with (
            pytest.raises(ValueError, match="kept private"),
            custody.private_log(path, os.geteuid()),
        ):
            print("private python")
            os.write(2, b"private native\n")
            subprocess.run(["printf", "private child\n"], check=True)
            raise ValueError("kept private")
    finally:
        os.umask(old_umask)
    print("safe diagnostic")
    assert capfd.readouterr() == ("safe diagnostic\n", "")
    result = path.read_text()
    for text in ("private python", "private native", "private child", "kept private"):
        assert text in result


def test_stage_exact_parent_mount_and_archive_only_payload():
    job = renderer.render_stage()
    assert job == renderer.render_stage()
    assert job["metadata"]["name"] == old_stage.NAME + "-r1"
    container, package = unpack(job)
    assert container["resources"]["requests"] == old_stage.REQUESTS
    assert container["volumeMounts"][3] == {
        "name": "results",
        "mountPath": "/e257-parent",
        "subPath": custody.PROJECT_PARENT,
    }
    assert "scripts/ml/stage_e257_l2_validation_r1.py" in package
    assert json.loads(package[renderer.CONFIG_NAME])["dry_run_slide_forwards"] == 0
    assert not any(name.endswith((".parquet", ".ckpt", ".csv")) for name in package)


def test_score_requires_exact_pair_of_real_format_receipts(tmp_path):
    preflight = tmp_path / "preflight.json"
    receipt = tmp_path / "custody.json"
    fake_dry = {
        "cohort": "archived_val_304",
        "locked_validation_rows": 304,
        "historical_eligible_rows": 304,
        "historical_matches_locked_roster": True,
        "dry_run_metadata_and_checkpoint_checks_only": True,
        "dataset_split_opened": "val",
        "scored_slide_forwards": 0,
        "local_bundle_sha256": "a" * 64,
        "checkpoint_pins": {
            key: {
                "run_id": run,
                "logged_step": step,
                "recipe_sha256": "b" * 64,
                "checkpoint_sha256": "c" * 64,
            }
            for key, (run, step) in old_score.CHECKPOINTS.items()
        },
    }
    preflight.write_text(json.dumps(fake_dry))
    owner = {
        "schema_version": 1,
        "workflow": "E257-r1",
        "cohort": "archived_val_304",
        "project_directory": custody.PROJECT_DIRECTORY,
        "storage_owner_uid": 1001,
        "staging_effective_uid": 1000,
        "bundle_sha256": "a" * 64,
        "dry_receipt_sha256": sha256_file(preflight),
    }
    receipt.write_text(json.dumps(owner))
    job = renderer.render_score(preflight, receipt)
    assert job == renderer.render_score(preflight, receipt)
    assert job["metadata"]["name"] == old_score.NAME + "-r1"
    container, package = unpack(job)
    assert container["volumeMounts"][0]["readOnly"] is True
    assert container["resources"]["requests"] == old_score.REQUESTS
    assert json.loads(package[renderer.CONFIG_NAME])["custody_sha256"] == sha256_file(
        receipt
    )
    assert "scripts/ml/score_e244_l2_validation_r1.py" in package
    owner["dry_receipt_sha256"] = "d" * 64
    receipt.write_text(json.dumps(owner))
    with pytest.raises(ValueError, match="different staging result"):
        renderer.render_score(preflight, receipt)
