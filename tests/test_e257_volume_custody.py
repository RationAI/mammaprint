"""Check receipt-pinned E257 and E244 revisions without cluster access."""

import base64
import gzip
import json
import os
import stat
import subprocess
from pathlib import Path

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


@pytest.mark.parametrize("revision", [1, 2])
def test_stage_exact_parent_mount_and_archive_only_payload(
    tmp_path, monkeypatch, revision
):
    proof = tmp_path / "source-proof.json"
    proof.write_text("{}\n")
    monkeypatch.setattr(old_stage, "PROOF_SHA", sha256_file(proof))
    job = renderer.render_stage(proof, revision=revision)
    assert job == renderer.render_stage(proof, revision=revision)
    assert job["metadata"]["name"] == old_stage.NAME + f"-r{revision}"
    container, package = unpack(job)
    assert container["resources"]["requests"] == old_stage.REQUESTS
    assert container["volumeMounts"][3] == {
        "name": "results",
        "mountPath": "/e257-parent",
        "subPath": custody.PROJECT_PARENT,
    }
    worker = "r1" if revision == 1 else "protected"
    assert f"scripts/ml/stage_e257_l2_validation_{worker}.py" in package
    assert package[old_stage.PROOF_PATH] == proof.read_text()
    assert json.loads(package[renderer.CONFIG_NAME])["dry_run_slide_forwards"] == 0
    assert not any(name.endswith((".parquet", ".ckpt", ".csv")) for name in package)
    proof.write_text('{"changed": true}\n')
    with pytest.raises(ValueError, match="reviewed digest"):
        renderer.render_stage(proof, revision=revision)


def test_inherited_setgid_is_cleared_without_relaxing_private_mode(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve() / "stage"
    root.mkdir(mode=0o700)
    owner = root.stat().st_uid
    original_lstat, original_fstat, original_fchmod = Path.lstat, os.fstat, os.fchmod
    requested_modes = []

    def inherited_setgid(metadata):
        return os.stat_result((metadata.st_mode | stat.S_ISGID, *metadata[1:]))

    def chmod(fd, mode):
        requested_modes.append(mode)
        original_fchmod(fd, mode)

    # macOS strips setgid from directory modes. Model the inherited Linux bit
    # until the real descriptor-level chmod has run.
    with monkeypatch.context() as patch:
        patch.setattr(
            Path,
            "lstat",
            lambda path: (
                inherited_setgid(original_lstat(path))
                if path == root and not requested_modes
                else original_lstat(path)
            ),
        )
        patch.setattr(os, "fstat", lambda fd: inherited_setgid(original_fstat(fd)))
        patch.setattr(os, "fchmod", chmod)
        with pytest.raises(ValueError, match="exact mode"):
            custody.private_directory(root, owner, exact=True)
        custody.finalize_new_directory(root, owner)
    assert requested_modes == [0o700]
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    root.chmod(0o770)
    with pytest.raises(ValueError, match="Unexpected owner or mode"):
        custody.finalize_new_directory(root, owner)
    assert stat.S_IMODE(root.stat().st_mode) == 0o770


@pytest.mark.parametrize("revision", [1, 2])
def test_score_requires_exact_pair_of_real_format_receipts(tmp_path, revision):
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
    project = (
        custody.PROJECT_DIRECTORY if revision == 1 else custody.R2_PROJECT_DIRECTORY
    )
    owner = {
        "schema_version": 1,
        "workflow": f"E257-r{revision}",
        "cohort": "archived_val_304",
        "project_directory": project,
        "storage_owner_uid": 1001,
        "staging_effective_uid": 1000,
        "bundle_sha256": "a" * 64,
        "dry_receipt_sha256": sha256_file(preflight),
    }
    receipt.write_text(json.dumps(owner))
    job = renderer.render_score(preflight, receipt, revision=revision)
    assert job == renderer.render_score(preflight, receipt, revision=revision)
    assert job["metadata"]["name"] == old_score.NAME + f"-r{revision}"
    container, package = unpack(job)
    assert container["volumeMounts"][0]["readOnly"] is True
    assert container["volumeMounts"][0]["subPath"] == f"{project}/input"
    assert container["volumeMounts"][1]["subPath"] == f"{project}/output"
    assert container["resources"]["requests"] == old_score.REQUESTS
    assert json.loads(package[renderer.CONFIG_NAME])["custody_sha256"] == sha256_file(
        receipt
    )
    worker = "r1" if revision == 1 else "protected"
    assert f"scripts/ml/score_e244_l2_validation_{worker}.py" in package
    owner["dry_receipt_sha256"] = "d" * 64
    receipt.write_text(json.dumps(owner))
    with pytest.raises(ValueError, match="different staging result"):
        renderer.render_score(preflight, receipt, revision=revision)
