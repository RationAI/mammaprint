"""Manifest rules for the E661-E663 Jobs and the dry-run submission helper."""

import base64
import gzip
import hashlib
import json
import subprocess
import sys

import pytest

from scripts.ml import submit_prepared_jobs as submit
from scripts.ml.render_e595_e596_e612_h1_tissue_residual90_job import package
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)
from scripts.ml.residual_jobs import (
    PREFIX,
    REMOTE_BASE,
    cpu_job,
    development_config,
    gpu_job,
)


def payload_files(job):
    container = job["spec"]["template"]["spec"]["containers"][0]
    encoded = next(e["value"] for e in container["env"] if e["name"] == PAYLOAD_ENV)
    raw = base64.b64decode(encoded)
    notes = job["metadata"]["annotations"]
    assert hashlib.sha256(raw).hexdigest() == notes[PREFIX + "source-payload-sha256"]
    return json.loads(gzip.decompress(raw))


def check_job(job, *, gpu):
    """Project rules for a new Job; returns its payload files."""
    text = json.dumps(job)
    assert "ephemeral-storage" not in text and "activeDeadlineSeconds" not in text
    spec = job["spec"]["template"]["spec"]
    disk = [
        v["emptyDir"]
        for v in spec["volumes"]
        if "emptyDir" in v and v["emptyDir"].get("medium") != "Memory"
    ]
    assert disk == [{}]
    container = spec["containers"][0]
    assert container["resources"]["requests"] == container["resources"]["limits"]
    assert ("nvidia.com/gpu" in container["resources"]["limits"]) == gpu
    names = {v["name"] for v in spec["volumes"]}
    assert {m["name"] for m in container["volumeMounts"]} == names
    # Only the study's output directory and scratch are writable.
    writable = {
        m["mountPath"] for m in container["volumeMounts"] if not m.get("readOnly")
    }
    assert writable == {"/fit-output", "/scratch"} | ({"/dev/shm"} if gpu else set())
    # A credential appears only as a Secret reference.
    for env in container["env"]:
        if any(word in env["name"] for word in ("TOKEN", "PASSWORD", "VCS_USER")):
            assert "secretKeyRef" in env["valueFrom"] and "value" not in env
    files = payload_files(job)
    config = json.loads(files[CONFIG_NAME])
    assert "test" not in {k.lower() for k in config}
    assert "/test" not in json.dumps(config)
    return files


def check_remote_base(entry, files):
    """Repository imports missing from the payload equal the pinned GitHub commit."""
    known = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-e", REMOTE_BASE], capture_output=True
    )
    if known.returncode:
        pytest.skip("The pinned base commit is not in this clone")
    rest = [path for path in package(entry) if path not in files]
    for path in rest:
        base = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{REMOTE_BASE}:{path}"],
            capture_output=True,
            check=True,
        )
        assert base.stdout == (ROOT / path).read_bytes(), path


def check_isolated_import(entry, files, tmp_path):
    """The CPU payload alone must import."""
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    subprocess.run(
        [sys.executable, "-c", f"import {entry}"], cwd=tmp_path, check=True, timeout=300
    )


ENTRY = "scripts.ml.e563_residual_core"


def example_jobs():
    config = development_config()
    resources = {"cpu": "4", "memory": "8Gi"}
    return (
        gpu_job("example-gpu", (f"{ENTRY.replace('.', '/')}.py",), [ENTRY], config, {}),
        cpu_job("example-cpu", [ENTRY], config, {}, resources),
    )


def test_templates_follow_the_project_rules(tmp_path):
    gpu, cpu = example_jobs()
    check_remote_base(ENTRY, check_job(gpu, gpu=True))
    check_isolated_import(ENTRY, check_job(cpu, gpu=False), tmp_path)


def test_a_job_name_must_leave_room_for_its_secret():
    with pytest.raises(ValueError, match="job name"):
        gpu_job("a" * 58, (), [ENTRY], {}, {})


# ------------------------------------------------------------------ submission


@pytest.fixture
def cluster(monkeypatch):
    calls = []
    monkeypatch.setattr(submit, "create", lambda job, env: calls.append(job))
    return calls


def run(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["submit", *map(str, arguments)])
    submit.main()


def test_submission_is_a_dry_run_by_default(tmp_path, monkeypatch, capsys, cluster):
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps({"kind": "List", "items": list(example_jobs())}))
    run(monkeypatch, path)
    out = capsys.readouterr().out
    assert "Nothing was submitted" in out and not cluster
    assert "kubas-cluster / rationai-jobs-ns" in out
    assert "example-gpu-hf" in out and "example-cpu-hf" not in out


def test_an_uncommitted_manifest_is_never_submitted(tmp_path, monkeypatch, cluster):
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps(example_jobs()[1]))
    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, path, "--submit")
    assert stop.value.code == 1 and not cluster


def test_submit_creates_only_the_selected_job(tmp_path, monkeypatch, cluster):
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps({"kind": "List", "items": list(example_jobs())}))
    monkeypatch.setattr(submit, "require_committed", lambda path: None)
    run(monkeypatch, path, "--job-name", "example-cpu", "--submit")
    assert [job["metadata"]["name"] for job in cluster] == ["example-cpu"]


def test_gpu_jobs_satisfy_the_credential_helper(monkeypatch):
    """The real helper accepts the Secret reference, then stops without a token."""
    pytest.importorskip("kubernetes")
    monkeypatch.delenv("E66X_MISSING_TOKEN", raising=False)
    with pytest.raises(ValueError, match="Export E66X_MISSING_TOKEN"):
        submit.create(example_jobs()[0], "E66X_MISSING_TOKEN")


def test_a_manifest_for_another_target_is_refused(tmp_path):
    path = tmp_path / "jobs.json"
    job = example_jobs()[1]
    job["metadata"]["namespace"] = "default"
    path.write_text(json.dumps(job))
    with pytest.raises(ValueError, match="kubas-cluster/rationai-jobs-ns"):
        submit.load_jobs(path)
    with pytest.raises(ValueError, match="No matching Job"):
        submit.load_jobs(path, "missing")
