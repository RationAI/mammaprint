import base64
import csv
import gzip
import hashlib
import json
import subprocess
import sys

import pytest

from scripts.ml import render_compact_transformer_mil_job as renderer
from scripts.ml import submit_compact_transformer_mil_job as submitter


def git(root, *argv, **kwargs):
    return subprocess.check_output(
        [
            "git",
            "-c",
            "user.name=Local fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *argv,
        ],
        cwd=root,
        **kwargs,
    )


@pytest.fixture
def committed_source(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")

    def write(path, content):
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            file.write_bytes(content)
        else:
            file.write_text(content)

    write(
        f"configs/data/embedded/{renderer.CARD}.yaml",
        "uris:\n"
        + "".join(
            f'  {split}: "{uri}"\n'
            for split, uri in zip(("train", "val"), renderer.SPLIT_URIS, strict=True)
        ),
    )
    write(
        f"configs/data/embedded/{renderer.H1_CARD}.yaml",
        "uris:\n"
        + "".join(
            f'  {split}: "{uri}"\n'
            for split, uri in zip(("train", "val"), renderer.H1_SPLIT_URIS, strict=True)
        ),
    )
    for path in renderer.batch.OVERLAY_PATHS:
        write(path, "# base worker\n")
    write(
        renderer.TOPOLOGY_REFERENCE,
        (renderer.batch.ROOT / renderer.TOPOLOGY_REFERENCE).read_bytes(),
    )
    git(root, "add", ".")
    git(root, "commit", "-qm", "published base")
    base = git(root, "rev-parse", "HEAD", text=True).strip()

    for path in renderer.RUNTIME_OVERLAY:
        write(path, f"# overlay for {path}\n")
    write("not-runtime.txt", "must not be transported\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "local runtime")
    source = git(root, "rev-parse", "HEAD", text=True).strip()
    monkeypatch.setattr(renderer, "BASE", base)
    monkeypatch.setattr(renderer.batch, "ROOT", root)
    return root, base, source


def test_renders_twelve_fits_and_only_train_validation_sources(committed_source):
    root, base, source = committed_source
    job = renderer.render(source)
    assert job == renderer.render(source)
    assert job["metadata"]["name"] == renderer.JOB_NAME
    assert job["spec"]["activeDeadlineSeconds"] == 432000
    pod = job["spec"]["template"]["spec"]
    assert pod["volumes"][0]["persistentVolumeClaim"]["claimName"] == "projects-rw"
    (container,) = pod["containers"]
    assert container["image"] == renderer.IMAGE
    for resources in container["resources"].values():
        assert {k: v for k, v in resources.items() if k.startswith("nvidia.com/")} == {
            "nvidia.com/mig-2g.24gb": 1
        }
    command, _, checkout, batch_spec, output, patch, _, *uris = [
        value.replace("$$", "$") for value in container["args"]
    ]
    assert checkout == base
    assert output == renderer.OUTPUT
    assert tuple(uris) == renderer.SPLIT_URIS
    assert command.count("scripts.ml.stage_training_batch_embeddings") == 1
    assert "bash" in container["command"][0]
    subprocess.run(["bash", "-n"], input=command, text=True, check=True)

    spec = json.loads(batch_spec)
    assert spec["max_parallel"] == 5
    expected_ids = [
        f"{arm}-seed-{seed}" for seed in renderer.SEEDS for arm in renderer.ARMS
    ]
    assert [run["id"] for run in spec["runs"]] == expected_ids
    for run in spec["runs"]:
        arm, seed = run["id"].split("-seed-")
        argv = set(run["argv"])
        assert set(renderer.ARMS[arm]) <= argv
        assert {
            f"seed={seed}",
            "test_after_fit=false",
            "~datamodule.test",
            "~dataset.levels.2.uris.all",
            "~dataset.levels.2.uris.test",
            f"dataset.data_mapping={renderer.TRAIN_VAL_MAPPING}",
            f"+logger.tags.training_recipe_commit={source}",
            f"+logger.tags.training_base_commit={base}",
        } <= argv
        assert not any("mlflow-artifacts:" in value for value in argv)

    expected_blobs = {
        path: git(root, "rev-parse", f"{source}:{path}", text=True).strip()
        for path in renderer.RUNTIME_OVERLAY
    }
    diff = gzip.decompress(base64.b64decode(patch))
    assert b"not-runtime.txt" not in diff
    git(root, "checkout", "-q", "--detach", base)
    git(root, "apply", "--check", input=diff)
    git(root, "apply", input=diff)
    for path, digest in expected_blobs.items():
        assert git(root, "hash-object", path, text=True).strip() == digest
        assert f'test "$(git hash-object {path})" = {digest}' in command


@pytest.mark.parametrize("mig10", [False, True])
def test_h1_uses_only_published_l1_train_and_validation(committed_source, mig10):
    _, _, source = committed_source
    job = renderer.render(source, h1_cm5=True, mig10=mig10)
    assert job["metadata"]["name"] == renderer.H1_JOB_NAME
    container = job["spec"]["template"]["spec"]["containers"][0]
    gpu = "mig-1g.10gb" if mig10 else "mig-2g.24gb"
    assert container["resources"]["limits"][f"nvidia.com/{gpu}"] == 1
    for resources in container["resources"].values():
        assert ("ephemeral-storage" in resources) is not mig10
    assert ("activeDeadlineSeconds" in job["spec"]) is not mig10
    assert container["args"][4] == renderer.H1_OUTPUT
    assert tuple(container["args"][7:]) == renderer.H1_SPLIT_URIS
    spec = json.loads(container["args"][3])
    assert spec["max_parallel"] == 5
    assert len(spec["runs"]) == 12
    for run in spec["runs"]:
        assert {
            f"data/embedded={renderer.H1_CARD}",
            "ml.encoder.in_dim=1536",
            "test_after_fit=false",
            "~datamodule.test",
            "~dataset.levels.1.uris.test",
        } <= set(run["argv"])
        assert not any("dataset.levels.2" in value for value in run["argv"])


def test_mapping_filters_held_out_rows_before_passing_index_to_trainer(tmp_path):
    source = tmp_path / "original.csv"
    source.write_text(
        "split,path,mammaprint_index,unused\n"
        "train,/slides/first.svs,0.2,one\n"
        "test,/slides/blind.svs,SECRET,two\n"
        "val,/slides/third.svs,-0.5,three\n"
    )
    projected = tmp_path / "filtered.csv"
    command = [sys.executable, "-", str(source), str(projected)]
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(
            [*command, "0" * 64],
            input=renderer.MAPPING_PROJECTION,
            text=True,
            check=True,
        )
    assert not projected.exists()
    subprocess.run(
        [*command, hashlib.sha256(source.read_bytes()).hexdigest()],
        input=renderer.MAPPING_PROJECTION,
        text=True,
        check=True,
    )
    with projected.open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [
            {"path": "/slides/first.svs", "split": "train", "mammaprint_index": "0.2"},
            {"path": "/slides/third.svs", "split": "val", "mammaprint_index": "-0.5"},
        ]


def test_submit_checks_approval_and_passes_exact_bytes(tmp_path, monkeypatch):
    invoked = []
    monkeypatch.setattr(
        submitter.subprocess, "run", lambda *a, **k: invoked.append((a, k))
    )
    job = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": submitter.JOB_NAME,
            "namespace": submitter.NAMESPACE,
            "annotations": {submitter.TARGET_CONTEXT: submitter.CONTEXT},
        },
    }
    manifest = tmp_path / "job.json"
    payload = (json.dumps(job, indent=2) + "\n").encode()
    manifest.write_bytes(payload)
    approved_sha = hashlib.sha256(payload).hexdigest()
    with pytest.raises(ValueError, match="approved SHA-256"):
        submitter.submit(manifest, "0" * 64)
    job["metadata"]["namespace"] = "wrong-namespace"
    wrong = json.dumps(job).encode()
    manifest.write_bytes(wrong)
    with pytest.raises(ValueError, match="Expected Job"):
        submitter.submit(manifest, hashlib.sha256(wrong).hexdigest())
    assert not invoked

    manifest.write_bytes(payload)
    submitter.submit(manifest, approved_sha)
    assert invoked == [
        (
            (
                [
                    "kubectl",
                    "--context",
                    submitter.CONTEXT,
                    "--namespace",
                    submitter.NAMESPACE,
                    "create",
                    "-f",
                    "-",
                ],
            ),
            {"input": payload, "check": True},
        ),
    ]
