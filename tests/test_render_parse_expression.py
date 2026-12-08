import base64
import gzip
import hashlib
import json
import re
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.preprocessing import run_parse_expression as renderer


def arguments(**overrides):
    values = {
        "context": "kubas-cluster",
        "namespace": "rationai-jobs-ns",
        "job_name": "mammaprint-e552-parse-expression-l1-cm5-a40",
        "gpu": "A40",
        "source_commit": "a" * 40,
        "helpers_commit": "b" * 40,
        "limit": 0,
        "run_id": None,
        "batch_size": 256,
        "workers": 8,
        "cpus": 24,
        "memory": "64Gi",
        "image": renderer.IMAGE,
    }
    return Namespace(**{**values, **overrides})


def fake_overlay():
    with patch.object(
        renderer, "read_file", side_effect=lambda path, commit: f"# {path}\n"
    ):
        return renderer.overlay("a" * 40, "b" * 40)


def walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def test_manifest_follows_cluster_rules_and_pins_inputs():
    files = fake_overlay()
    manifest = renderer.job(arguments(), files)
    keys = set(walk(manifest))
    assert not {"activeDeadlineSeconds", "ephemeral-storage"} & keys
    assert manifest["metadata"]["namespace"] == "rationai-jobs-ns"
    assert (
        manifest["metadata"]["annotations"]["mammaprint/cluster-context"]
        == "kubas-cluster"
    )
    pod = manifest["spec"]["template"]["spec"]
    assert manifest["spec"]["backoffLimit"] == 0
    assert pod["nodeSelector"] == {"nvidia.com/gpu.product": "NVIDIA-A40"}
    volumes = {v["name"]: v for v in pod["volumes"]}
    assert volumes["scratch"] == {"name": "scratch", "emptyDir": {}}  # no size limit
    assert volumes["shm"]["emptyDir"]["medium"] == "Memory"
    (container,) = pod["containers"]
    assert container["resources"]["requests"] == container["resources"]["limits"]
    assert container["resources"]["limits"] == {
        "cpu": "24", "memory": "64Gi", "nvidia.com/gpu": 1,
    }  # fmt: skip
    assert container["image"].startswith("cerit.io/rationai/base@sha256:")
    mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
    assert all(m["readOnly"] for p, m in mounts.items() if p.startswith("/mnt/"))
    assert "/scratch" in mounts and "readOnly" not in mounts["/scratch"]
    env = {e["name"] for e in container["env"]}
    assert "HF_TOKEN" not in env and {"MLFLOW_TRACKING_URI", "VCS_USER"} <= env
    script = container["command"][2]
    assert f"--selection-run-id {renderer.CM5_SELECTION_RUN}" in script
    assert f"--selection-digest {renderer.CM5_SELECTION_DIGEST}" in script
    assert f"git checkout --detach {renderer.BASE}" in script
    assert "--limit" not in script and "--run-id" not in script
    assert renderer.MODEL_REVISION == "9597738d37bda77c615034ce8873b4332be4aa3c"
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_pilot_and_resume_flags_reach_the_worker_command():
    files = fake_overlay()
    script = renderer.job(arguments(limit=16, run_id="f" * 32), files)["spec"][
        "template"
    ]["spec"]["containers"][0]["command"][2]
    assert "--limit 16" in script and f"--run-id {'f' * 32}" in script
    with pytest.raises(ValueError, match="DNS-1123"):
        renderer.job(arguments(job_name="Bad_Name"), files)


def test_overlay_payload_round_trips_with_verified_digests(tmp_path):
    files = fake_overlay()
    script = renderer.job(arguments(), files)["spec"]["template"]["spec"]["containers"][
        0
    ]["command"][2]
    payload = re.search(r"printf '%s' (\S+) \| base64", script).group(1).strip("'")
    document = gzip.decompress(base64.b64decode(payload))
    assert json.loads(document) == files
    (tmp_path / "overlay.json").write_bytes(document)
    code = renderer.APPLY_OVERLAY.replace(
        "/scratch/overlay.json", str(tmp_path / "overlay.json")
    )
    subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, check=True)
    for path, entry in files.items():
        written = (tmp_path / path).read_bytes()
        assert hashlib.sha256(written).hexdigest() == entry["sha256"]
    files["preprocessing/parse_expression.py"]["sha256"] = "0" * 64
    (tmp_path / "overlay.json").write_text(json.dumps(files))
    failed = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path)
    assert failed.returncode != 0


def test_overlay_covers_every_repository_module_the_worker_imports():
    source = (Path(renderer.ROOT) / "preprocessing" / "parse_expression.py").read_text()
    imported = set(re.findall(r"from (preprocessing\.\w+) import", source))
    imported |= {
        "preprocessing.reembed_l1_dataset",  # imported inside run()
    }
    helper_modules = {
        p.removesuffix(".py").replace("/", ".")
        for p in renderer.HELPER_FILES + renderer.WORKER_FILES
        if p.endswith(".py")
    }
    assert imported <= helper_modules
    # Helpers import each other; their own imports must also be shipped.
    for path in renderer.HELPER_FILES:
        text = (Path(renderer.ROOT) / path).read_text()
        for module in re.findall(r"^from (preprocessing\.\w+) import", text, re.M):
            assert (
                module in helper_modules or module == "preprocessing.tile_augmentation"
            ), (
                path,
                module,
            )


def test_draft_mode_reads_worker_files_from_the_working_tree(tmp_path):
    files = renderer.overlay(None, "HEAD")
    worker = (Path(renderer.ROOT) / renderer.GENE_SUBSET).read_text()
    assert files[renderer.GENE_SUBSET]["text"] == worker
    assert set(files) == set(renderer.HELPER_FILES) | set(renderer.WORKER_FILES)
