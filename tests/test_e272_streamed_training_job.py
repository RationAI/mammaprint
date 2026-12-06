"""Verify the immutable low-scratch fallback's reviewed Kubernetes scope."""

import base64
import gzip
import hashlib
import json
import subprocess

import pytest

from scripts.ml import render_e251_cluster_fit_job as fit
from scripts.ml import render_e272_streamed_training_job as renderer
from scripts.ml import stream_e268_training_cluster_features as stream
from scripts.ml.render_magnification_mask_screen_jobs import CONFIG_NAME, CONTEXT, IMAGE


def test_exact_fallback_manifest_pins_the_scope_and_worker():
    job = renderer.render()
    assert job == renderer.render()
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    annotations = job["metadata"]["annotations"]
    prefix = "mammaprint.rationai.org/"
    assert annotations[prefix + "target-context"] == CONTEXT
    assert annotations[prefix + "accepted-artifact-bytes"] == str(
        2 * stream.ORIGINAL_SOURCE_BYTES
    )
    assert job["spec"]["backoffLimit"] == 0
    assert "activeDeadlineSeconds" not in job["spec"]
    pod = job["spec"]["template"]["spec"]
    assert pod["volumes"][1]["emptyDir"] == {}
    container = pod["containers"][0]
    assert container["image"] == IMAGE
    assert container["resources"] == {
        "requests": renderer.REQUESTS,
        "limits": renderer.LIMITS,
    }
    mounts = container["volumeMounts"]
    assert len(mounts) == 4
    assert all(mount["readOnly"] for mount in mounts[:2])
    assert [mount["subPath"] for mount in mounts[:2]] == [
        path for _, path in renderer.SOURCE_MOUNTS
    ]
    assert mounts[2]["subPath"] == renderer.OUT_SUBPATH
    assert mounts[2]["mountPath"] == renderer.OUT_MOUNT
    assert renderer.CACHE_SUBPATH != fit.CACHE_SUBPATH
    assert renderer.CACHE_SUBPATH.startswith(renderer.OUT_SUBPATH + "/")
    environment = {entry["name"]: entry["value"] for entry in container["env"]}
    assert environment["MLFLOW_TRACKING_URI"] == stream.TRACKING_URI
    assert environment["CUDA_VISIBLE_DEVICES"] == ""
    payload = base64.b64decode(environment["MAMMAPRINT_MASK_SCREEN_PAYLOAD"])
    assert (
        hashlib.sha256(payload).hexdigest()
        == annotations[prefix + "source-payload-sha256"]
    )
    contents = json.loads(gzip.decompress(payload))
    assert set(contents) == {*renderer.PACKAGE, CONFIG_NAME}
    assert not any(
        name.endswith((".parquet", ".ckpt", ".csv", ".npz")) for name in contents
    )
    for path, digest in renderer.REVIEWED_PINS.items():
        packaged = contents[CONFIG_NAME if path == renderer.SOURCE_LOCK else path]
        assert hashlib.sha256(packaged.encode()).hexdigest() == digest
    subprocess.run(["bash", "-n"], input=container["args"][0], text=True, check=True)
    subprocess.run(["bash", "-n"], input=renderer.PROTECTED, text=True, check=True)


def test_changed_reviewed_worker_pin_prevents_render(monkeypatch):
    changed = renderer.REVIEWED_PINS | {renderer.WORKER_PATH: "0" * 64}
    monkeypatch.setattr(renderer, "REVIEWED_PINS", changed)
    with pytest.raises(ValueError, match="differs from the E268-reviewed source"):
        renderer.render()
