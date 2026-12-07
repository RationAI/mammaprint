import base64
import gzip
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from scripts.ml import render_e544_metadata_free_controls_job as renderer
from scripts.ml import run_e544_metadata_free_controls as worker
from scripts.ml.run_e492_nested_optimus_mitosis import base_scores


def test_original_folds_purge_families_and_replay_raw_ridge():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 7))
    y = x[:, 0] + 0.1 * rng.normal(size=30)
    folded = np.repeat(np.arange(1, 6), 6)
    family = np.arange(30)
    family[6] = family[0]

    predictions, audits = worker.fit(x, y, folded, family)
    gram = x @ x.T
    for fold in range(1, 6):
        held = np.flatnonzero(folded == fold)
        fit = np.flatnonzero((folded != fold) & ~np.isin(family, family[held]))
        reference = base_scores("l2", x, gram, y, fit, held)
        np.testing.assert_allclose(predictions[worker.RAW][held], reference, atol=1e-12)
    assert [row["family_purge_rows"] for row in audits] == [1, 1, 0, 0, 0]
    assert all(len(row["inner_folds"]) == 4 for row in audits)
    metrics, contrast = worker.aggregate(y, family, predictions, draws_count=20)
    assert contrast["delta_index_mae"] == (
        metrics[worker.GLOBAL]["index_mae"] - metrics[worker.RAW]["index_mae"]
    )


def test_raw_witness_rejects_misaligned_rows_and_changed_scores(tmp_path, monkeypatch):
    path = tmp_path / "witness.npz"
    ids, folds, raw = np.array(["a", "b"]), np.array([1, 2]), np.array([0.3, -0.5])
    np.savez(path, ids=ids, folds=folds, **{worker.RAW: raw})
    monkeypatch.setattr(
        worker, "RAW_WITNESS_SHA", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert worker.raw_witness_error(path, ids, folds, raw) == 0
    with pytest.raises(ValueError, match="witness changed"):
        worker.raw_witness_error(path, ids[::-1], folds, raw)
    with pytest.raises(ValueError, match="rowwise parity"):
        worker.raw_witness_error(path, ids, folds, raw + 0.01)


def test_render_contains_importable_worker_and_only_reviewed_mounts(tmp_path):
    job = renderer.render()
    spec = job["spec"]
    pod = spec["template"]["spec"]
    (container,) = pod["containers"]
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    assert "activeDeadlineSeconds" not in spec and "activeDeadlineSeconds" not in pod
    assert pod["volumes"][1] == {"name": "scratch", "emptyDir": {}}
    assert pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] is True
    assert container["resources"] == {
        "requests": {"cpu": "4", "memory": "6Gi"},
        "limits": {"cpu": "4", "memory": "6Gi"},
    }
    mounts = container["volumeMounts"][:-1]
    assert all(item["readOnly"] for item in mounts)
    assert {(item["mountPath"], item["subPath"]) for item in mounts} == set(
        renderer.MOUNTS.values()
    )
    payload = base64.b64decode(
        "".join(
            e["value"]
            for e in container["env"]
            if e["name"].startswith(renderer.PAYLOAD_ENV)
        )
    )
    assert (
        hashlib.sha256(payload).hexdigest()
        == job["metadata"]["annotations"][
            "mammaprint.rationai.org/source-payload-sha256"
        ]
    )
    for name, value in json.loads(gzip.decompress(payload)).items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    subprocess.run(
        [sys.executable, "-m", renderer.ENTRY, "--help"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
    )
