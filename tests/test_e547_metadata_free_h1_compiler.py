import base64
import gzip
import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from scripts.ml import render_e547_metadata_free_h1_compiler_job as renderer
from scripts.ml import run_e547_metadata_free_h1_compiler as worker


def test_metadata_free_affines_match_independent_primal_and_packets(tmp_path):
    rng = np.random.default_rng(42)
    h1 = rng.normal(size=(90, 8)).astype(np.float32)
    oof = rng.normal(size=len(h1))
    density = rng.gamma(3, 0.2, size=len(h1))
    target = -0.5 + 2 * oof + np.log1p(density) + rng.normal(0, 0.05, len(h1))
    x = h1.astype(np.float64)
    center = x.mean(axis=0)
    centered = x - center
    energy = np.square(centered).sum(axis=1).mean()
    weights = np.linalg.solve(
        centered.T @ centered + energy * np.eye(x.shape[1]),
        centered.T @ (target - target.mean()),
    )
    intercept = target.mean() - center @ weights
    published = (weights, intercept)
    heads, checks = worker.compile_heads(h1, target, density, oof, published)
    assert max(checks.values()) < 1e-10
    assert set(heads) == worker.HEAD_FIELDS
    for arm, uses_density in (("h1", False), ("h1_fcos", True)):
        design = np.column_stack((np.ones(len(oof)), oof))
        if uses_density:
            design = np.column_stack((design, np.log1p(density)))
        beta = np.linalg.solve(design.T @ design, design.T @ target)
        estimate = x @ heads[f"{arm}_weights"] + heads[f"{arm}_intercept"]
        expected = beta[0] + beta[1] * (x @ weights + intercept)
        if uses_density:
            assert heads[f"{arm}_log_density_weight"] == pytest.approx(beta[2])
            estimate += heads[f"{arm}_log_density_weight"] * np.log1p(density)
            expected += beta[2] * np.log1p(density)
        np.testing.assert_allclose(estimate, expected, rtol=0, atol=1e-10)
    first = worker.checked_packet(tmp_path / "first", heads)
    second, _ = worker.compile_heads(h1, target, density, oof, published)
    assert first == worker.checked_packet(tmp_path / "second", second)
    assert (tmp_path / "first" / "heads.npz").stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match="comparator"):
        worker.compile_heads(h1, target, density, oof, (weights + 0.01, intercept))


def embedded_sources(container, annotations):
    parts = [
        env["value"]
        for env in container["env"]
        if env["name"].startswith(renderer.PAYLOAD_ENV)
    ]
    raw = base64.b64decode("".join(parts), validate=True)
    assert (
        hashlib.sha256(raw).hexdigest()
        == annotations["mammaprint.rationai.org/source-payload-sha256"]
    )
    return json.loads(gzip.decompress(raw))


def test_manifest_matches_e533_read_scope_and_packaged_worker_starts(tmp_path):
    evidence = renderer.ROOT / "outputs/experiment-overview/evidence"
    reviewed = json.loads(
        (evidence / "e533-training-head-compiler-job-20261207.json").read_bytes()
    )
    job = renderer.render()
    manifest = evidence / "e547-metadata-free-h1-compiler.job.json"
    assert manifest.read_text() == json.dumps(job, indent=2) + "\n"
    annotations = job["metadata"]["annotations"]
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    assert annotations["mammaprint.rationai.org/target-context"] == "kubas-cluster"
    spec = job["spec"]
    pod = spec["template"]["spec"]
    (container,) = pod["containers"]
    original_pod = reviewed["spec"]["template"]["spec"]
    (original_container,) = original_pod["containers"]
    assert container["volumeMounts"] == original_container["volumeMounts"]
    assert pod["volumes"][0] == original_pod["volumes"][0]
    assert pod["volumes"][1] == {"name": "scratch", "emptyDir": {}}
    assert "activeDeadlineSeconds" not in spec and "activeDeadlineSeconds" not in pod
    assert spec["backoffLimit"] == 0 and not pod["automountServiceAccountToken"]
    assert container["resources"] == {
        mode: {"cpu": "4", "memory": "6Gi"} for mode in ("requests", "limits")
    }
    assert "2>/scratch/worker/e547.private.stderr" in container["args"][0]
    sources = embedded_sources(container, annotations)
    original_sources = embedded_sources(
        original_container, reviewed["metadata"]["annotations"]
    )
    assert set(sources) - set(original_sources) == {
        renderer.ENTRY.replace(".", "/") + ".py"
    }
    assert all(sources[name] == content for name, content in original_sources.items())
    for member, content in sources.items():
        path = tmp_path / member
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    check = subprocess.run(
        [sys.executable, "-m", renderer.ENTRY, "--help"],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )
    assert b"--config" in check.stdout and b"--scratch" in check.stdout
