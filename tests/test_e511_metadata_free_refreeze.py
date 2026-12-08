import base64
import gzip
import hashlib
import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.ml import render_e511_metadata_free_refreeze_job as renderer
from scripts.ml import run_e511_independent as scorer
from scripts.ml import run_e511_metadata_free_refreeze as worker
from scripts.ml.evaluate_e511_three_arm_endpoints import ARMS


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def npz_bytes(**arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def heads(rng):
    return {
        "l2_weights": rng.normal(size=2560) * 0.01,
        "l2_intercept": np.float64(0.05),
        "h1_weights": rng.normal(size=1536) * 0.01,
        "h1_intercept": np.float64(-0.02),
        "h1_fcos_weights": rng.normal(size=1536) * 0.01,
        "h1_fcos_intercept": np.float64(0.03),
        "h1_fcos_log_density_weight": np.float64(0.2),
    }


def stage_freeze(path, rng, *, scope=worker.SCOPE, cutoffs=(0.15, 0.16, 0.17)):
    arrays = heads(rng)
    bundle = npz_bytes(**arrays)
    (path / "three-arm-heads.npz").write_bytes(bundle)
    manifest = json.dumps(
        {
            "experiment": "E511",
            "scope": scope,
            "metadata_inputs": "none",
            "training_slides": 1428,
            "test_rows_opened": 0,
            "external_rows_opened": 0,
            "head_bundle_sha256": sha(bundle),
            "selection_thresholds": {
                "absolute_score_thresholds": dict(zip(ARMS, cutoffs, strict=True))
            },
        }
    ).encode()
    (path / "manifest.json").write_bytes(manifest)
    return arrays, sha(manifest)


def write_features(path, rng, n=6, **extra):
    fields = {
        "ids": np.array([f"p{i}" for i in range(n)]),
        "l2": rng.normal(size=(n, 2560)),
        "h1": rng.normal(size=(n, 1536)),
        "density": rng.uniform(0, 5, size=n),
    } | extra
    raw = npz_bytes(**fields)
    (path / "features.npz").write_bytes(raw)
    return fields, sha(raw)


def run_score(path, freeze_sha, feature_sha):
    output = path / "scores.npz"
    with redirect_stdout(io.StringIO()) as captured:
        scorer.score(
            SimpleNamespace(
                freeze=path,
                freeze_sha256=freeze_sha,
                features=path / "features.npz",
                features_sha256=feature_sha,
                output=output,
            )
        )
    return output, json.loads(captured.getvalue())


def test_metadata_free_scoring_needs_no_format_or_year_and_seals_cutoffs(tmp_path):
    rng = np.random.default_rng(1)
    arrays, freeze_sha = stage_freeze(tmp_path, rng)
    fields, feature_sha = write_features(tmp_path, rng)
    output, summary = run_score(tmp_path, freeze_sha, feature_sha)
    assert summary["freeze_scope"] == worker.SCOPE
    assert "unseen_format" not in summary and "unseen_year" not in summary
    log_density = np.log1p(fields["density"])
    expected = (
        fields["l2"] @ arrays["l2_weights"] + arrays["l2_intercept"],
        fields["h1"] @ arrays["h1_weights"] + arrays["h1_intercept"],
        fields["h1"] @ arrays["h1_fcos_weights"]
        + arrays["h1_fcos_intercept"]
        + arrays["h1_fcos_log_density_weight"] * log_density,
    )
    with np.load(output, allow_pickle=False) as scores:
        assert set(scores.files) == {"ids", "cutoffs", *ARMS}
        for arm, values in zip(ARMS, expected, strict=True):
            np.testing.assert_allclose(scores[arm], values, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(scores["cutoffs"], [0.15, 0.16, 0.17])


def test_metadata_free_scorer_rejects_format_and_year_inputs(tmp_path):
    rng = np.random.default_rng(2)
    _, freeze_sha = stage_freeze(tmp_path, rng)
    _, feature_sha = write_features(
        tmp_path,
        rng,
        formats=np.array(["mrxs"] * 6),
        years=np.array([2023] * 6),
    )
    with pytest.raises(ValueError, match="input schema"):
        run_score(tmp_path, freeze_sha, feature_sha)


def test_metadata_free_scorer_needs_cutoffs_for_every_arm(tmp_path):
    rng = np.random.default_rng(3)
    stage_freeze(tmp_path, rng)
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    del manifest["selection_thresholds"]["absolute_score_thresholds"][ARMS[0]]
    raw = json.dumps(manifest).encode()
    (tmp_path / "manifest.json").write_bytes(raw)
    _, feature_sha = write_features(tmp_path, rng)
    with pytest.raises(ValueError, match="cutoff per arm"):
        run_score(tmp_path, sha(raw), feature_sha)


def test_original_freeze_still_requires_format_and_year(tmp_path):
    rng = np.random.default_rng(4)
    stage_freeze(tmp_path, rng, scope="development_training_only_head_freeze")
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    manifest.pop("metadata_inputs")
    raw = json.dumps(manifest).encode()
    (tmp_path / "manifest.json").write_bytes(raw)
    _, feature_sha = write_features(tmp_path, rng)
    with pytest.raises(ValueError, match="input schema"):
        run_score(tmp_path, sha(raw), feature_sha)


def test_evaluate_uses_the_sealed_metadata_free_cutoffs(tmp_path):
    rng = np.random.default_rng(5)
    n = 80
    ids = np.array([f"p{i}" for i in range(n)])
    target = rng.uniform(-0.6, 0.6, size=n)
    arms = {arm: target + rng.normal(0, 0.2, size=n) for arm in ARMS}
    cutoffs = np.array([0.05, 0.10, 0.15])
    scores = tmp_path / "scores.npz"
    scores.write_bytes(npz_bytes(ids=ids, cutoffs=cutoffs, **arms))
    outcomes = tmp_path / "outcomes.npz"
    outcomes.write_bytes(npz_bytes(ids=ids[::-1], target=target[::-1]))
    output = tmp_path / "aggregate.json"
    scorer.endpoints(
        SimpleNamespace(
            scores=scores,
            scores_sha256=sha(scores.read_bytes()),
            outcomes=outcomes,
            outcomes_sha256=sha(outcomes.read_bytes()),
            output=output,
        )
    )
    result = json.loads(output.read_text())
    assert result["freeze_scope"] == worker.SCOPE
    for arm, cutoff in zip(ARMS, cutoffs, strict=True):
        assert result["fixed_numeric_cutoffs"][arm]["answered"] == int(
            (np.abs(arms[arm]) >= cutoff).sum()
        )
        assert result["frozen_cutoffs"][arm] == cutoff


def test_fixed_margin_keeps_exact_coverage_and_refuses_boundary_ties():
    scores = np.array([0.9, -0.8, 0.7, -0.6, 0.5, 0.1])
    assert worker.fixed_margin(scores, 3) == 0.7
    with pytest.raises(ValueError, match="tie"):
        worker.fixed_margin(np.array([0.9, 0.5, -0.5, 0.1]), 2)


def test_compile_all_matches_independent_primal_and_is_deterministic():
    rng = np.random.default_rng(6)
    n, d = 90, 8
    h1 = rng.normal(size=(n, d)).astype(np.float32)
    l2 = rng.normal(size=(n, 5)).astype(np.float32)
    oof = rng.normal(size=n)
    density = rng.gamma(3, 0.2, size=n)
    target = -0.5 + 2 * oof + np.log1p(density) + rng.normal(0, 0.05, n)
    x = h1.astype(np.float64)
    center = x.mean(axis=0)
    centred = x - center
    energy = np.square(centred).sum(axis=1).mean()
    weights = np.linalg.solve(
        centred.T @ centred + energy * np.eye(d), centred.T @ (target - target.mean())
    )
    published = (weights, target.mean() - center @ weights)
    data = SimpleNamespace(
        features={worker.e526.H1_KEY: h1, "l2": l2}, target=target, density=density
    )
    first, checks = worker.compile_all(data, oof, published)
    second, _ = worker.compile_all(data, oof, published)
    assert set(first) == set(worker.HEAD_FIELDS)
    assert all(np.array_equal(first[k], second[k]) for k in first)
    assert max(checks.values()) < 1e-9
    design = np.column_stack((np.ones(n), oof, np.log1p(density)))
    beta = np.linalg.solve(design.T @ design, design.T @ target)
    estimate = (
        x @ first["h1_fcos_weights"]
        + first["h1_fcos_intercept"]
        + first["h1_fcos_log_density_weight"] * np.log1p(density)
    )
    expected = beta[0] + beta[1] * (x @ published[0] + published[1])
    expected += beta[2] * np.log1p(density)
    np.testing.assert_allclose(estimate, expected, rtol=0, atol=1e-9)


def test_write_freeze_is_private_round_trips_and_refuses_overwrite(tmp_path):
    rng = np.random.default_rng(7)
    arrays = heads(rng)
    target = tmp_path / "freeze"
    manifest, manifest_sha = worker.write_freeze(target, arrays, {"experiment": "E511"})
    assert sha((target / "manifest.json").read_bytes()) == manifest_sha
    assert manifest["head_bundle_sha256"] == sha(
        (target / "three-arm-heads.npz").read_bytes()
    )
    assert target.stat().st_mode & 0o077 == 0
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in target.iterdir())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["freeze"]
    with pytest.raises(ValueError, match="new child"):
        worker.write_freeze(target, arrays, {"experiment": "E511"})


def embedded_sources(container, annotations):
    parts = [
        env["value"]
        for env in container["env"]
        if env["name"].startswith(renderer.PAYLOAD_ENV)
    ]
    raw = base64.b64decode("".join(parts), validate=True)
    assert sha(raw) == annotations["mammaprint.rationai.org/source-payload-sha256"]
    return json.loads(gzip.decompress(raw))


def test_manifest_scope_resources_and_packaged_worker_starts(tmp_path):
    job = renderer.render()
    manifest = (
        renderer.ROOT
        / "outputs/experiment-overview/evidence/e511-metadata-free-refreeze.job.json"
    )
    assert manifest.read_text() == json.dumps(job, indent=2) + "\n"
    annotations = job["metadata"]["annotations"]
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    assert annotations["mammaprint.rationai.org/target-context"] == "kubas-cluster"
    spec = job["spec"]
    pod = spec["template"]["spec"]
    (container,) = pod["containers"]
    assert "activeDeadlineSeconds" not in spec and "activeDeadlineSeconds" not in pod
    assert pod["volumes"][1] == {"name": "scratch", "emptyDir": {}}
    assert "ephemeral-storage" not in json.dumps(container["resources"])
    assert container["resources"] == {
        mode: {"cpu": "4", "memory": "6Gi"} for mode in ("requests", "limits")
    }
    assert "nvidia.com/gpu" not in json.dumps(container["resources"])
    assert spec["backoffLimit"] == 0 and not pod["automountServiceAccountToken"]
    writable = [m for m in container["volumeMounts"] if not m.get("readOnly")]
    assert writable == [
        {
            "name": "results",
            "mountPath": renderer.OUT_MOUNT,
            "subPath": renderer.e492.PROJECT,
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    assert "2>/scratch/worker/e554.private.stderr" in container["args"][0]
    assert (
        f"--output {renderer.OUT_MOUNT}/{renderer.OUTPUT_NAME}" in container["args"][0]
    )
    sources = embedded_sources(container, annotations)
    assert renderer.ENTRY.replace(".", "/") + ".py" in sources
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
    assert b"--output" in check.stdout and b"--scratch" in check.stdout


def test_h1_heads_must_match_the_pinned_e547_packet(tmp_path, monkeypatch):
    rng = np.random.default_rng(8)
    h1_only = {
        name: np.asarray(value)
        for name, value in heads(rng).items()
        if name in worker.e547.HEAD_FIELDS
    }
    with_l2 = {"l2_weights": np.zeros(3), "l2_intercept": np.float64(0)} | h1_only
    expected = sha(_packet(tmp_path / "reference", h1_only))
    monkeypatch.setattr(worker, "E547_PACKET_SHA256", expected)
    assert worker.verify_e547_packet(with_l2, tmp_path / "check") == expected
    monkeypatch.setattr(worker, "E547_PACKET_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="E547 packet"):
        worker.verify_e547_packet(with_l2, tmp_path / "again")


def _packet(folder, values):
    return worker.e547.checked_packet(folder, values)
