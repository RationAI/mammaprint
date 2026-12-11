"""Offline unit tests for prepared fast CPU H-optimus-1 experiments."""

from __future__ import annotations

import base64
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.ml.fit_optimus_l1_benchmark import dual_predictions
from scripts.ml.render_magnification_mask_screen_jobs import CONFIG_NAME, PAYLOAD_ENV
from scripts.ml.render_e569_h1_p95_max_pooling_job import (
    render as render_e569_job,
)
from scripts.ml.render_e570_h1_tile_sd_pooling_job import (
    render as render_e570_job,
)
from scripts.ml.render_e593_h1_pairwise_ranking_job import (
    render as render_e593_job,
)
from scripts.ml.render_e627_h1_format_alignment_job import (
    render as render_e627_job,
)
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import (
    render as render_e628_job,
)
from scripts.ml.run_e569_h1_p95_max_pooling import (
    nested_block_ridge_predict,
    pool_bag_statistics,
    standardize_blocks,
)
from scripts.ml.run_e570_h1_tile_sd_pooling import (
    build_arm_blocks,
    nested_arm_predict,
    pool_mean_and_sd,
)
from scripts.ml.run_e593_h1_pairwise_ranking import (
    fit_adam_trajectory,
    harrell_c_index,
    linear_objective_and_grad,
    pairwise_rank_loss_and_grad,
    scale_features,
    select_epochs_and_predict,
)
from scripts.ml.run_e627_h1_format_alignment import (
    fit_and_apply_alignment,
    ridge_predict_partition,
    score_partition_arms,
)
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    fit_prototype_model,
    gram_ridge_with_inner_fcos,
    nested_tuned_block_ridge_with_fcos,
    weighted_panther_proto_block,
)

ROOT = Path(__file__).resolve().parents[1]


def assert_job_policy_compliant(job: dict, *, expect_mlflow: bool = False) -> None:
    """Verify AGENTS.md cluster Job rules on a rendered Kubernetes Job manifest."""
    assert job["apiVersion"] == "batch/v1"
    assert job["kind"] == "Job"
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    spec = job["spec"]
    assert "activeDeadlineSeconds" not in spec
    pod = spec["template"]["spec"]
    assert "activeDeadlineSeconds" not in pod
    for volume in pod["volumes"]:
        if "emptyDir" in volume:
            assert "sizeLimit" not in volume["emptyDir"]
    container = pod["containers"][0]
    for section in ("requests", "limits"):
        assert "ephemeral-storage" not in container["resources"][section]
    mount_paths = {m["mountPath"] for m in container["volumeMounts"]}
    assert "/scratch" in mount_paths
    env_names = {entry["name"] for entry in container["env"]}
    if expect_mlflow:
        assert "MLFLOW_TRACKING_URI" in env_names
    else:
        assert "MLFLOW_TRACKING_URI" not in env_names


def assert_payload_contains_entry(job: dict, entry_path: str) -> dict[str, str]:
    """Decode the job's gzip/base64 worker payload and confirm the entry module is packed."""
    env = {
        item["name"]: item["value"]
        for item in job["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    raw = gzip.decompress(base64.b64decode(env[PAYLOAD_ENV], validate=True))
    files = json.loads(raw)
    assert entry_path in files
    assert CONFIG_NAME in files
    return files


def test_e593_pairwise_rank_and_linear_gradients_match_finite_diff() -> None:
    rng = np.random.default_rng(17)
    z = rng.normal(size=(36, 10))
    y = rng.normal(size=36)
    y[3] = y[2]  # Include an exact tie to verify ties are excluded.
    w = rng.normal(size=10) * 0.2
    b = -0.07

    pred = z @ w + b
    _, g_pred = pairwise_rank_loss_and_grad(pred, y, tau=0.1)
    eps = 1e-6
    g_pred_num = np.zeros_like(pred)
    for i in range(len(pred)):
        pp = pred.copy()
        pm = pred.copy()
        pp[i] += eps
        pm[i] -= eps
        lp, _ = pairwise_rank_loss_and_grad(pp, y, tau=0.1)
        lm, _ = pairwise_rank_loss_and_grad(pm, y, tau=0.1)
        g_pred_num[i] = (lp - lm) / (2 * eps)
    np.testing.assert_allclose(g_pred, g_pred_num, atol=1e-7, rtol=1e-6)

    _, gw, gb = linear_objective_and_grad(z, y, w, b, include_rank=True)
    gw_num = np.zeros_like(w)
    for j in range(len(w)):
        wp = w.copy()
        wm = w.copy()
        wp[j] += eps
        wm[j] -= eps
        lp, _, _ = linear_objective_and_grad(z, y, wp, b, include_rank=True)
        lm, _, _ = linear_objective_and_grad(z, y, wm, b, include_rank=True)
        gw_num[j] = (lp - lm) / (2 * eps)
    lp, _, _ = linear_objective_and_grad(z, y, w, b + eps, include_rank=True)
    lm, _, _ = linear_objective_and_grad(z, y, w, b - eps, include_rank=True)
    gb_num = (lp - lm) / (2 * eps)
    np.testing.assert_allclose(gw, gw_num, atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(gb, gb_num, atol=1e-7, rtol=1e-6)


def test_e593_mse_adam_reproduces_closed_form_e563_ridge() -> None:
    rng = np.random.default_rng(42)
    basis = rng.normal(size=(260, 24))
    proj = rng.normal(size=(24, 128)) / np.sqrt(24)
    x = basis @ proj + 0.08 * rng.normal(size=(260, 128))
    w_true = rng.normal(size=128) / np.sqrt(128)
    y = 0.4 * (x @ w_true) + 0.15 * rng.normal(size=260)

    fit_idx = np.arange(200)
    held_idx = np.arange(200, 260)
    gram = x @ x.T
    dual_held, *_ = dual_predictions(gram, y, fit_idx, held_idx, np.array([1.0]))
    dual_held = dual_held[:, 0]

    z_fit, z_held = scale_features(x[fit_idx], x[held_idx], "e563_energy")
    w_hat, b_hat, _ = fit_adam_trajectory(
        z_fit,
        y[fit_idx],
        include_rank=False,
        alpha=1.0,
        lr=1e-3,
        max_epochs=1200,
        eval_every=1200,
    )
    adam_held = z_held @ w_hat + b_hat
    corr = float(np.corrcoef(dual_held, adam_held)[0, 1])
    assert corr >= 0.9999
    assert float(np.max(np.abs(dual_held - adam_held))) < 5e-3


def test_e593_harrell_c_index_and_select_epochs_smoke() -> None:
    assert harrell_c_index(np.array([-0.5, 0.0, 0.5]), np.array([0.1, 0.2, 0.3])) == 1.0
    assert harrell_c_index(np.array([-0.5, 0.0, 0.5]), np.array([0.3, 0.2, 0.1])) == 0.0

    rng = np.random.default_rng(7)
    n_train, d = 80, 24
    x = rng.normal(size=(n_train, d))
    w_true = rng.normal(size=d) / np.sqrt(d)
    y = 0.5 * (x @ w_true) + 0.15 * rng.normal(size=n_train)
    folds = np.arange(n_train) % 5
    families = np.array([f"tf{i}" for i in range(n_train)])
    fit_idx = np.flatnonzero(folds != 0)
    held_idx = np.flatnonzero(folds == 0)

    for scaling in ("e563_energy", "zscore_energy"):
        for include_rank in (False, True):
            preds, info = select_epochs_and_predict(
                x,
                y,
                families,
                folds,
                fit_idx,
                held_idx,
                scaling=scaling,
                include_rank=include_rank,
                max_epochs=60,
                eval_every=20,
            )
            assert preds.shape == (len(held_idx),)
            assert np.isfinite(preds).all()
            assert info["selected_epoch"] in {20, 40, 60}
            assert np.isfinite(info["inner_cv_loss"])


def test_e593_rendered_manifest_policy_and_parity() -> None:
    job = render_e593_job()
    assert_job_policy_compliant(job, expect_mlflow=False)
    assert_payload_contains_entry(job, "scripts/ml/run_e593_h1_pairwise_ranking.py")
    committed = json.loads(
        (
            ROOT
            / "outputs/experiment-overview/evidence/e593-h1-pairwise-ranking.job.json"
        ).read_text(encoding="utf-8")
    )
    assert job == committed


def test_e627_alignment_transforms_are_exact_and_fold_honest() -> None:
    rng = np.random.default_rng(123)
    n_fit, n_held, d = 240, 60, 32
    fmt_fit = np.array(["mrxs"] * 180 + ["tiff"] * 60, dtype="<U4")
    fmt_held = np.array(["mrxs"] * 45 + ["tiff"] * 15, dtype="<U4")

    x_fit = rng.normal(size=(n_fit, d))
    x_held = rng.normal(size=(n_held, d))
    shift = rng.normal(scale=1.5, size=d)
    scale = rng.uniform(0.5, 2.0, size=d)
    x_fit[fmt_fit == "tiff"] = x_fit[fmt_fit == "tiff"] * scale + shift
    x_held[fmt_held == "tiff"] = x_held[fmt_held == "tiff"] * scale + shift

    for method in ("mean", "mean_std", "coral_pca64"):
        xf, xh, diag = fit_and_apply_alignment(x_fit, fmt_fit, x_held, fmt_held, method)
        # MRXS rows must be untouched.
        np.testing.assert_allclose(xf[fmt_fit == "mrxs"], x_fit[fmt_fit == "mrxs"])
        np.testing.assert_allclose(xh[fmt_held == "mrxs"], x_held[fmt_held == "mrxs"])
        # Fit-fold TIFF mean must match fit-fold MRXS mean.
        np.testing.assert_allclose(
            xf[fmt_fit == "tiff"].mean(axis=0),
            xf[fmt_fit == "mrxs"].mean(axis=0),
            atol=1e-10,
        )
        # Fold-honesty: perturbing held-out features cannot alter xf.
        x_held_alt = x_held + 10.0
        xf_alt, _, _ = fit_and_apply_alignment(
            x_fit, fmt_fit, x_held_alt, fmt_held, method
        )
        np.testing.assert_array_equal(xf, xf_alt)
        assert diag["mean_shift_l2"] > 0.0


def test_e627_alignment_closes_synthetic_tiff_mae_gap() -> None:
    rng = np.random.default_rng(2026)
    n_fit, n_held, d = 300, 100, 48
    fmt_fit = np.array(["mrxs"] * 220 + ["tiff"] * 80, dtype="<U4")
    fmt_held = np.array(["mrxs"] * 70 + ["tiff"] * 30, dtype="<U4")
    x_fit_clean = rng.normal(size=(n_fit, d))
    x_held_clean = rng.normal(size=(n_held, d))
    w_true = rng.normal(size=d) / np.sqrt(d)
    y_fit = 0.6 * (x_fit_clean @ w_true) + 0.05 * rng.normal(size=n_fit)
    y_held = 0.6 * (x_held_clean @ w_true) + 0.05 * rng.normal(size=n_held)

    # Inject a systematic TIFF mean shift partially aligned with w_true.
    shift = 2.0 * w_true + 0.5 * rng.normal(size=d) / np.sqrt(d)
    x_fit = x_fit_clean.copy()
    x_held = x_held_clean.copy()
    x_fit[fmt_fit == "tiff"] += shift
    x_held[fmt_held == "tiff"] += shift

    _, base_held = ridge_predict_partition(x_fit, y_fit, x_held)
    preds, _ = score_partition_arms(
        x_fit, y_fit, fmt_fit, x_held, fmt_held, np.random.default_rng(9)
    )
    tiff_mask = fmt_held == "tiff"
    base_tiff_mae = float(np.mean(np.abs(y_held[tiff_mask] - base_held[tiff_mask])))
    mean_tiff_mae = float(
        np.mean(np.abs(y_held[tiff_mask] - preds["format_mean_align"][tiff_mask]))
    )
    perm_tiff_mae = float(
        np.mean(np.abs(y_held[tiff_mask] - preds["format_permuted_control"][tiff_mask]))
    )
    assert mean_tiff_mae < base_tiff_mae * 0.5
    assert mean_tiff_mae < perm_tiff_mae * 0.5


def test_e627_rendered_manifest_policy_and_parity() -> None:
    job = render_e627_job()
    assert_job_policy_compliant(job, expect_mlflow=False)
    assert_payload_contains_entry(job, "scripts/ml/run_e627_h1_format_alignment.py")
    committed = json.loads(
        (
            ROOT
            / "outputs/experiment-overview/evidence/e627-h1-format-alignment.job.json"
        ).read_text(encoding="utf-8")
    )
    assert job == committed


def _write_embedding_bag(
    path: Path,
    embeddings: np.ndarray,
    *,
    residual_overlap: np.ndarray | None = None,
    epithelium_overlap: np.ndarray | None = None,
) -> None:
    n = embeddings.shape[0]
    arr = pa.FixedSizeListArray.from_arrays(
        pa.array(embeddings.astype(np.float32).ravel(), type=pa.float32()),
        embeddings.shape[1],
    )
    cols: dict[str, pa.Array] = {
        "x": pa.array(np.arange(n, dtype=np.int64), type=pa.int64()),
        "y": pa.array(np.arange(n, dtype=np.int64) * 224, type=pa.int64()),
        "embedding": arr,
    }
    if residual_overlap is not None:
        cols["residual_overlap"] = pa.array(residual_overlap, type=pa.float64())
    if epithelium_overlap is not None:
        cols["epithelium_overlap"] = pa.array(epithelium_overlap, type=pa.float64())
    pq.write_table(pa.table(cols), path)


def test_e569_pool_bag_statistics_and_nested_block_ridge(tmp_path: Path) -> None:
    rng = np.random.default_rng(569)
    bag = rng.normal(size=(50, 16)).astype(np.float32)
    bag_path = tmp_path / "bag.parquet"
    _write_embedding_bag(bag_path, bag)
    mean, p95, hi, sd, count = pool_bag_statistics(bag_path, 16)
    assert count == 50
    np.testing.assert_allclose(mean, bag.mean(axis=0), atol=1e-6)
    np.testing.assert_allclose(p95, np.percentile(bag, 95, axis=0), atol=1e-6)
    np.testing.assert_allclose(hi, bag.max(axis=0), atol=1e-6)
    np.testing.assert_allclose(sd, bag.std(axis=0, ddof=0), atol=1e-6)

    # Single-tile bag must have zero SD and p95 == max == mean.
    single = rng.normal(size=(1, 16)).astype(np.float32)
    single_path = tmp_path / "single.parquet"
    _write_embedding_bag(single_path, single)
    m1, q1, hi1, sd1, c1 = pool_bag_statistics(single_path, 16)
    assert c1 == 1
    np.testing.assert_allclose(sd1, 0.0)
    np.testing.assert_allclose(q1, m1)
    np.testing.assert_allclose(hi1, m1)

    # Fit-only block standardization + nested alpha selection.
    n, d = 80, 16
    b1 = rng.normal(scale=0.5, size=(n, d))
    b2 = rng.normal(scale=5.0, size=(n, d))
    fit_idx = np.arange(64)
    held_idx = np.arange(64, 80)
    z_fit, z_held = standardize_blocks((b1, b2), fit_idx, held_idx)
    assert z_fit.shape == (64, 2 * d)
    assert z_held.shape == (16, 2 * d)
    # Each standardized block has unit centered energy on fit_idx.
    assert abs(float(np.mean(np.sum(z_fit[:, :d] ** 2, axis=1))) - 1.0) < 1e-10
    assert abs(float(np.mean(np.sum(z_fit[:, d:] ** 2, axis=1))) - 1.0) < 1e-10

    w1 = rng.normal(size=d) / np.sqrt(d)
    w2 = rng.normal(size=d) / np.sqrt(d)
    y = 0.5 * (b1 @ w1) + 0.05 * (b2 @ w2) + 0.1 * rng.normal(size=n)
    folds = np.arange(n) % 5
    families = np.array([f"f{i}" for i in range(n)])
    preds, info = nested_block_ridge_predict(
        (b1, b2), y, families, folds, fit_idx, held_idx
    )
    assert preds.shape == (len(held_idx),)
    assert np.isfinite(preds).all()
    assert info["selected_alpha"] in {0.01, 0.1, 1.0, 10.0, 100.0}
    assert len(info["block_weight_l2_norms"]) == 2


def test_e569_rendered_manifest_policy_and_parity() -> None:
    job = render_e569_job()
    assert_job_policy_compliant(job, expect_mlflow=True)
    assert_payload_contains_entry(job, "scripts/ml/run_e569_h1_p95_max_pooling.py")
    committed = json.loads(
        (
            ROOT
            / "outputs/experiment-overview/evidence/e569-h1-p95-max-pooling.job.json"
        ).read_text(encoding="utf-8")
    )
    assert job == committed


def test_e570_pool_mean_sd_and_fold_honest_squared_control(tmp_path: Path) -> None:
    rng = np.random.default_rng(570)
    bag = rng.normal(loc=1.5, scale=0.4, size=(40, 16)).astype(np.float32)
    bag_path = tmp_path / "e570_bag.parquet"
    _write_embedding_bag(bag_path, bag)
    mean, sd, count = pool_mean_and_sd(bag_path, 16)
    assert count == 40
    np.testing.assert_allclose(mean, bag.mean(axis=0), atol=1e-5)
    np.testing.assert_allclose(sd, bag.std(axis=0, ddof=0), atol=1e-5)

    single = rng.normal(size=(1, 16)).astype(np.float32)
    single_path = tmp_path / "e570_single.parquet"
    _write_embedding_bag(single_path, single)
    m1, sd1, c1 = pool_mean_and_sd(single_path, 16)
    assert c1 == 1
    np.testing.assert_allclose(m1, single[0], atol=1e-6)
    np.testing.assert_allclose(sd1, 0.0)

    # Verify mean_sq_control is strictly fold-honest (held perturbations cannot change z_fit).
    n, d = 80, 16
    means = rng.normal(size=(n, d)).astype(np.float32)
    sds = np.abs(rng.normal(size=(n, d))).astype(np.float32)
    fit_idx = np.arange(64)
    held_idx = np.arange(64, 80)
    z_fit_1, _, _ = build_arm_blocks("mean_sq_control", means, sds, fit_idx, held_idx)
    means_alt = means.copy()
    means_alt[held_idx] += 50.0
    z_fit_2, _, _ = build_arm_blocks(
        "mean_sq_control", means_alt, sds, fit_idx, held_idx
    )
    np.testing.assert_array_equal(z_fit_1, z_fit_2)

    w = rng.normal(size=d) / np.sqrt(d)
    y = 0.5 * (means @ w) + 0.1 * rng.normal(size=n)
    folds = np.arange(n) % 5
    families = np.array([f"f{i}" for i in range(n)])
    for arm in ("mean_nested", "mean_sd", "mean_sq_control"):
        preds, info = nested_arm_predict(
            arm, means, sds, y, families, folds, fit_idx, held_idx
        )
        assert preds.shape == (len(held_idx),)
        assert np.isfinite(preds).all()
        assert info["selected_alpha"] in {1.0, 10.0, 100.0}


def test_e570_rendered_manifest_policy_and_parity() -> None:
    job = render_e570_job()
    assert_job_policy_compliant(job, expect_mlflow=True)
    assert_payload_contains_entry(job, "scripts/ml/run_e570_h1_tile_sd_pooling.py")
    committed = json.loads(
        (
            ROOT
            / "outputs/experiment-overview/evidence/e570-h1-tile-sd-pooling.job.json"
        ).read_text(encoding="utf-8")
    )
    assert job == committed


def test_e628_weighted_panther_generalizes_uniform_and_stacks_fcos() -> None:
    rng = np.random.default_rng(628)
    samples = rng.normal(size=(160, 24)).astype(np.float32)
    model = fit_prototype_model(samples, components=4, pca_dim=12, seed=628)

    bag = rng.normal(size=(40, 24)).astype(np.float32)
    resp = model.gmm.predict_proba(model.pca.transform(bag))
    block_none, eff_none = weighted_panther_proto_block(bag, resp, None)
    block_const, eff_const = weighted_panther_proto_block(
        bag, resp, np.full(len(bag), 0.75, dtype=np.float64)
    )
    np.testing.assert_allclose(block_none, block_const, atol=1e-6)
    assert abs(eff_none - eff_const) < 1e-10

    # Non-uniform epithelial weights shift the representation cleanly.
    w_epi = np.linspace(0.5, 1.0, len(bag), dtype=np.float64)
    block_epi, eff_epi = weighted_panther_proto_block(bag, resp, w_epi)
    assert block_epi.shape == block_none.shape
    assert np.isfinite(block_epi).all()
    assert eff_epi > 0.0
    assert not np.allclose(block_epi, block_none)

    # Inner-OOF FCOS stacker captures true orthogonal mitotic-density signal.
    n, d = 100, 24
    x_mean = rng.normal(size=(n, d))
    x_proto = rng.normal(size=(n, 32))
    w_true = rng.normal(size=d) / np.sqrt(d)
    density = rng.exponential(scale=4.0, size=n)
    log_d = np.log1p(density)
    y = 0.4 * (x_mean @ w_true) + 0.35 * log_d + 0.08 * rng.normal(size=n)
    folds = np.arange(n) % 5
    families = np.array([f"f{i}" for i in range(n)])
    fit_idx = np.flatnonzero(folds != 0)
    held_idx = np.flatnonzero(folds == 0)

    gm = x_mean @ x_mean.T
    gp = x_proto @ x_proto.T
    h1_pred, fcos_pred, beta = gram_ridge_with_inner_fcos(
        gm, gp, y, log_d, families, folds, fit_idx, held_idx
    )
    assert beta[2] > 0.25
    assert float(np.mean(np.abs(y[held_idx] - fcos_pred))) < float(
        np.mean(np.abs(y[held_idx] - h1_pred))
    )

    t_h1, t_fcos, info = nested_tuned_block_ridge_with_fcos(
        gm, gp, y, log_d, families, folds, fit_idx, held_idx
    )
    assert t_h1.shape == (len(held_idx),)
    assert t_fcos.shape == (len(held_idx),)
    assert info["fcos_beta"][2] > 0.25


def test_e628_rendered_manifest_policy_and_parity() -> None:
    job = render_e628_job()
    assert_job_policy_compliant(job, expect_mlflow=True)
    assert_payload_contains_entry(
        job, "scripts/ml/run_e628_h1_panther_epithelial_fcos.py"
    )
    committed = json.loads(
        (
            ROOT
            / "outputs/experiment-overview/evidence/e628-h1-panther-epithelial-fcos.job.json"
        ).read_text(encoding="utf-8")
    )
    assert job == committed


def test_all_prepared_fast_cpu_payloads_import_in_isolation(tmp_path: Path) -> None:
    """Unpack every rendered Job payload to an isolated directory and import its worker."""
    specs = (
        ("e593", render_e593_job(), "scripts.ml.run_e593_h1_pairwise_ranking"),
        ("e627", render_e627_job(), "scripts.ml.run_e627_h1_format_alignment"),
        ("e569", render_e569_job(), "scripts.ml.run_e569_h1_p95_max_pooling"),
        ("e570", render_e570_job(), "scripts.ml.run_e570_h1_tile_sd_pooling"),
        ("e628", render_e628_job(), "scripts.ml.run_e628_h1_panther_epithelial_fcos"),
    )
    for label, job, entry_mod in specs:
        work = tmp_path / label
        work.mkdir()
        files = assert_payload_contains_entry(job, entry_mod.replace(".", "/") + ".py")
        for rel, content in files.items():
            dest = work / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": str(work)}
        proc = subprocess.run(
            [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(work)!r}); import {entry_mod}"],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{label} isolated import failed: {proc.stderr}"
