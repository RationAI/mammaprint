"""Offline unit tests for prepared fast CPU H-optimus-1 experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.ml.fit_optimus_l1_benchmark import dual_predictions
from scripts.ml.render_e593_h1_pairwise_ranking_job import (
    render as render_e593_job,
)
from scripts.ml.run_e593_h1_pairwise_ranking import (
    fit_adam_trajectory,
    harrell_c_index,
    linear_objective_and_grad,
    pairwise_rank_loss_and_grad,
    scale_features,
    select_epochs_and_predict,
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
    committed = json.loads(
        (
            ROOT
            / "outputs/experiment-overview/evidence/e593-h1-pairwise-ranking.job.json"
        ).read_text(encoding="utf-8")
    )
    assert job == committed
