"""E593: Train the H-optimus-1 slide-mean linear head with a pairwise ranking loss.

Reads the verified E563 cached H-optimus-1 L1 CM5 residual90 slide means
(``pooled-h1_residual90.private.npz``) and verifies exact E563 replay to 1e-10
before fitting full-batch Adam linear heads:

1. ``e563_ridge``: closed-form E563 normalized alpha=1 ridge (exact replay witness).
2. ``mse_adam_e563_scaled``: MSE-only Adam control on E563 energy-scaled features
   with exact E563-matched L2 penalty (checks OOF prediction correlation >= 0.999).
3. ``rank_plus_mse_e563_scaled``: pairwise smoothed concordance loss (tau=0.1) plus
   0.5 * MSE plus E563-matched L2 penalty on E563 energy-scaled features.
4. ``mse_adam_zscore``: MSE-only Adam control on per-feature z-scored features
   (scaled by 1/sqrt(d) so total centered feature energy equals 1, matching E563 L2).
5. ``rank_plus_mse_zscore``: pairwise smoothed concordance loss (tau=0.1) plus
   0.5 * MSE plus energy-matched L2 on per-feature z-scored features.

Epochs are selected strictly inside each outer training partition via inner
family-grouped 5-fold CV (minimizing inner objective loss), then refit on the full
outer partition. The test split is never opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import load_membership
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import (
    COHORTS,
    DRAWS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRONG,
    TOL,
    WIDTHS,
    arm_metrics,
    draw_digest,
    paired_contrast,
    score_cohorts,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E593"
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
POOL_NAME = "pooled-h1_residual90.private.npz"
WIDTH = WIDTHS["h_optimus_1"]
MAX_TILES = 3000

TAU = 0.1
MSE_WEIGHT = 0.5
ALPHA = 1.0
LR = 1e-3
MAX_EPOCHS = 1200
EVAL_EVERY = 10
FIT_SEED = 20261211


# ------------------------------------------------------------------ data loading


def load_e563_pool(
    spec: dict, witness: dict, ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Read and hash-verify E563 cached H-optimus-1 residual90 slide means."""
    if spec["manifest"]["sha256"] != witness["manifest_sha256"]:
        raise ValueError("E563 manifest SHA-256 differs from recorded witness")
    manifest = json.loads(check_file(spec["manifest"]).read_bytes())
    artifacts = manifest["artifacts"]
    if (
        manifest["experiment"] != "E563"
        or manifest["roster_sha256"] != ROSTER_SHA256
        or manifest["mapping_sha256"] != MAPPING_SHA256
        or manifest["head_sha256"] != witness["head_sha256"]
        or artifacts.get("reference-head.npz") != witness["head_sha256"]
    ):
        raise ValueError("E563 manifest does not bind the expected roster and head")
    pool_path = check_file(
        {"path": spec["pool"]["path"], "sha256": artifacts[POOL_NAME]}
    )
    with np.load(pool_path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"slide_ids", "counts", "features"}:
            raise ValueError("Unexpected arrays in E563 pool file")
        observed = arrays["slide_ids"]
        counts = arrays["counts"].astype(np.int64)
        features = arrays["features"].astype(np.float64)
    if (
        not np.array_equal(observed, ids)
        or counts.shape != ids.shape
        or ((counts <= 0) | (counts > MAX_TILES)).any()
        or features.shape != (len(ids), WIDTH)
        or not np.isfinite(features).all()
    ):
        raise ValueError("E563 pooled features do not match the pinned development roster")
    receipts = {
        "e563_manifest_sha256": spec["manifest"]["sha256"],
        "e563_head_sha256": manifest["head_sha256"],
        "e563_pool_sha256": artifacts[POOL_NAME],
    }
    return features, counts, receipts


# ------------------------------------------------------------------ scaling & loss


def scale_features(
    x_fit: np.ndarray, x_eval: np.ndarray, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Fit-only feature scaling with unit total centered feature energy."""
    mu = x_fit.mean(axis=0)
    xc_fit = x_fit - mu
    xc_eval = x_eval - mu
    if mode == "e563_energy":
        energy = float(np.square(xc_fit).sum() / len(xc_fit))
        if not np.isfinite(energy) or energy <= 0.0:
            raise ValueError("Non-positive centered feature energy")
        inv = 1.0 / np.sqrt(energy)
        return xc_fit * inv, xc_eval * inv
    if mode == "zscore_energy":
        sd = xc_fit.std(axis=0)
        safe = np.where(sd > 1e-12, sd, 1.0)
        scale = 1.0 / (safe * np.sqrt(float(x_fit.shape[1])))
        return xc_fit * scale, xc_eval * scale
    raise ValueError(f"Unknown scaling mode: {mode!r}")


def pairwise_rank_loss_and_grad(
    pred: np.ndarray,
    target: np.ndarray,
    tau: float = TAU,
    *,
    pair_mask: np.ndarray | None = None,
    n_pairs: int | None = None,
) -> tuple[float, np.ndarray]:
    """Mean over all pairs (i, j) with y_i < y_j of sigmoid((f_i - f_j) / tau)."""
    mask = (target[:, None] < target[None, :]) if pair_mask is None else pair_mask
    count = int(mask.sum()) if n_pairs is None else n_pairs
    if count == 0:
        return 0.0, np.zeros_like(pred, dtype=np.float64)
    sig = expit((pred[:, None] - pred[None, :]) / tau)
    sig[~mask] = 0.0
    loss = float(sig.sum() / count)
    g_mat = sig * (1.0 - sig)
    grad_pred = (g_mat.sum(axis=1) - g_mat.sum(axis=0)) / (count * tau)
    return loss, grad_pred


def linear_objective_and_grad(
    z: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    *,
    include_rank: bool,
    alpha: float = ALPHA,
    tau: float = TAU,
    mse_weight: float = MSE_WEIGHT,
    pair_mask: np.ndarray | None = None,
    n_pairs: int | None = None,
) -> tuple[float, np.ndarray, float]:
    """Objective and analytic gradients w.r.t. (w, b).

    With ``include_rank=False`` and ``mse_weight=0.5``, minimizing
    ``0.5 * MSE + 0.5 * (alpha / n) * ||w||^2`` on unit-energy features ``z``
    is mathematically identical to E563 closed-form normalized alpha ridge.
    """
    n = float(len(y))
    pred = z @ w + b
    resid = pred - y
    mse = float(np.mean(np.square(resid)))
    reg = 0.5 * (alpha / n) * float(np.dot(w, w))
    loss = mse_weight * mse + reg
    grad_pred = (2.0 * mse_weight / n) * resid
    if include_rank:
        rank_loss, rank_grad = pairwise_rank_loss_and_grad(
            pred, y, tau=tau, pair_mask=pair_mask, n_pairs=n_pairs
        )
        loss += rank_loss
        grad_pred = grad_pred + rank_grad
    grad_w = z.T @ grad_pred + (alpha / n) * w
    grad_b = float(grad_pred.sum())
    return loss, grad_w, grad_b


def eval_objective(
    z: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    *,
    include_rank: bool,
    tau: float = TAU,
    mse_weight: float = MSE_WEIGHT,
    pair_mask: np.ndarray | None = None,
    n_pairs: int | None = None,
) -> float:
    """Held-out data loss (without L2 penalty) for inner-CV epoch selection."""
    pred = z @ w + b
    loss = mse_weight * float(np.mean(np.square(pred - y)))
    if include_rank:
        rank_loss, _ = pairwise_rank_loss_and_grad(
            pred, y, tau=tau, pair_mask=pair_mask, n_pairs=n_pairs
        )
        loss += rank_loss
    return loss


def fit_adam_trajectory(
    z_fit: np.ndarray,
    y_fit: np.ndarray,
    *,
    include_rank: bool,
    alpha: float = ALPHA,
    lr: float = LR,
    max_epochs: int = MAX_EPOCHS,
    eval_every: int = EVAL_EVERY,
    z_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
    tau: float = TAU,
    mse_weight: float = MSE_WEIGHT,
) -> tuple[np.ndarray, float, dict[int, float]]:
    """Full-batch Adam for linear head; optionally tracks eval loss at checkpoint epochs."""
    d = z_fit.shape[1]
    w = np.zeros(d, dtype=np.float64)
    b = float(y_fit.mean())
    m_w = np.zeros(d, dtype=np.float64)
    v_w = np.zeros(d, dtype=np.float64)
    m_b = 0.0
    v_b = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    history: dict[int, float] = {}

    fit_mask = (y_fit[:, None] < y_fit[None, :]) if include_rank else None
    fit_pairs = int(fit_mask.sum()) if fit_mask is not None else 0
    eval_mask = (
        (y_eval[:, None] < y_eval[None, :])
        if (include_rank and y_eval is not None)
        else None
    )
    eval_pairs = int(eval_mask.sum()) if eval_mask is not None else 0

    for epoch in range(1, max_epochs + 1):
        _, gw, gb = linear_objective_and_grad(
            z_fit,
            y_fit,
            w,
            b,
            include_rank=include_rank,
            alpha=alpha,
            tau=tau,
            mse_weight=mse_weight,
            pair_mask=fit_mask,
            n_pairs=fit_pairs,
        )
        m_w = beta1 * m_w + (1.0 - beta1) * gw
        v_w = beta2 * v_w + (1.0 - beta2) * (gw * gw)
        m_b = beta1 * m_b + (1.0 - beta1) * gb
        v_b = beta2 * v_b + (1.0 - beta2) * (gb * gb)
        m_w_hat = m_w / (1.0 - beta1**epoch)
        v_w_hat = v_w / (1.0 - beta2**epoch)
        m_b_hat = m_b / (1.0 - beta1**epoch)
        v_b_hat = v_b / (1.0 - beta2**epoch)
        w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
        b -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
        if z_eval is not None and y_eval is not None and (
            epoch % eval_every == 0 or epoch == max_epochs
        ):
            history[epoch] = eval_objective(
                z_eval,
                y_eval,
                w,
                b,
                include_rank=include_rank,
                tau=tau,
                mse_weight=mse_weight,
                pair_mask=eval_mask,
                n_pairs=eval_pairs,
            )
    return w, b, history


def select_epochs_and_predict(
    x: np.ndarray,
    target: np.ndarray,
    families: np.ndarray,
    folds: np.ndarray,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
    *,
    scaling: str,
    include_rank: bool,
    max_epochs: int = MAX_EPOCHS,
    eval_every: int = EVAL_EVERY,
    lr: float = LR,
) -> tuple[np.ndarray, dict[str, float]]:
    """Select epoch count via inner family-grouped CV, then refit on ``fit_idx``."""
    inner_splits = cross_validation(fit_idx, folds, families, target)
    sum_losses: dict[int, float] = {}
    total_weight = 0.0
    for _, in_fit, in_held in inner_splits:
        z_in_fit, z_in_held = scale_features(x[in_fit], x[in_held], scaling)
        _, _, hist = fit_adam_trajectory(
            z_in_fit,
            target[in_fit],
            include_rank=include_rank,
            lr=lr,
            max_epochs=max_epochs,
            eval_every=eval_every,
            z_eval=z_in_held,
            y_eval=target[in_held],
        )
        weight = float(len(in_held))
        total_weight += weight
        for ep, val_loss in hist.items():
            sum_losses[ep] = sum_losses.get(ep, 0.0) + weight * val_loss
    mean_losses = {ep: tot / total_weight for ep, tot in sum_losses.items()}
    best_epoch = min(sorted(mean_losses), key=lambda ep: mean_losses[ep])

    z_fit, z_held = scale_features(x[fit_idx], x[held_idx], scaling)
    w, b, _ = fit_adam_trajectory(
        z_fit,
        target[fit_idx],
        include_rank=include_rank,
        lr=lr,
        max_epochs=best_epoch,
        eval_every=best_epoch,
    )
    preds = z_held @ w + b
    return preds, {
        "selected_epoch": int(best_epoch),
        "inner_cv_loss": float(mean_losses[best_epoch]),
        "weight_l2_norm": float(np.linalg.norm(w)),
    }


def harrell_c_index(target: np.ndarray, score: np.ndarray) -> float:
    """Harrell concordance index over all non-tied pairs (y_i < y_j)."""
    mask = target[:, None] < target[None, :]
    n_pairs = int(mask.sum())
    if n_pairs == 0:
        return float("nan")
    concordant = (score[:, None] < score[None, :]) & mask
    tied = (score[:, None] == score[None, :]) & mask
    return float((concordant.sum() + 0.5 * tied.sum()) / n_pairs)


def extended_arm_metrics(target: np.ndarray, score: np.ndarray) -> dict[str, float]:
    base = arm_metrics(target, score)
    rho = float(spearmanr(target, score).statistic)
    c_idx = harrell_c_index(target, score)
    return {**base, "spearman": rho, "harrell_c_index": c_idx}


def summarize_cohort(
    cohort: str,
    target: np.ndarray,
    families: np.ndarray,
    scores: dict[str, np.ndarray],
    expected_baseline: dict[str, float],
    expected_draw_sha: str,
    epoch_ledger: dict[str, list[dict[str, float]]],
) -> dict:
    metrics = {arm: extended_arm_metrics(target, s) for arm, s in scores.items()}
    replay = {
        m: abs(metrics["e563_ridge"][m] - expected_baseline[m])
        for m in ("auroc", "index_mae")
    }
    if not all(delta <= TOL for delta in replay.values()):
        raise ValueError(f"{cohort} failed E563 replay witness: {replay}")
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    if draw_digest(draws) != expected_draw_sha:
        raise ValueError(f"{cohort} bootstrap draws differ from E563")
    high_risk = target <= -STRONG

    def _contrast(cand: str, base: str) -> dict:
        base_miss = scores[base] >= 0
        cand_miss = scores[cand] >= 0
        return paired_contrast(target, scores[cand], scores[base], draws) | {
            "delta_spearman": metrics[cand]["spearman"] - metrics[base]["spearman"],
            "delta_harrell_c_index": metrics[cand]["harrell_c_index"]
            - metrics[base]["harrell_c_index"],
            "strong_high_risk_misses_corrected": int(
                (high_risk & base_miss & ~cand_miss).sum()
            ),
            "strong_high_risk_misses_introduced": int(
                (high_risk & ~base_miss & cand_miss).sum()
            ),
        }

    contrasts = {
        f"{arm}_minus_e563_ridge": _contrast(arm, "e563_ridge")
        for arm in scores
        if arm != "e563_ridge"
    }
    contrasts["rank_plus_mse_e563_scaled_minus_mse_adam_e563_scaled"] = _contrast(
        "rank_plus_mse_e563_scaled", "mse_adam_e563_scaled"
    )
    contrasts["rank_plus_mse_zscore_minus_mse_adam_zscore"] = _contrast(
        "rank_plus_mse_zscore", "mse_adam_zscore"
    )
    control_corr = float(
        np.corrcoef(scores["e563_ridge"], scores["mse_adam_e563_scaled"])[0, 1]
    )
    zscore_corr = float(
        np.corrcoef(scores["e563_ridge"], scores["mse_adam_zscore"])[0, 1]
    )
    return {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "baseline_replay_absolute_differences": replay,
        "mse_adam_e563_scaled_corr_with_e563": control_corr,
        "mse_adam_zscore_corr_with_e563": zscore_corr,
        "epoch_selection": epoch_ledger,
        "arm_metrics": metrics,
        "contrasts": contrasts,
    }


def run(config: dict, threads: int = 2) -> dict:
    started = perf_counter()
    roster = load_reference_roster(config)
    if roster is None or config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Supply the pinned development roster")
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = np.array([roster[s]["record_num"] for s in ids])
    folds = np.array([roster[s]["fold"] for s in ids])
    families = np.array([canonical_family(r) for r in records])
    if any(
        mapping[s].split != sp or mapping[s].record_num != r or mapping[s].target is None
        for s, sp, r in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    if (len(train), len(val)) != tuple(SPLIT_COUNTS.values()):
        raise ValueError("Unexpected development coverage")

    features, counts, receipts = load_e563_pool(config["e563"], config["witness"], ids)
    if int(counts.sum()) != config["witness"]["residual90_tiles"]:
        raise ValueError("Residual90 tile count differs from E563 witness")

    arm_specs = (
        ("mse_adam_e563_scaled", "e563_energy", False),
        ("rank_plus_mse_e563_scaled", "e563_energy", True),
        ("mse_adam_zscore", "zscore_energy", False),
        ("rank_plus_mse_zscore", "zscore_energy", True),
    )

    with threadpool_limits(limits=threads, user_api="blas"):
        e563_scores = score_cohorts(features, target, families, folds, train, val)
        oof_scores: dict[str, np.ndarray] = {
            "e563_ridge": e563_scores["grouped_oof_1428"]
        }
        val_scores: dict[str, np.ndarray] = {
            "e563_ridge": e563_scores["validation_304"]
        }
        oof_ledger: dict[str, list[dict[str, float]]] = {}
        val_ledger: dict[str, list[dict[str, float]]] = {}

        outer_splits = cross_validation(train, folds, families, target)
        val_fit = purged_indices(families, train, val)

        for arm_name, scaling, include_rank in arm_specs:
            oof_pred = np.full(len(train), np.nan, dtype=np.float64)
            fold_rows: list[dict[str, float]] = []
            for fold_id, fit_idx, held_idx in outer_splits:
                preds, info = select_epochs_and_predict(
                    features,
                    target,
                    families,
                    folds,
                    fit_idx,
                    held_idx,
                    scaling=scaling,
                    include_rank=include_rank,
                )
                local_held = np.searchsorted(train, held_idx)
                oof_pred[local_held] = preds
                fold_rows.append({"fold": int(fold_id), **info})
            if not np.isfinite(oof_pred).all():
                raise ValueError(f"OOF predictions incomplete for {arm_name}")
            oof_scores[arm_name] = oof_pred
            oof_ledger[arm_name] = fold_rows

            v_preds, v_info = select_epochs_and_predict(
                features,
                target,
                families,
                folds,
                val_fit,
                val,
                scaling=scaling,
                include_rank=include_rank,
            )
            val_scores[arm_name] = v_preds
            val_ledger[arm_name] = [{"scope": "validation_304", **v_info}]

    return {
        "experiment": EXPERIMENT,
        "recipe": (
            f"full-batch Adam (lr={LR}, max_epochs={MAX_EPOCHS}, eval_every={EVAL_EVERY}) "
            f"with smoothed pairwise concordance (tau={TAU}) + {MSE_WEIGHT}*MSE + E563-matched L2"
        ),
        "baseline_arm": "e563_ridge",
        "primary_cohort": "grouped_oof_1428",
        "inputs": receipts
        | {"roster_sha256": ROSTER_SHA256, "mapping_sha256": MAPPING_SHA256},
        "test_inputs": [],
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "cohorts": {
            "grouped_oof_1428": summarize_cohort(
                "grouped_oof_1428",
                target[train],
                families[train],
                oof_scores,
                config["witness"]["cohorts"]["grouped_oof_1428"]["arm_metrics"][
                    "h1_residual90"
                ],
                config["witness"]["cohorts"]["grouped_oof_1428"][
                    "bootstrap_draw_sha256"
                ],
                oof_ledger,
            ),
            "validation_304": summarize_cohort(
                "validation_304",
                target[val],
                families[val],
                val_scores,
                config["witness"]["cohorts"]["validation_304"]["arm_metrics"][
                    "h1_residual90"
                ],
                config["witness"]["cohorts"]["validation_304"]["bootstrap_draw_sha256"],
                val_ledger,
            ),
        },
        "elapsed_seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    result = run(json.loads(args.config.read_bytes()), threads=args.threads)
    print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
