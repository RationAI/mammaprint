"""Compact E563 dual-ridge, CV, bootstrap, and metric helpers for cluster workers.

Mirrors the exact arithmetic in ``fit_optimus_l1_benchmark.py`` and
``run_e563_h1_residual90_ridge.py`` without pulling in the 21-file legacy
package chain, keeping packaged Job env payloads well under the 120 KiB cap.
Bit-for-bit parity with the reference modules is enforced in unit tests.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
    validation_metrics,
)


ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
SPLIT_COUNTS = {"train": 1428, "val": 304}
WIDTHS = {"h_optimus_1": 1536, "virchow2": 2560}
STRIDE = 224
ALPHA = (1.0,)
COHORTS = ("grouped_oof_1428", "validation_304")
DRAWS = 2000
SEED = 20261205
STRONG = 0.30
TOL = 1e-10


def check_file(spec: dict) -> Path:
    path = Path(spec["path"])
    if not path.is_file() or file_digest(path) != spec["sha256"]:
        raise ValueError(f"Pinned input failed checksum verification: {path}")
    return path


def purged_indices(family: np.ndarray, fit: np.ndarray, assess: np.ndarray) -> np.ndarray:
    return fit[~np.isin(family[fit], family[assess])]


def cross_validation(
    eligible: np.ndarray, folds: np.ndarray, family: np.ndarray, target: np.ndarray
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Use the original fold identifiers still present in ``eligible``."""
    result = []
    for k in sorted(set(folds[eligible])):
        assess = eligible[folds[eligible] == k]
        fit = purged_indices(family, eligible[folds[eligible] != k], assess)
        if len(set(target[fit] >= 0)) != 2 or set(family[fit]) & set(family[assess]):
            raise ValueError(
                "An original fold is infeasible after accession-family purge"
            )
        result.append((int(k), fit, assess))
    return result


def solve_dual(
    gram: np.ndarray, target: np.ndarray, alphas: tuple[float, ...] | np.ndarray
) -> tuple[np.ndarray, float]:
    """Solve centered ridge from a training Gram matrix for every alpha."""
    means = gram.mean(axis=0)
    centered = gram - means[:, None] - means[None, :] + means.mean()
    eigenvalues, basis = eigh(centered, driver="evd", check_finite=False)
    y_mean = float(target.mean())
    dual = basis @ (
        (basis.T @ (target - y_mean))[:, None]
        / (np.maximum(eigenvalues, 0)[:, None] + np.asarray(alphas, dtype=np.float64))
    )
    return dual, y_mean


def dual_predictions(
    gram: np.ndarray,
    target: np.ndarray,
    fit: np.ndarray,
    assess: np.ndarray,
    alphas: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Measure centered feature energy within ``fit``, then solve dual ridge."""
    k = gram[np.ix_(fit, fit)]
    mean = k.mean(axis=0)
    variance = float(k.diagonal().mean() - mean.mean())
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("A fit partition has no usable centered feature energy")
    coefficients, intercept = solve_dual(k / variance, target[fit], alphas)
    cross = (gram[np.ix_(assess, fit)] - mean) / variance
    return cross @ coefficients + intercept, coefficients, float(intercept), variance


def point_estimates(target: np.ndarray, score: np.ndarray) -> dict:
    correct = (target >= 0) == (score >= 0)
    strong = np.abs(target) >= STRONG
    return {
        **{
            key.removeprefix("val_"): value
            for key, value in validation_metrics(target, score).items()
        },
        "wrong_signs": int((~correct).sum()),
        "strong_wrong_signs": int((~correct & strong).sum()),
        "strong_false_lows": int((~correct & strong & (target > 0)).sum()),
        "strong_false_highs": int((~correct & strong & (target < 0)).sum()),
    }


def arm_metrics(target: np.ndarray, score: np.ndarray) -> dict:
    """AUROC, index MAE, wrong signs, and strong-case counts at the zero cutoff."""
    high, low = target <= -STRONG, target >= STRONG
    return {
        **point_estimates(target, score),
        "strong_high_risk_eligible": int(high.sum()),
        "strong_high_risk_misses": int((high & (score >= 0)).sum()),
        "strong_low_risk_eligible": int(low.sum()),
        "strong_low_risk_flags": int((low & (score < 0)).sum()),
    }


def paired_contrast(
    target: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    draws: list[np.ndarray],
) -> dict:
    """Paired family-bootstrap differences (candidate minus baseline)."""
    labels = target >= 0
    c_err, b_err = np.abs(candidate - target), np.abs(baseline - target)
    d_auc = auc_draws(labels, candidate, draws) - auc_draws(labels, baseline, draws)
    d_mae = np.array([c_err[d].mean() - b_err[d].mean() for d in draws])
    c, b = arm_metrics(target, candidate), arm_metrics(target, baseline)
    return {
        "slides": len(target),
        "delta_auroc": c["auroc"] - b["auroc"],
        "delta_auroc_ci": [float(q) for q in np.quantile(d_auc, (0.025, 0.975))],
        "delta_index_mae": c["index_mae"] - b["index_mae"],
        "delta_index_mae_ci": [float(q) for q in np.quantile(d_mae, (0.025, 0.975))],
        "delta_wrong_signs": c["wrong_signs"] - b["wrong_signs"],
        "delta_strong_high_risk_misses": c["strong_high_risk_misses"]
        - b["strong_high_risk_misses"],
        "delta_strong_low_risk_flags": c["strong_low_risk_flags"]
        - b["strong_low_risk_flags"],
    }


def draw_digest(draws: list[np.ndarray]) -> str:
    h = hashlib.sha256()
    for draw in draws:
        h.update(np.asarray((len(draw),), dtype="<i8").tobytes())
        h.update(draw.astype("<i8").tobytes())
    return h.hexdigest()


__all__ = [
    "ALPHA",
    "COHORTS",
    "DRAWS",
    "ROSTER_SHA256",
    "SEED",
    "SPLIT_COUNTS",
    "STRIDE",
    "STRONG",
    "TOL",
    "WIDTHS",
    "arm_metrics",
    "auc_draws",
    "check_file",
    "cross_validation",
    "draw_digest",
    "dual_predictions",
    "paired_contrast",
    "point_estimates",
    "purged_indices",
    "stratified_record_draws",
]
