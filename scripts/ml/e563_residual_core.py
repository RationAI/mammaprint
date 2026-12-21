"""Shared E563 starting point for E661-E663: fold heads, residuals and the go rule.

E661-E663 all ask what the frozen E563 slide-mean ridge misses. This module loads
the pinned E563 slide means, replays the saved scores to 1e-10, and exposes the
ridge of each fold as an explicit weight vector, so a change in a slide's mean
embedding maps to a change in its predicted index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.ml import e595_ridge_core as core


MIN_DELTA_AUROC = 0.005


@dataclass(frozen=True)
class Development:
    ids: np.ndarray
    target: np.ndarray
    folds: np.ndarray
    families: np.ndarray
    train: np.ndarray
    val: np.ndarray
    features: np.ndarray
    counts: np.ndarray
    scores: dict
    replay: dict


def load_development(config: dict) -> Development:
    """Pinned roster, targets and E563 slide means, gated on an exact E563 replay."""
    ids, target, folds, families, train, val = core.development(config)
    spec = config["e563"]
    pooled, predictions, aggregate, _ = core.load_e563(
        spec, config["data_mapping"]["sha256"]
    )
    core.check_witnesses(aggregate, config["witnesses"], spec["head_sha256"])
    core.check_alignment(ids, train, val, pooled, predictions)
    features = pooled["features"].astype(np.float64)
    scores, replay = core.replay(
        features, target, families, folds, train, val, predictions, config["witnesses"]
    )
    return Development(
        ids, target, folds, families, train, val, features,
        pooled["counts"], scores, replay,
    )  # fmt: skip


def ridge_head(
    features: np.ndarray, target: np.ndarray, rows: np.ndarray
) -> tuple[np.ndarray, float]:
    """E563 normalized alpha-1 ridge as ``score = x @ weight + intercept``."""
    x = features[rows].astype(np.float64)
    gram = x @ x.T
    _, dual, y_mean, variance = core.dual_predictions(
        gram, target[rows], np.arange(len(rows)), np.arange(len(rows)), core.ALPHA
    )
    weight = x.T @ dual[:, 0] / variance
    return weight, float(y_mean - x.mean(axis=0) @ weight)


def outer_fold(dev: Development, fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Family-purged fit rows and held rows of one original E563 fold."""
    for k, fit, held in core.cross_validation(
        dev.train, dev.folds, dev.families, dev.target
    ):
        if k == fold:
            return fit, held
    raise ValueError(f"Fold {fold} is not in the development roster")


def residual_correlation(
    residual: np.ndarray, signal: np.ndarray, families: np.ndarray
) -> dict:
    """Pearson r of a new signal with the baseline residual, family bootstrap CI."""
    if not np.ptp(signal):
        return {"r": 0.0, "ci": [0.0, 0.0], "slides": len(signal)}
    names, member = np.unique(families, return_inverse=True)
    rng = np.random.default_rng(core.SEED)
    draws = np.empty(core.DRAWS)
    for i in range(core.DRAWS):
        weight = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))[member]  # fmt: skip
        r, s = (v - np.average(v, weights=weight) for v in (residual, signal))
        draws[i] = (weight * r * s).sum() / np.sqrt(
            (weight * r * r).sum() * (weight * s * s).sum()
        )
    return {
        "r": float(np.corrcoef(residual, signal)[0, 1]),
        "ci": [float(q) for q in np.quantile(draws, (0.025, 0.975))],
        "slides": len(signal),
    }


def compare(
    target: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    families: np.ndarray,
) -> dict:
    """Paired E563-style contrast plus the project go rule."""
    contrast = core.paired_contrast(
        target, candidate, baseline, core.cohort_draws(target, families)
    )
    return {
        "candidate": core.arm_metrics(target, candidate),
        "contrast": contrast,
        **core.miss_transitions(target, candidate, baseline),
        "go": bool(
            contrast["delta_auroc"] >= MIN_DELTA_AUROC
            and contrast["delta_auroc_ci"][0] > 0
            and contrast["delta_index_mae_ci"][1] <= 0
        ),
    }
