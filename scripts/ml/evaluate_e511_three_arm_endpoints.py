"""Frozen E511 endpoint arithmetic for prejoined scores and assay outcomes."""

import hashlib

import numpy as np
from scipy.stats import beta

from scripts.ml.fit_magnification_mask_screen import auc_draws, stratified_record_draws
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.run_e492_nested_optimus_mitosis import INCUMBENT, OPTIMUS


DENSITY = OPTIMUS + "_mitosis"
ARMS = (INCUMBENT, OPTIMUS, DENSITY)
CONTRASTS = ((OPTIMUS, INCUMBENT), (DENSITY, OPTIMUS), (DENSITY, INCUMBENT))
NOMINAL_ANSWER_NUMERATOR = 662
NOMINAL_ANSWER_DENOMINATOR = 1428
FROZEN_ABSOLUTE_CUTOFFS = {
    INCUMBENT: 0.155319934171661,
    OPTIMUS: 0.1581987748495105,
    DENSITY: 0.15919686554604578,
}


def strong_high_risk_guard(target, candidate, baseline):
    strong = target <= -0.30
    n = int(strong.sum())
    old_miss = baseline[strong] >= 0
    new_miss = candidate[strong] >= 0
    introduced = int((new_miss & ~old_miss).sum())
    corrected = int((old_miss & ~new_miss).sum())
    upper = delta = None
    if n:
        delta = (introduced - corrected) / n
        introduced_upper = (
            1.0 if introduced == n else beta.ppf(0.975, introduced + 1, n - introduced)
        )
        corrected_lower = (
            0.0 if corrected == 0 else beta.ppf(0.025, corrected, n - corrected + 1)
        )
        upper = float(introduced_upper - corrected_lower)
    return {
        "strong_high_risk_patients": n,
        "baseline_misses": int(old_miss.sum()),
        "candidate_misses": int(new_miss.sum()),
        "introduced": introduced,
        "corrected": corrected,
        "delta_miss_rate": delta,
        "one_sided_95_upper": upper,
        "margin": 0.0,
        "passes": bool(n and delta <= 0 and upper <= 0),
    }


def answer_summary(target, score, keep):
    answered = int(keep.sum())
    high = target < 0
    strong = target <= -0.30
    high_total = int(high.sum())
    nonnegative_total = len(target) - high_total
    return {
        "answered": answered,
        "coverage": answered / len(target),
        "agreement": float(((target[keep] >= 0) == (score[keep] >= 0)).mean())
        if answered
        else None,
        "answered_strong_high_risk": int((keep & strong).sum()),
        "missed_strong_high_risk": int((keep & strong & (score >= 0)).sum()),
        "deferred_high_risk": int((~keep & high).sum()),
        "deferred_nonnegative": int((~keep & ~high).sum()),
        "deferral_fraction_high_risk": int((~keep & high).sum()) / high_total,
        "deferral_fraction_nonnegative": int((~keep & ~high).sum()) / nonnegative_total,
    }


def fixed_coverage_mask(score, opaque_ids):
    ranking = [
        hashlib.sha256(f"20261206:{case}".encode()).hexdigest() for case in opaque_ids
    ]
    order = np.lexsort((ranking, -np.abs(score)))
    keep = np.zeros(len(score), dtype=bool)
    k = len(score) * NOMINAL_ANSWER_NUMERATOR // NOMINAL_ANSWER_DENOMINATOR
    keep[order[:k]] = True
    return keep


def evaluate(target, opaque_ids, scores):
    """Evaluate one independently linked patient per row with already frozen scores."""
    target = np.asarray(target, dtype=float)
    ids = np.asarray(opaque_ids, dtype=str)
    labels = target >= 0
    if (
        target.ndim != 1
        or ids.shape != target.shape
        or not np.isfinite(target).all()
        or set(labels.tolist()) != {False, True}
        or len(set(ids)) != len(ids)
        or np.any(ids == "")
        or set(scores) != set(ARMS)
    ):
        raise ValueError("Require one common assay-linked cohort and all frozen arms")

    prepared = {arm: np.asarray(scores[arm], dtype=float) for arm in ARMS}
    if any(
        s.shape != target.shape
        or not np.isfinite(s).all()
        for s in prepared.values()
    ):
        raise ValueError("Require finite aligned scores and frozen margin cutoffs")
    draws = stratified_record_draws(labels, ids, 2000, 20261206)
    stats = {arm: point_estimates(target, s) for arm, s in prepared.items()}
    auc = {arm: auc_draws(labels, s, draws) for arm, s in prepared.items()}
    mae = {
        arm: np.array([np.abs(target[draw] - s[draw]).mean() for draw in draws])
        for arm, s in prepared.items()
    }
    contrasts = []
    for candidate, baseline in CONTRASTS:
        diff = stats[candidate]["auroc"] - stats[baseline]["auroc"]
        interval = np.quantile(auc[candidate] - auc[baseline], [0.025, 0.975]).tolist()
        guard = strong_high_risk_guard(target, prepared[candidate], prepared[baseline])
        contrasts.append(
            {
                "candidate": candidate,
                "baseline": baseline,
                "delta_auroc": float(diff),
                "delta_auroc_ci": interval,
                "delta_index_mae": stats[candidate]["index_mae"]
                - stats[baseline]["index_mae"],
                "delta_index_mae_ci": np.quantile(
                    mae[candidate] - mae[baseline], [0.025, 0.975]
                ).tolist(),
                "strong_high_risk": guard,
                "passes_both": bool(
                    diff >= 0.005 and interval[0] > 0 and guard["passes"]
                ),
            }
        )
    return {
        "patients": len(target),
        "arm_metrics": stats,
        "paired_contrasts": contrasts,
        "fixed_numeric_cutoffs": {
            arm: answer_summary(target, s, np.abs(s) >= FROZEN_ABSOLUTE_CUTOFFS[arm])
            for arm, s in prepared.items()
        },
        "label_blind_fixed_coverage": {
            arm: answer_summary(target, s, fixed_coverage_mask(s, ids))
            for arm, s in prepared.items()
        },
    }
