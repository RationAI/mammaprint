"""E645-1: run the E645 worker and report what its loss weights cost.

E645 showed fewer strong high-risk misses, but not the matching rise in low-risk
slides called high risk. For each weighted FCOS arm this module adds both kinds
of error against the unweighted arm, with paired bootstrap intervals.

It also lowers or raises the threshold of the unweighted arm until both arms call
the same number of low-risk slides high risk. A benefit that is gone at this
matched threshold is only a shift of the operating point.

The index is negative for high risk, so a score below the threshold is a
high-risk call.
"""

from __future__ import annotations

import numpy as np

from scripts.ml import run_e645_h1_e636_directional_loss as e645


EXPERIMENT = "E645-1"
PRIMARY_ARM = "ms_epi_stack_dir15_fcos_inter"


def call_errors(
    target: np.ndarray, score: np.ndarray, threshold: float, weights: np.ndarray
) -> dict[str, np.ndarray]:
    """Count the errors at ``threshold`` for each row of slide multiplicities."""
    high, called_high = target < 0, score < threshold
    missed = weights @ (high & ~called_high)
    false_high = weights @ (~high & called_high)
    recall_high = 1 - missed / (weights @ high)
    recall_low = 1 - false_high / (weights @ ~high)
    return {
        "strong_high_risk_misses": weights @ ((target <= -e645.STRONG) & ~called_high),
        "high_risk_called_low": missed,
        "low_risk_called_high": false_high,
        "wrong_calls": missed + false_high,
        "balanced_accuracy": (recall_high + recall_low) / 2,
    }


def compare(candidate: dict[str, np.ndarray], baseline: dict[str, np.ndarray]) -> dict:
    """Report row 0, the observed cohort, with intervals from the resampled rows."""
    result = {}
    for name, values in candidate.items():
        delta = values - baseline[name]
        result[name] = {
            "candidate": values[0].item(),
            "baseline": baseline[name][0].item(),
            "delta": delta[0].item(),
            "delta_ci": [float(q) for q in np.quantile(delta[1:], (0.025, 0.975))],
        }
    return result


def matched_threshold(
    target: np.ndarray, candidate: np.ndarray, baseline: np.ndarray
) -> float:
    """Return the baseline threshold with the candidate's false high-risk calls at 0.

    Of all thresholds with that count, this is the highest. It gives the baseline
    its fewest high-risk misses, so it never favors the candidate.
    """
    low_risk = target >= 0
    false_high = np.count_nonzero(candidate[low_risk] < 0)
    return float(np.sort(baseline[low_risk])[false_high])


def tradeoff(
    target: np.ndarray, families: np.ndarray, scores: dict[str, np.ndarray]
) -> dict:
    """Compare every weighted FCOS arm with its unweighted arm on the E645 draws."""
    draws = e645.stratified_record_draws(target >= 0, families, e645.DRAWS, e645.SEED)
    slides = len(target)
    weights = np.stack(
        [np.bincount(draw, minlength=slides) for draw in (np.arange(slides), *draws)]
    )
    arms = {}
    for prefix in ("c24_epi", "ms_epi"):
        baseline = f"{prefix}_stack_ols_fcos_inter"
        unweighted = call_errors(target, scores[baseline], 0.0, weights)
        for level in ("stack", "full"):
            for mode in ("dir15", "dir20", "sym20"):
                arm = f"{prefix}_{level}_{mode}_fcos_inter"
                errors = call_errors(target, scores[arm], 0.0, weights)
                threshold = matched_threshold(target, scores[arm], scores[baseline])
                matched = call_errors(target, scores[baseline], threshold, weights)
                arms[arm] = {
                    "baseline": baseline,
                    "same_threshold": compare(errors, unweighted),
                    "matched_baseline_threshold": threshold,
                    "matched_low_risk_called_high": compare(errors, matched),
                }
    return {"primary_arm": PRIMARY_ARM, "arms": arms}


def main() -> None:
    summarize = e645.summarize_cohort

    def summarize_with_tradeoff(cohort, target, families, scores, witness):
        summary = summarize(cohort, target, families, scores, witness)
        return summary | {"tradeoff": tradeoff(target, families, scores)}

    e645.summarize_cohort = summarize_with_tradeoff
    # run_corrected_epithelium.py sets the rerun ID on this module, not on E645.
    e645.EXPERIMENT = EXPERIMENT
    e645.main()


if __name__ == "__main__":
    main()
