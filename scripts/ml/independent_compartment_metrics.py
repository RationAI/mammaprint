"""Paired independent-cohort metrics for the locked compartment scores."""

from __future__ import annotations

import numpy as np

from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
    validation_metrics,
)


PRIMARY = ("l2_cm5", "til_summary")
TIL_INCREMENT = ("til_calibrated_l2", "til_summary")
L4 = ("l4_baseline", "l4_fusion")
STRONG_INDEX = 0.30


def _patient_codes(patients: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    values = np.asarray(patients)
    if values.shape != shape:
        raise ValueError("Patient IDs must match the one-dimensional target")
    codes = {}
    result = np.empty(len(values), dtype=np.intp)
    for row, patient in enumerate(values.tolist()):
        if isinstance(patient, (str, bytes)):
            valid = bool(patient.strip())
        else:
            valid = (
                isinstance(patient, (int, float, np.integer, np.floating))
                and not isinstance(patient, (bool, np.bool_))
                and np.isfinite(patient)
            )
        if not valid:
            raise ValueError("Each slide must have a nonblank, finite patient ID")
        result[row] = codes.setdefault(patient, len(codes))
    return result


def _cohort(labels: np.ndarray, patients: np.ndarray, strong: np.ndarray) -> dict:
    _, patient_indices, counts = np.unique(
        patients, return_inverse=True, return_counts=True
    )
    a_counts = np.bincount(patient_indices[labels], minlength=len(counts))
    return {
        "slides": len(labels),
        "patients": len(counts),
        "patients_with_multiple_slides": int(np.count_nonzero(counts > 1)),
        "patients_with_mixed_assay_signs": int(
            np.count_nonzero((a_counts > 0) & (a_counts < counts))
        ),
        "class_a_slides": int(labels.sum()),
        "class_b_slides": int(np.count_nonzero(~labels)),
        "strong_slides": int(strong.sum()),
    }


def _model_metrics(
    target: np.ndarray, scores: np.ndarray, wrong: np.ndarray, strong: np.ndarray
) -> dict:
    observed = validation_metrics(target, scores)
    return {
        "auroc": observed["val_auroc"],
        "index_mae": observed["val_index_mae"],
        "balanced_accuracy": observed["val_balanced_accuracy"],
        "recall_a": observed["val_recall_a"],
        "recall_b": observed["val_recall_b"],
        "wrong_signs": int(wrong.sum()),
        "strong_wrong_signs": int(np.count_nonzero(wrong & strong)),
    }


def _evaluate_pair(
    target: np.ndarray,
    patients: np.ndarray,
    scores: dict[str, np.ndarray],
    pair: tuple[str, str],
    replicates: int,
    seed: int,
    *,
    draws: list[np.ndarray] | None = None,
) -> dict:
    labels = target >= 0
    strong = np.abs(target) >= STRONG_INDEX
    available = _cohort(labels, patients, strong)
    result = {
        "status": "evaluated",
        "cohort": available,
        "models": {},
        "comparison": None,
    }
    if not scores:
        result["status"] = "not_requested"
        return result
    if not len(target):
        result["status"] = "no_paired_rows"
        return result
    if not (labels.any() and (~labels).any()):
        result["status"] = "one_class"
        return result

    reference, candidate = pair
    baseline, challenger = scores[reference], scores[candidate]
    wrong_reference = (baseline >= 0) != labels
    wrong_candidate = (challenger >= 0) != labels
    baseline_metrics = _model_metrics(target, baseline, wrong_reference, strong)
    candidate_metrics = _model_metrics(target, challenger, wrong_candidate, strong)
    result["models"] = {reference: baseline_metrics, candidate: candidate_metrics}

    # Keep all slides from each drawn patient together, including mixed-sign patients.
    if draws is None:
        draws = stratified_record_draws(labels, patients, replicates, seed)
    auroc_deltas = auc_draws(labels, challenger, draws) - auc_draws(
        labels, baseline, draws
    )
    error_deltas = np.abs(target - challenger) - np.abs(target - baseline)
    mae_deltas = np.fromiter(
        (error_deltas[draw].mean() for draw in draws), dtype=float, count=replicates
    )
    corrected = wrong_reference & ~wrong_candidate
    introduced = ~wrong_reference & wrong_candidate
    result["comparison"] = {
        "candidate": candidate,
        "reference": reference,
        "delta_auroc": candidate_metrics["auroc"] - baseline_metrics["auroc"],
        "delta_index_mae": candidate_metrics["index_mae"]
        - baseline_metrics["index_mae"],
        "delta_auroc_ci95": np.quantile(auroc_deltas, [0.025, 0.975]).tolist(),
        "delta_index_mae_ci95": np.quantile(mae_deltas, [0.025, 0.975]).tolist(),
        "wrong_signs_corrected": int(corrected.sum()),
        "wrong_signs_introduced": int(introduced.sum()),
        "strong_wrong_signs_corrected": int(np.count_nonzero(corrected & strong)),
        "strong_wrong_signs_introduced": int(np.count_nonzero(introduced & strong)),
        "bootstrap": {
            "replicates": replicates,
            "seed": seed,
            "unit": "patient",
            "stratification": "observed patient assay-sign pattern",
        },
    }
    return result


def evaluate_scores(
    target: np.ndarray,
    patients: np.ndarray,
    predictions: dict[str, np.ndarray],
    replicates: int,
    seed: int,
) -> dict:
    """Compare TIL to both full-roster controls and L4 to its matched baseline."""
    target = np.asarray(target, dtype=float)
    if target.ndim != 1 or not len(target) or not np.isfinite(target).all():
        raise ValueError("Expected a nonempty one-dimensional finite assay target")
    labels = target >= 0
    if not (labels.any() and (~labels).any()):
        raise ValueError("The primary independent cohort requires both assay signs")
    patient_codes = _patient_codes(patients, target.shape)
    if (
        isinstance(replicates, (bool, np.bool_))
        or not isinstance(replicates, (int, np.integer))
        or replicates < 1
    ):
        raise ValueError("Bootstrap replicates must be a positive integer")
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or seed < 0
    ):
        raise ValueError("Bootstrap seed must be a nonnegative integer")
    replicates, seed = int(replicates), int(seed)

    names = set(predictions)
    required = {*PRIMARY, *TIL_INCREMENT}
    if not required <= names or names - (required | set(L4)):
        raise ValueError(
            "Expected l2_cm5, til_calibrated_l2, and til_summary "
            "with an optional matched L4 pair"
        )
    if len(names.intersection(L4)) == 1:
        raise ValueError("l4_baseline and l4_fusion must be provided together")
    scores = {
        name: np.asarray(values, dtype=float) for name, values in predictions.items()
    }
    if any(values.shape != target.shape for values in scores.values()):
        raise ValueError("Prediction arrays must match the one-dimensional target")
    if any(not np.isfinite(scores[name]).all() for name in required):
        raise ValueError(
            "The full-roster predictions must cover every slide with finite scores"
        )

    l4_scores = {}
    paired = np.zeros(len(target), dtype=bool)
    if L4[0] in scores:
        baseline, challenger = (scores[name] for name in L4)
        if np.isinf(baseline).any() or np.isinf(challenger).any():
            raise ValueError("The optional L4 predictions support finite scores or NaN")
        paired = np.isfinite(baseline)
        if not np.array_equal(paired, np.isfinite(challenger)):
            raise ValueError(
                "The optional L4 prediction arrays must share the same finite rows"
            )
        l4_scores = {name: scores[name][paired] for name in L4}
    full_draws = stratified_record_draws(labels, patient_codes, replicates, seed)
    results = {
        name: _evaluate_pair(
            target, patient_codes, scores, pair, replicates, seed, draws=full_draws
        )
        for name, pair in (("primary", PRIMARY), ("til_increment", TIL_INCREMENT))
    }
    results["l4"] = _evaluate_pair(
        target[paired], patient_codes[paired], l4_scores, L4, replicates, seed
    )
    return results
