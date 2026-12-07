"""Compare scalar and expected-dropout penalties at matched effective degrees of freedom."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, eigvalsh
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from scripts.ml import run_e521_l2_dropout_expectation as e521
from scripts.ml.e147_cluster_feature_contract import sealed


REFERENCE = "dropout_clean"
CANDIDATE = "capacity_matched_ridge"
REFERENCE_PATH = (
    "outputs/experiment-overview/evidence/"
    "e521-l2-dropout-expectation-aggregate-20261207.json"
)
REFERENCE_SHA = "56a832b56e541f040644b45c4d563f58eb5a3e8633b514f143650c0600b2e764"
REFERENCE_ATOL = 1e-10
DF_ATOL = 1e-6
MIN_DRIFT_REDUCTION = 0.20
BIAS_PENALTY = e521.DECAY / 2
REFERENCE_DROPOUT = 0.5


def nonnegative_spectrum(eigenvalues):
    if not np.isfinite(eigenvalues).all() or eigenvalues[0] < -1e-8:
        raise ValueError("Invalid feature Gram matrix spectrum")
    return np.maximum(eigenvalues, 0)


def kernel_df(kernel):
    """Trace of K(K+I)^-1, with K = A P^-1 A^T for the penalized design."""
    spectrum = nonnegative_spectrum(eigvalsh(kernel, check_finite=False))
    return float((spectrum / (spectrum + 1)).sum())


def match_capacity(train):
    """Choose one scalar penalty from fit-side clean features without their targets."""
    n = len(train)
    scaled = train / np.sqrt(n)
    bias = np.full(n, 1 / np.sqrt(n))
    bias_kernel = np.outer(bias, bias) / BIAS_PENALTY
    gram = scaled @ scaled.T
    dropout_penalties = BIAS_PENALTY + np.square(scaled).sum(axis=0)
    preconditioned = scaled / np.sqrt(dropout_penalties)
    target_df = kernel_df(preconditioned @ preconditioned.T + bias_kernel)
    eigenvalues, eigenvectors = eigh(gram, check_finite=False)
    spectrum = nonnegative_spectrum(eigenvalues)
    bias_weights = np.square(eigenvectors.T @ bias)

    def scalar_df(penalty):
        # Sherman-Morrison for the fixed bias kernel. Reuse the feature spectrum.
        inverse = penalty / (penalty + spectrum)
        numerator = bias_weights @ np.square(inverse)
        denominator = BIAS_PENALTY + bias_weights @ inverse
        return (spectrum / (penalty + spectrum)).sum() + numerator / denominator

    lower, upper = dropout_penalties.min(), dropout_penalties.max()
    if abs(scalar_df(lower) - target_df) <= DF_ATOL / 10:
        penalty = lower
    elif abs(scalar_df(upper) - target_df) <= DF_ATOL / 10:
        penalty = upper
    else:
        penalty = brentq(
            lambda value: scalar_df(value) - target_df, lower, upper, xtol=1e-12
        )
    achieved_df = kernel_df(gram / penalty + bias_kernel)
    if abs(achieved_df - target_df) > DF_ATOL:
        raise ValueError("Matched scalar effective degrees of freedom missed tolerance")
    return float(penalty), target_df, achieved_df


def predict(parameters, clean, combined):
    weights, bias = parameters[:-1], parameters[-1]
    return np.stack((clean @ weights + bias, combined @ weights + bias))


def replay_dropout_clean(partitions, target, clean, combined):
    scores = np.full((2, len(target)), np.nan)
    for _, fit, held in partitions:
        gram, rhs = e521.objective_system((clean[fit],), target[fit], REFERENCE_DROPOUT)
        parameters = cho_solve(cho_factor(gram, check_finite=False), rhs)
        scores[:, held] = predict(parameters, clean[held], combined[held])
    if not np.isfinite(scores).all():
        raise ValueError("Expected finite reference predictions in every held fold")
    return scores


def checked_reference(path, ids, target, scores):
    """Replay the published E521 dropout-clean aggregates and directional counts."""
    receipt = json.loads(sealed(path, REFERENCE_SHA).read_bytes())
    if (
        receipt["experiment"] != "E521"
        or receipt["scope"] != "original_training_family_fold_oof"
        or receipt["input_sha256"] != e521.BINDS
        or receipt["training_slides"] != len(ids)
        or receipt["folds"] != 5
        or receipt["coupled_decay"] != e521.DECAY
        or any(
            receipt[name]
            for name in (
                "clean_archive_members_decoded",
                "test_inputs",
                "detector_inputs",
                "raw_bag_inputs",
            )
        )
    ):
        raise ValueError("Unexpected E521 reference scope")
    expected = receipt["arm_metrics"][REFERENCE]
    differences = [
        abs(
            float(np.abs(scores[1] - scores[0]).mean())
            - expected["mean_absolute_view_drift"]
        )
    ]
    for name, view in zip(("clean", "combined"), scores, strict=True):
        observed = e521.point_estimates(target, view)
        if set(observed) != set(expected[name]):
            raise ValueError("E521 reference metric schema changed")
        for key, value in observed.items():
            agreed = expected[name][key]
            if isinstance(agreed, int) and value != agreed:
                raise ValueError("E521 reference sign counts did not replay")
            differences.append(abs(value - agreed))
    for policy, fixed in (("zero_cutoff", False), ("coverage_662", True)):
        observed = e521.directional_transitions(
            target, *scores, ids, fixed_coverage=fixed
        )
        if observed != receipt["strong_directional_transitions"][policy][REFERENCE]:
            raise ValueError("E521 reference directional counts did not replay")
    if max(differences) > REFERENCE_ATOL or not np.isfinite(differences).all():
        raise ValueError("E521 reference aggregate did not replay within tolerance")
    return float(max(differences))


def fit_matched(partitions, target, clean, combined):
    scores = np.full((2, len(target)), np.nan)
    capacities = []
    for fold, fit, held in partitions:
        train = clean[fit]
        penalty, target_df, observed_df = match_capacity(train)
        capacities.append(
            {
                "fold": fold,
                "fit_slides": len(fit),
                "held_slides": len(held),
                "scalar_weight_penalty": penalty,
                "expected_dropout_df": target_df,
                "scalar_df": observed_df,
                "absolute_df_difference": abs(observed_df - target_df),
            }
        )
        gram, rhs = e521.objective_system((train,), target[fit], 0)
        gram[np.diag_indices(train.shape[1])] += penalty - BIAS_PENALTY
        parameters = cho_solve(cho_factor(gram, check_finite=False), rhs)
        scores[:, held] = predict(parameters, clean[held], combined[held])
    if not np.isfinite(scores).all():
        raise ValueError(
            "Expected finite capacity-matched predictions in every held fold"
        )
    return scores, capacities


def evaluate(ids, families, target, reference, candidate):
    draws = e521.stratified_record_draws(target >= 0, families, e521.DRAWS, e521.SEED)
    reference_drift = np.abs(reference[1] - reference[0])
    candidate_drift = np.abs(candidate[1] - candidate[0])
    delta = candidate_drift - reference_drift
    reference_mean = float(reference_drift.mean())
    if reference_mean <= 0:
        raise ValueError("Drift ratio requires positive E521 reference drift")
    relative_reduction = -float(delta.mean()) / reference_mean
    drift_ci = e521.interval([delta[draw].mean() for draw in draws])
    clean_mae_delta = np.abs(target - candidate[0]) - np.abs(target - reference[0])
    mae_ci = e521.interval([clean_mae_delta[draw].mean() for draw in draws])
    auc_ci = e521.interval(
        e521.auc_draws(target >= 0, candidate[0], draws)
        - e521.auc_draws(target >= 0, reference[0], draws)
    )
    transitions = {}
    for view, baseline_scores, candidate_scores in zip(
        ("clean", "combined"), reference, candidate, strict=True
    ):
        transitions[view] = {}
        for policy, fixed in (("zero_cutoff", False), ("coverage_662", True)):
            report = e521.directional_transitions(
                target, baseline_scores, candidate_scores, ids, fixed_coverage=fixed
            )
            for risk in ("strong_high_risk", "strong_low_risk"):
                row = report[risk]
                row["delta_misses"] = row["after_misses"] - row["before_misses"]
                row["before_correct_answers"] = (
                    row["before_answered"] - row["before_misses"]
                )
                row["after_correct_answers"] = (
                    row["after_answered"] - row["after_misses"]
                )
            transitions[view][policy] = report
    gates = {
        "drift_relative_reduction_at_least_20_percent": relative_reduction
        >= MIN_DRIFT_REDUCTION,
        "drift_delta_95_upper_below_zero": drift_ci[1] < 0,
        "clean_auroc_95_lower_at_least_minus_003": auc_ci[0] >= e521.MIN_AUROC_DELTA,
        "clean_mae_95_upper_at_most_plus_001": mae_ci[1] <= e521.MAX_MAE_DELTA,
        "no_introduced_strong_high_risk_misses_on_either_view": all(
            row["strong_high_risk"]["introduced"] == 0
            for policies in transitions.values()
            for row in policies.values()
        ),
        "clean_no_introduced_strong_low_risk_misses": all(
            row["strong_low_risk"]["introduced"] == 0
            for row in transitions["clean"].values()
        ),
    }
    arm_metrics = {
        arm: {
            view: e521.point_estimates(target, values)
            for view, values in zip(("clean", "combined"), scores, strict=True)
        }
        for arm, scores in ((REFERENCE, reference), (CANDIDATE, candidate))
    }
    return {
        "arm_metrics": arm_metrics,
        "mean_absolute_view_drift": {
            REFERENCE: reference_mean,
            CANDIDATE: float(candidate_drift.mean()),
            "delta": float(delta.mean()),
            "paired_family_ci95": drift_ci,
            "relative_reduction": relative_reduction,
        },
        "clean_retention": {
            "delta_auroc": arm_metrics[CANDIDATE]["clean"]["auroc"]
            - arm_metrics[REFERENCE]["clean"]["auroc"],
            "delta_auroc_ci95": auc_ci,
            "delta_index_mae": float(clean_mae_delta.mean()),
            "delta_index_mae_ci95": mae_ci,
        },
        "clean_score_spread": {
            arm: {
                "population_standard_deviation": float(scores[0].std()),
                "score_quantiles_05_50_95": np.quantile(
                    scores[0], (0.05, 0.5, 0.95)
                ).tolist(),
                "median_absolute_score": float(np.median(np.abs(scores[0]))),
            }
            for arm, scores in ((REFERENCE, reference), (CANDIDATE, candidate))
        },
        "strong_directional_transitions": transitions,
        "advancement_gates": gates,
        "passes_advancement_gates": all(gates.values()),
    }


def run(config):
    if set(config) != {"e521_inputs", "e521_aggregate"}:
        raise ValueError("Unexpected E522 input configuration")
    inputs = e521.pin_inputs(config["e521_inputs"])
    e521.verify_manifests(inputs)
    ids, families, folds, target, clean, combined, e492_reference = e521.read_training(
        inputs
    )
    clean, combined = clean.astype(np.float64), combined.astype(np.float64)
    with threadpool_limits(limits=4, user_api="blas"):
        partitions, e492_delta = e521.replay_reference(
            ids, families, folds, target, clean, e492_reference
        )
        reference = replay_dropout_clean(partitions, target, clean, combined)
        e521_delta = checked_reference(
            Path(config["e521_aggregate"]), ids, target, reference
        )
        candidate, capacities = fit_matched(partitions, target, clean, combined)
        summary = evaluate(ids, families, target, reference, candidate)
    return {
        "experiment": "E522",
        "scope": "original_training_family_fold_oof",
        "training_slides": len(ids),
        "normalized_families": len(set(families)),
        "folds": len(partitions),
        "input_sha256": e521.BINDS | {"e521_aggregate": REFERENCE_SHA},
        "clean_archive_members_decoded": [],
        "test_inputs": [],
        "detector_inputs": [],
        "raw_bag_inputs": [],
        "reference_dropout": REFERENCE_DROPOUT,
        "bias_penalty": BIAS_PENALTY,
        "df_tolerance": DF_ATOL,
        "fold_effective_df": capacities,
        "paired_family_bootstrap_draws": e521.DRAWS,
        "paired_family_bootstrap_seed": e521.SEED,
        "e521_dropout_clean_aggregate_max_abs_delta": e521_delta,
        "e521_dropout_clean_aggregate_tolerance": REFERENCE_ATOL,
        "e492_raw_l2_alpha100_oof_max_abs_delta": e492_delta,
        "e492_raw_l2_alpha100_oof_tolerance": e521.PARITY_ATOL,
    } | summary


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if os.path.lexists(args.output):
            raise ValueError("Expected new scratch output")
        report = run(json.loads(args.config.read_bytes()))
        encoded = json.dumps(report, allow_nan=False, sort_keys=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(encoded + "\n")
        print(encoded, flush=True)
    except e521.CleanParityError as error:
        parser.exit(1, f"E522 stopped at clean-reference parity. {error}\n")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        EOFError,
        np.linalg.LinAlgError,
    ) as error:
        parser.exit(
            1, f"E522 stopped before publishing a result ({type(error).__name__})\n"
        )


if __name__ == "__main__":
    main()
