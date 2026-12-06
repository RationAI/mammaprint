"""Audit recorded-index sign probabilities with fully nested training OOF scores."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, root
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml import fit_e147_cluster_conditional_ridge as ridge
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws


PROTOCOL_SHA = "6255d11291efdae2eadd560f9c317e04bd26055b8613862e935e2d22a235feb9"
ALPHA = (100.0,)
PENALTY = 1.0
BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 157
ARMS = ("prevalence", "platt")
BIN_EDGES = np.arange(11) / 10


def score_part(base, target, part):
    values, _ = ridge.ridge_predictions(base, None, part.fit, part.held, target, ALPHA)
    return values[:, 0]


def inner_scores(data, base, parts, target, outer, bank=None):
    outer_part = parts[f"o{outer}"]
    calibrator = np.full(len(target), np.nan)
    ledger = []
    for inner in ridge.FOLDS:
        if inner == outer:
            continue
        a, b = sorted((outer, inner))
        name = f"o{a}_i{b}"
        part = parts[name]
        valid = (data.folds[part.held] == inner) & np.isin(part.held, outer_part.fit)
        assessment = part.held[valid]
        if (
            not len(assessment)
            or np.isin(data.families[assessment], data.families[outer_part.held]).any()
            or np.isin(data.families[part.fit], data.families[part.held]).any()
        ):
            raise ValueError(
                "An inner calibration fit or assessment shares a held family"
            )
        values = score_part(base, target, part) if bank is None else bank[name]
        calibrator[assessment] = values[valid]
        ledger.append(
            {
                "inner_fold": inner,
                "head_fit_rows": len(part.fit),
                "inner_assessment_rows": len(assessment),
            }
        )
    if not np.array_equal(np.flatnonzero(np.isfinite(calibrator)), outer_part.fit):
        raise ValueError(
            "The inner held scores do not exactly cover the outer calibration rows"
        )
    return calibrator[outer_part.fit], ledger


def calibration_fit(inner_score, event, independent=False):
    feature = -inner_score
    center, sd = float(feature.mean()), float(feature.std())
    prevalence = float(event.mean())
    if not (sd > 0 and 0 < prevalence < 1):
        raise ValueError(
            "Each calibration fit requires score variation and both reference signs"
        )
    z = np.column_stack((np.ones(len(feature)), (feature - center) / sd))

    def gradient(beta):
        return z.T @ (expit(z @ beta) - event) + np.array([0.0, PENALTY * beta[1]])

    def hessian(beta):
        p = expit(z @ beta)
        return z.T @ (z * (p * (1 - p))[:, None]) + np.diag((0.0, PENALTY))

    start = np.array([logit(prevalence), 0.0])
    main = root(gradient, start, jac=hessian, options={"xtol": 1e-11}).x
    if not np.isfinite(main).all() or np.max(np.abs(gradient(main))) > 1e-8:
        raise ValueError(
            "Fixed Platt fit did not attain the requested gradient accuracy"
        )
    agreement = None
    if independent:

        def loss(beta):
            values = z @ beta
            return (
                np.sum(np.logaddexp(0.0, values) - event * values)
                + 0.5 * PENALTY * beta[1] ** 2
            )

        alt = minimize(
            loss,
            start,
            method="trust-exact",
            jac=gradient,
            hess=hessian,
            options={"gtol": 1e-7},
        ).x
        agreement = float(np.max(np.abs(expit(z @ main) - expit(z @ alt))))
        if agreement > 1e-7 or not np.isfinite(alt).all():
            raise ValueError("Independent probability optimization differs")
    return {
        "prevalence_logit": float(start[0]),
        "mean_negated_score": center,
        "sd_negated_score": sd,
        "platt_intercept": float(main[0]),
        "platt_slope": float(main[1]),
    }, agreement


def probability_logits(score, parameters):
    z = (-score - parameters["mean_negated_score"]) / parameters["sd_negated_score"]
    return np.column_stack(
        (
            np.full(len(score), parameters["prevalence_logit"]),
            parameters["platt_intercept"] + parameters["platt_slope"] * z,
        )
    )


def assess_probabilities(data, base, parts, target, fixed):
    logits = np.full((len(target), len(ARMS)), np.nan)
    outside_inner = np.zeros(len(target), dtype=bool)
    folds = {}
    bank = {
        name: score_part(base, target, part)
        for name, part in parts.items()
        if len(part.held_folds) == 2
    }
    for outer in ridge.FOLDS:
        part = parts[f"o{outer}"]
        score, audit = inner_scores(data, base, parts, target, outer, bank)
        fit_target = target[part.fit] < 0
        parameters, alternate_error = calibration_fit(
            score, fit_target, independent=True
        )
        held_score = fixed[part.held]
        logits[part.held] = probability_logits(held_score, parameters)
        outside_inner[part.held] = (held_score < score.min()) | (
            held_score > score.max()
        )

        # This includes outer relatives in other original folds, rather than only held rows.
        family_mask = np.isin(data.families, data.families[part.held])
        changed_target = target.copy()
        changed_target[family_mask] = 3 - 10 * target[family_mask]
        changed_inner, changed_audit = inner_scores(
            data, base, parts, changed_target, outer
        )
        np.testing.assert_array_equal(changed_inner, score)
        changed_params, _ = calibration_fit(changed_inner, changed_target[part.fit] < 0)
        changed_held = score_part(base, changed_target, part)
        np.testing.assert_array_equal(changed_held, held_score)
        np.testing.assert_array_equal(
            probability_logits(changed_held, changed_params), logits[part.held]
        )
        if changed_params != parameters or audit != changed_audit:
            raise ValueError(
                "Outer-family changes affected calibration or its fit roster"
            )
        folds[outer] = {
            "held_rows": len(part.held),
            "eligible_calibration_rows": len(part.fit),
            "outer_families_perturbed_rows": int(family_mask.sum()),
            "inner_partitions": audit,
            "fit_parameters": parameters,
            "independent_probability_fit_max_abs_difference": alternate_error,
            "held_family_target_change_left_calibration_exact": True,
        }
    if not np.isfinite(logits).all():
        raise ValueError("Missing grouped OOF probabilities")
    return logits, outside_inner, folds


def loss_arrays(event, logits):
    probs = expit(logits)
    return (
        probs,
        (probs - event[:, None]) ** 2,
        np.logaddexp(0, logits) - event[:, None] * logits,
    )


def metrics(event, probs, brier, loss):
    result = {"slides": len(event), "recorded_negative": int(event.sum())}
    if len(event):
        observed = float(event.mean())
        result.update(
            observed_negative_fraction=observed,
            arms={
                arm: {
                    "predicted_negative_fraction": float(probs[:, i].mean()),
                    "predicted_minus_observed_negative_fraction": float(
                        probs[:, i].mean() - observed
                    ),
                    "brier": float(brier[:, i].mean()),
                    "log_loss": float(loss[:, i].mean()),
                }
                for i, arm in enumerate(ARMS)
            },
        )
    return result


def reliability(event, p):
    bins = np.searchsorted(BIN_EDGES[1:-1], p, side="right")
    result = []
    for i, (lo, hi) in enumerate(pairwise(BIN_EDGES)):
        selected = bins == i
        result.append(
            {
                "lower": float(lo),
                "upper": float(hi),
                "slides": int(selected.sum()),
                "mean_predicted": float(p[selected].mean()) if selected.any() else None,
                "observed_negative_fraction": float(event[selected].mean())
                if selected.any()
                else None,
            }
        )
    return result


def all_summaries(target, score, outside_inner, families, logits):
    event = target < 0
    probs, brier, loss = loss_arrays(event, logits)
    for i in range(len(ARMS)):
        if (
            abs(brier_score_loss(event, probs[:, i]) - brier[:, i].mean()) > 1e-13
            or abs(log_loss(event, probs[:, i]) - loss[:, i].mean()) > 1e-13
        ):
            raise ValueError("Independent proper-score implementation differs")
    draw = stratified_record_draws(event, families, BOOTSTRAPS, BOOTSTRAP_SEED)
    contrasts = {
        "delta_brier_platt_minus_prevalence": brier[:, 1] - brier[:, 0],
        "delta_log_loss_platt_minus_prevalence": loss[:, 1] - loss[:, 0],
        "platt_predicted_minus_observed": probs[:, 1] - event,
        "prevalence_predicted_minus_observed": probs[:, 0] - event,
    }
    paired = {
        name: {
            "estimate": float(values.mean()),
            "family_bootstrap_percentile_95": np.quantile(
                [values[d].mean() for d in draw], [0.025, 0.975]
            ).tolist(),
        }
        for name, values in contrasts.items()
    }
    absolute = np.abs(target)
    groups = {
        name: (absolute >= lo) & (absolute < hi)
        for name, lo, hi in (
            ("abs_index_0_to_0.05", 0, 0.05),
            ("abs_index_0.05_to_0.10", 0.05, 0.10),
            ("abs_index_0.10_to_0.20", 0.10, 0.20),
            ("abs_index_0.20_to_0.30", 0.20, 0.30),
        )
    }
    groups.update(
        strong_recorded_negative=target <= -0.30,
        strong_recorded_nonnegative=target >= 0.30,
        ridge_score_outside_unit_index_range=np.abs(score) > 1,
        ridge_score_outside_inner_oof_range=outside_inner,
    )
    return {
        "all_training_oof": metrics(event, probs, brier, loss),
        "paired": paired,
        "fixed_reliability_bins": {
            arm: reliability(event, probs[:, i]) for i, arm in enumerate(ARMS)
        },
        "descriptive_strata": {
            name: metrics(event[m], probs[m], brier[m], loss[m])
            for name, m in groups.items()
        },
    }


def run(args):
    ridge.sealed(args.protocol, PROTOCOL_SHA)
    data, roster = ridge.read_training(args.roster, args.pool)
    target = ridge.training_targets(args.mapping, roster, data)
    parts = ridge.compile_partitions(data)
    with threadpool_limits(2, user_api="blas"):
        x = data.mean.astype(np.float64)
        base = x @ x.T
        fixed = ridge.fixed_baseline(base, parts, target)
        exact = ridge.verify_reference(args.e130, data, target, fixed)
        logits, outside_inner, folds = assess_probabilities(
            data, base, parts, target, fixed
        )
        results = all_summaries(target, fixed, outside_inner, data.families, logits)
    result = {
        "scope": "probability_of_recorded_negative_index_training_grouped_oof_only",
        "protocol_sha256": PROTOCOL_SHA,
        "worker_sha256": file_digest(Path(__file__)),
        "reference_score_sha256": ridge.E130_SCORE_SHA,
        "partition_plan_sha256": ridge.canonical_sha(ridge.lock_contents(data, parts)),
        "roster_sha256": ridge.ROSTER_SHA,
        "mapping_sha256": ridge.MAPPING_SHA,
        "pool_sha256": ridge.CACHE_SHA,
        "numeric_reference_max_abs_difference": exact,
        "normalized_families": len(set(data.families)),
        "slope_l2_penalty": PENALTY,
        "paired_family_bootstraps": BOOTSTRAPS,
        "folds": folds,
    } | results
    ridge.write_json(args.output, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "pool", "mapping", "e130", "protocol", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    run(cli.parse_args())
