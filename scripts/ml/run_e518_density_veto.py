"""Evaluate fixed-budget H1 answer vetoes on the original training folds."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml.assemble_e492_train_inputs import LOCK_SHA
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    DENSITY,
    NOMINAL_ANSWER_NUMERATOR,
    answer_summary,
    fixed_coverage_mask,
)
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.run_e492_protected_fit import FitStageError, build_fit_inputs
from scripts.ml.run_e516_cross_scale_density import verify_parity, verify_reference


BASE = e492.OPTIMUS
MARGIN_VETO = "h1_margin_veto"
DENSITY_VETO = "h1_density_veto"
SWAP_BUDGET = 33
MIN_AGREEMENT_GAIN = 0.01
RIDGE_PENALTY = 1.0
STRONG_HIGH = -0.30
STRONG_LOW = 0.30


def h1_stacker(data, h1, gram, fit, held, *, include_density=False):
    """Rebuild the E492 score using only rows available to this stacker fit."""
    y = data.target.astype(float)
    key = "l1_optimus_1"
    inner_scores = np.full(len(y), np.nan)
    for _, inner_fit, inner_held in e492.cross_validation(
        fit, data.folds, data.families, y
    ):
        inner_scores[inner_held] = e492.base_scores(
            key, h1, gram, y, inner_fit, inner_held
        )
    formats = np.unique(data.formats[fit])
    years = np.unique(data.years[fit])
    outer_scores = e492.base_scores(key, h1, gram, y, fit, held)
    train = e492.stacker_inputs(
        inner_scores[fit], data.formats[fit], data.years[fit], formats, years
    )
    test = e492.stacker_inputs(
        outer_scores, data.formats[held], data.years[held], formats, years
    )
    output = {}
    for arm in (BASE, DENSITY) if include_density else (BASE,):
        if arm == DENSITY:
            density = np.log1p(data.density.astype(float))
            train = np.column_stack((train, density[fit]))
            test = np.column_stack((test, density[held]))
        beta, _, rank, _ = np.linalg.lstsq(train, y[fit], rcond=None)
        if rank != train.shape[1]:
            raise ValueError("Degenerate E492 H1 stacker design")
        output[arm] = test @ beta
    return output


def veto_logit(h1_fit, density_fit, target, h1_held, density_held):
    """Use weighted log loss and an unpenalized intercept to rank vetoes."""
    features = np.column_stack((h1_fit, density_fit))
    center = features.mean(axis=0)
    scale = features.std(axis=0, ddof=0)
    scale[scale == 0] = 1.0
    train = (features - center) / scale
    held = (np.column_stack((h1_held, density_held)) - center) / scale
    high = target < 0
    weights = np.where(target <= STRONG_HIGH, 2.0, 1.0)

    def objective(coef):
        intercept, slopes = coef[0], coef[1:]
        logits = intercept + train @ slopes
        loss = weights @ (np.logaddexp(0.0, logits) - high * logits)
        residual = weights * (expit(logits) - high)
        return (
            loss + 0.5 * RIDGE_PENALTY * (slopes @ slopes),
            np.r_[residual.sum(), train.T @ residual + RIDGE_PENALTY * slopes],
        )

    intercept = np.log(weights[high].sum() / weights[~high].sum())
    fit = minimize(
        objective,
        np.array([intercept, 0.0, 0.0]),
        method="L-BFGS-B",
        jac=True,
        bounds=((None, None), (None, 0.0), (None, None)),
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8, "maxls": 50},
    )
    if not fit.success or not np.isfinite(fit.x).all() or fit.x[1] > 0:
        raise ValueError("The constrained veto fit failed")
    return fit.x[0] + held @ fit.x[1:]


def fit(data):
    y = data.target.astype(float)
    h1 = data.features["l1_optimus_1"].astype(float)
    l2 = data.features["l2"].astype(float)
    h1_gram, l2_gram = h1 @ h1.T, l2 @ l2.T
    density = np.log1p(data.density.astype(float))
    predictions = {
        arm: np.full(len(y), np.nan) for arm in (e492.INCUMBENT, BASE, DENSITY)
    }
    veto = np.full(len(y), np.nan)
    for _, fit_rows, held in e492.cross_validation(
        np.arange(len(y)), data.folds, data.families, y
    ):
        for arm, scores in h1_stacker(
            data, h1, h1_gram, fit_rows, held, include_density=True
        ).items():
            predictions[arm][held] = scores
        predictions[e492.INCUMBENT][held] = e492.base_scores(
            "l2", l2, l2_gram, y, fit_rows, held
        )
        calibration = np.full(len(y), np.nan)
        for _, inner_fit, inner_held in e492.cross_validation(
            fit_rows, data.folds, data.families, y
        ):
            calibration[inner_held] = h1_stacker(
                data, h1, h1_gram, inner_fit, inner_held
            )[BASE]
        if not np.isfinite(calibration[fit_rows]).all():
            raise ValueError("Original inner assessments omitted calibration rows")
        veto[held] = veto_logit(
            calibration[fit_rows],
            density[fit_rows],
            y[fit_rows],
            predictions[BASE][held],
            density[held],
        )
    if not all(np.isfinite(s).all() for s in (*predictions.values(), veto)):
        raise ValueError("The original held folds were not fully scored")
    return predictions, veto


def matched_masks(ids, folds, base, density, veto):
    reference = fixed_coverage_mask(base, ids)
    if reference.sum() != NOMINAL_ANSWER_NUMERATOR:
        raise ValueError("Require the original 662-answer reference")
    fold_ids, fold_counts = np.unique(folds[reference], return_counts=True)
    quotas, remainder = np.divmod(fold_counts * SWAP_BUDGET, reference.sum())
    quota_order = np.lexsort((fold_ids, -remainder))
    quotas[quota_order[: SWAP_BUDGET - quotas.sum()]] += 1
    ties = np.array(
        [hashlib.sha256(f"20261206:{case}".encode()).hexdigest() for case in ids]
    )
    margin_arm, density_arm = reference.copy(), reference.copy()
    fold_swaps = {}
    for fold, quota in zip(fold_ids, quotas, strict=True):
        low = np.flatnonzero((folds == fold) & reference & (base >= 0))
        high = np.flatnonzero((folds == fold) & ~reference & (base < 0))
        if min(len(low), len(high)) < quota:
            raise ValueError("An original fold cannot fill its fixed swap quota")
        promotions = high[np.lexsort((ties[high], base[high]))[:quota]]
        margin_vetoes = low[np.lexsort((ties[low], base[low]))[:quota]]
        density_vetoes = low[np.lexsort((ties[low], base[low], -veto[low]))[:quota]]
        margin_arm[promotions] = density_arm[promotions] = True
        margin_arm[margin_vetoes] = density_arm[density_vetoes] = False
        fold_swaps[str(fold)] = {
            "swaps": int(quota),
            "shared_vetoes": int(np.intersect1d(margin_vetoes, density_vetoes).size),
        }
    return {
        BASE: reference,
        MARGIN_VETO: margin_arm,
        DENSITY_VETO: density_arm,
        DENSITY: fixed_coverage_mask(density, ids),
    }, fold_swaps


def evaluate(data, predictions, veto, *, draws_count=e492.DRAWS):
    target = data.target
    scores = {
        BASE: predictions[BASE],
        MARGIN_VETO: predictions[BASE],
        DENSITY_VETO: predictions[BASE],
        DENSITY: predictions[DENSITY],
    }
    masks, fold_swaps = matched_masks(
        data.ids, data.folds, scores[BASE], scores[DENSITY], veto
    )
    draws = e492.stratified_record_draws(
        target >= 0, data.families, draws_count, e492.SEED
    )
    answers, samples, misses = {}, {}, {}
    for arm, score in scores.items():
        keep = masks[arm]
        high_call = score < 0
        strong_high = target <= STRONG_HIGH
        strong_low = target >= STRONG_LOW
        correct = high_call == (target < 0)
        answers[arm] = answer_summary(target, score, keep) | {
            "correct_answers": int((keep & correct).sum()),
            "high_risk_calls": int((keep & high_call).sum()),
            "low_risk_calls": int((keep & ~high_call).sum()),
            "correctly_answered_strong_high_risk": int(
                (keep & high_call & strong_high).sum()
            ),
            "correctly_answered_strong_low_risk": int(
                (keep & ~high_call & strong_low).sum()
            ),
            "missed_strong_low_risk": int((keep & high_call & strong_low).sum()),
        }
        samples[arm] = np.array([correct[draw][keep[draw]].mean() for draw in draws])
        misses[arm] = {
            "strong_high_risk": keep & ~high_call & strong_high,
            "strong_low_risk": keep & high_call & strong_low,
        }
    contrasts = {}
    for candidate, baseline in (
        (DENSITY_VETO, MARGIN_VETO),
        (DENSITY_VETO, BASE),
        (MARGIN_VETO, BASE),
        (DENSITY, BASE),
    ):
        difference = (
            answers[candidate]["correct_answers"] - answers[baseline]["correct_answers"]
        )
        contrasts[f"{candidate}_vs_{baseline}"] = {
            "delta_correct_answers": difference,
            "delta_agreement": difference / NOMINAL_ANSWER_NUMERATOR,
            "delta_agreement_ci": np.quantile(
                samples[candidate] - samples[baseline], (0.025, 0.975)
            ).tolist(),
            "directional_misses": {
                kind: {
                    "introduced": int((after & ~misses[baseline][kind]).sum()),
                    "resolved": int((misses[baseline][kind] & ~after).sum()),
                }
                for kind, after in misses[candidate].items()
            },
        }
    primary = contrasts[f"{DENSITY_VETO}_vs_{MARGIN_VETO}"]
    reference = contrasts[f"{DENSITY_VETO}_vs_{BASE}"]
    zero_identity = all(
        np.array_equal(scores[arm], scores[BASE]) for arm in (MARGIN_VETO, DENSITY_VETO)
    )
    gates = {
        "delta_agreement_vs_margin_at_least_one_pp": primary["delta_agreement"]
        >= MIN_AGREEMENT_GAIN,
        "paired_lower_bound_vs_margin_above_zero": primary["delta_agreement_ci"][0] > 0,
        "delta_agreement_vs_original_at_least_one_pp": reference["delta_agreement"]
        >= MIN_AGREEMENT_GAIN,
        "zero_cutoff_scores_and_calls_identical": zero_identity,
        "no_introduced_strong_high_risk_misses": reference["directional_misses"][
            "strong_high_risk"
        ]["introduced"]
        == 0,
        "no_introduced_strong_low_risk_misses": reference["directional_misses"][
            "strong_low_risk"
        ]["introduced"]
        == 0,
    }
    distinct_vetoes = SWAP_BUDGET - sum(
        row["shared_vetoes"] for row in fold_swaps.values()
    )
    return {
        "zero_cutoff": {
            arm: point_estimates(target, scores[arm])
            | {
                "strong_high_risk_misses": int(
                    ((target <= STRONG_HIGH) & (scores[arm] >= 0)).sum()
                )
            }
            for arm in scores
        },
        "matched_coverage": answers,
        "contrasts": contrasts,
        "swaps_by_fold": fold_swaps,
        "distinct_vetoes_per_arm": distinct_vetoes,
        "max_possible_primary_delta_agreement": distinct_vetoes
        / NOMINAL_ANSWER_NUMERATOR,
        "promotion_gates": gates,
        "passes_promotion": all(gates.values()),
    }


def run(config, output, scratch):
    if os.path.lexists(output) or not output.parent.is_dir():
        raise FitStageError("use_new_output_under_existing_parent")
    with TemporaryDirectory(prefix="e518-inputs-", dir=scratch) as work:
        inputs = build_fit_inputs(config, Path(work))
        data, lock_sha = e492.load_inputs(inputs)
        if lock_sha != LOCK_SHA:
            raise ValueError("Unexpected E492 source lock")
        reference, provenance = verify_reference(Path(config["e492_fit"]), inputs, data)
        with threadpool_limits(limits=4, user_api="blas"):
            predictions, veto = fit(data)
            parity = verify_parity(predictions, reference, data.ids)
            metrics = evaluate(data, reference, veto)
    report = {
        "experiment": "E518",
        "scope": "original_training_grouped_oof",
        "training_slides": len(data.ids),
        "normalized_families": len(set(data.families)),
        "archive_inputs": [],
        "test_inputs": [],
        "paired_family_bootstrap_draws": e492.DRAWS,
        "paired_family_bootstrap_seed": e492.SEED,
        "input_provenance": provenance,
        "e492_rowwise_parity": parity,
    } | metrics
    encoded = json.dumps(report, allow_nan=False, sort_keys=True)
    with TemporaryDirectory(prefix=".e518-", dir=output.parent) as temp:
        staged = Path(temp) / "aggregate.json"
        staged.write_text(encoded + "\n", encoding="utf-8")
        os.link(staged, output)
    print(encoded, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    except FitStageError as exc:
        parser.exit(1, f"E518 stage failed: {exc}\n")
    except OSError as exc:
        parser.exit(1, f"E518 storage access failed with errno {exc.errno}\n")
    except (ValueError, KeyError, TypeError, AttributeError, np.linalg.LinAlgError):
        parser.exit(1, "E518 invalid input, score parity, fit or selection\n")


if __name__ == "__main__":
    main()
