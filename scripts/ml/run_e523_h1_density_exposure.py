"""Screen exposure-adjusted mitotic density on the original E492 folds."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import assemble_e492_train_inputs as binder
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    DENSITY,
    answer_summary,
    fixed_coverage_mask,
)
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.run_e492_protected_fit import FitStageError, sha256_file
from scripts.ml.run_e516_cross_scale_density import verify_parity, verify_reference
from scripts.ml.run_e520_h1_directional_loss import (
    AUROC_RETENTION_MARGIN,
    HIGH,
    LOW,
    MAE_RETENTION_MARGIN,
    MIN_AUROC_GAIN,
    interval,
    paired_index,
)
from scripts.ml.run_e521_l2_dropout_expectation import directional_transitions


BASE = e492.OPTIMUS
INCUMBENT = e492.INCUMBENT
CANDIDATE = "h1_exposure_adjusted_density"
CONTROL = "h1_median_exposure_control"
CONTRASTS = (
    (CANDIDATE, BASE),
    (CANDIDATE, DENSITY),
    (CANDIDATE, CONTROL),
    (CONTROL, DENSITY),
    (DENSITY, BASE),
)
MATERIAL_INDEX_CHANGE = 0.01


def bind_inputs(config, scratch):
    source = config["binder"]["sources"]
    lock = binder.load_lock(Path(config["binder"]["lock"]["path"]))
    if config["binder"]["lock"]["sha256"] != binder.LOCK_SHA:
        raise ValueError("Unexpected E492 source lock")
    roster = Path(source["roster"])
    arrays = binder.incumbent(
        roster, Path(source["l2-pool"]), Path(source["mapping"]), lock
    )
    arrays.update(
        binder.l1_features(
            Path(source["l1-pool"]), Path(source["l1-manifest"]), roster, arrays, lock
        )
    )
    measures = binder.detector_measurements(arrays["ids"], lock, None)
    arrays["density"] = measures["density"].copy()
    bound = scratch / "bound-input"
    binder.publish(bound, arrays, lock)
    inputs = {}
    for key, name in (("inputs", "inputs.npz"), ("inputs_manifest", "manifest.json")):
        path = bound / name
        inputs[key] = {"path": str(path), "sha256": sha256_file(path)}
    return inputs, measures, lock["detector_training_numeric_witness_sha256"]


def stacker_predict(train, held, target):
    weights, _, rank, _ = np.linalg.lstsq(train, target, rcond=None)
    if rank != train.shape[1]:
        raise ValueError("Degenerate E492 stacker matrix")
    return held @ weights


def replay_reference_designs(data):
    y = data.target.astype(float)
    key = "l1_optimus_1"
    h1 = data.features[key].astype(float)
    l2 = data.features["l2"].astype(float)
    h1_gram, l2_gram = h1 @ h1.T, l2 @ l2.T
    log_density = np.log1p(data.density.astype(float))
    scores = {arm: np.full(len(y), np.nan) for arm in (INCUMBENT, BASE, DENSITY)}
    designs = []
    for fold, fit, held in e492.cross_validation(
        np.arange(len(y)), data.folds, data.families, y
    ):
        inner = e492.cross_validation(fit, data.folds, data.families, y)
        if {k for k, _, _ in inner} != set(range(1, 6)) - {fold} or not np.array_equal(
            np.sort(np.concatenate([rows for _, _, rows in inner])), fit
        ):
            raise ValueError(f"Original inner assessments differ in fold {fold}")
        inner_scores = np.full(len(y), np.nan)
        for _, inner_fit, inner_held in inner:
            inner_scores[inner_held] = e492.base_scores(
                key, h1, h1_gram, y, inner_fit, inner_held
            )
        held_score = e492.base_scores(key, h1, h1_gram, y, fit, held)
        fmt, yrs = np.unique(data.formats[fit]), np.unique(data.years[fit])
        x_fit = e492.stacker_inputs(
            inner_scores[fit], data.formats[fit], data.years[fit], fmt, yrs
        )
        x_held = e492.stacker_inputs(
            held_score, data.formats[held], data.years[held], fmt, yrs
        )
        scores[INCUMBENT][held] = e492.base_scores("l2", l2, l2_gram, y, fit, held)
        scores[BASE][held] = stacker_predict(x_fit, x_held, y[fit])
        scores[DENSITY][held] = stacker_predict(
            np.column_stack((x_fit, log_density[fit])),
            np.column_stack((x_held, log_density[held])),
            y[fit],
        )
        designs.append((fold, fit, held, x_fit, x_held))
    return scores, designs


def quantiles(values):
    return np.quantile(values, (0.05, 0.5, 0.95)).tolist()


def exposure_prior(fold, counts, area):
    """Estimate a Gamma-Poisson prior from event counts and positive sampled area."""
    mean = float(counts.sum(dtype=np.float64) / area.sum())
    variance = float(
        (np.square(counts - area * mean) - counts).sum() / np.square(area).sum()
    )
    result = {
        "fold": fold,
        "fit_rows": len(area),
        "fit_exposure_mm2_quantiles_05_50_95": quantiles(area),
        "fit_zero_counts": int((counts == 0).sum()),
        "mean_per_mm2": mean if np.isfinite(mean) else None,
        "excess_variance_per_mm2_squared": variance if np.isfinite(variance) else None,
        "prior_exposure_mm2": None,
    }
    if not np.isfinite(mean) or mean <= 0:
        return result | {"qualification": "invalid_count_rate_mean"}
    if not np.isfinite(variance) or variance <= 0:
        return result | {"qualification": "poisson_limit_or_invalid_excess_variance"}
    exposure = mean / variance
    if not np.isfinite(exposure) or exposure <= 0 or not np.isfinite(exposure * mean):
        return result | {"qualification": "invalid_prior_exposure"}
    return result | {"prior_exposure_mm2": exposure, "qualification": "qualified"}


def adjusted_log_density(density, area, mean, prior_exposure):
    weight = area / (area + prior_exposure)
    return np.log1p(weight * density + (1 - weight) * mean)


def fit_adjustment(data, measures, designs, priors, reference):
    y = data.target
    area = measures["sample_area"]
    density = measures["density"]
    scores = {arm: np.full(len(y), np.nan) for arm in (CANDIDATE, CONTROL)}
    diagnostics = []
    for (fold, fit, held, x_fit, x_held), prior in zip(designs, priors, strict=True):
        mean = prior["mean_per_mm2"]
        exposure = prior["prior_exposure_mm2"]
        adjusted = adjusted_log_density(density, area, mean, exposure)
        median = prior["fit_exposure_mm2_quantiles_05_50_95"][1]
        control = adjusted_log_density(density, median, mean, exposure)
        for arm, transformed in ((CANDIDATE, adjusted), (CONTROL, control)):
            scores[arm][held] = stacker_predict(
                np.column_stack((x_fit, transformed[fit])),
                np.column_stack((x_held, transformed[held])),
                y[fit],
            )
        diagnostics.append(
            {
                "fold": fold,
                "assessment_rows": len(held),
                "purged_rows": len(y) - len(fit) - len(held),
                "held_exposure_mm2_quantiles_05_50_95": quantiles(area[held]),
                "held_prior_weight_quantiles_05_50_95": quantiles(
                    exposure / (area[held] + exposure)
                ),
                "held_absolute_score_change_vs_raw_density": score_movement(
                    scores[CANDIDATE][held], reference[DENSITY][held]
                ),
            }
        )
    if not all(np.isfinite(score).all() for score in scores.values()):
        raise ValueError("A density arm lacks finite scores on all original held rows")
    return scores, diagnostics


def score_movement(candidate, reference):
    change = np.abs(candidate - reference)
    return {
        "absolute_change_quantiles_05_50_95": quantiles(change),
        "changed_by_at_least_0_01": int((change >= MATERIAL_INDEX_CHANGE).sum()),
        "sign_changed": int(((candidate >= 0) != (reference >= 0)).sum()),
    }


def evaluate(data, scores, *, draws_count=e492.DRAWS):
    y = data.target
    draws = e492.stratified_record_draws(y >= 0, data.families, draws_count, e492.SEED)
    points = {arm: point_estimates(y, score) for arm, score in scores.items()}
    boot = {arm: bootstrap_metrics(y, score, draws) for arm, score in scores.items()}
    index = {
        f"{candidate}_vs_{baseline}": paired_index(
            {candidate: 1, baseline: -1}, points, boot
        )
        for candidate, baseline in CONTRASTS
    }
    masks = {arm: fixed_coverage_mask(score, data.ids) for arm, score in scores.items()}
    covered = {
        arm: answer_summary(y, score, masks[arm]) for arm, score in scores.items()
    }
    for result in covered.values():
        result["correctly_answered_strong_high_risk"] = (
            result["answered_strong_high_risk"] - result["missed_strong_high_risk"]
        )
    transitions = {
        policy: {
            f"{candidate}_vs_{baseline}": directional_transitions(
                y, scores[baseline], scores[candidate], data.ids, fixed_coverage=fixed
            )
            for candidate, baseline in CONTRASTS
        }
        for policy, fixed in (("zero_cutoff", False), ("coverage_662", True))
    }
    base_key = f"{CANDIDATE}_vs_{BASE}"
    density_key = f"{CANDIDATE}_vs_{DENSITY}"
    primary = index[base_key]
    retention = index[density_key]
    zero = transitions["zero_cutoff"][density_key][HIGH]
    chosen = covered[CANDIDATE]
    base = covered[BASE]
    gates = {
        "count_model_qualified": True,
        "auroc_gain_and_positive_ci_vs_h1": primary["auroc"]["delta"] >= MIN_AUROC_GAIN
        and primary["auroc"]["quantiles_025_500_975"][0] > 0,
        "lower_mae_vs_h1": primary["index_mae"]["delta"] < 0,
        "retains_density_auroc": retention["auroc"]["quantiles_025_500_975"][0]
        > AUROC_RETENTION_MARGIN,
        "retains_density_mae": retention["index_mae"]["quantiles_025_500_975"][2]
        < MAE_RETENTION_MARGIN,
        "zero_fewer_strong_high_risk_misses_vs_density": zero["after_misses"]
        < zero["before_misses"],
        "coverage_no_more_strong_high_risk_misses_vs_density": chosen[
            "missed_strong_high_risk"
        ]
        <= covered[DENSITY]["missed_strong_high_risk"],
        "coverage_preserves_agreement_vs_h1": chosen["agreement"] >= base["agreement"],
        "coverage_preserves_strong_high_risk_correct_vs_h1": chosen[
            "correctly_answered_strong_high_risk"
        ]
        >= base["correctly_answered_strong_high_risk"],
    }
    for policy, comparisons in transitions.items():
        for risk in (HIGH, LOW):
            gates[f"{policy}_no_introduced_{risk}_miss_vs_h1"] = (
                comparisons[base_key][risk]["introduced"] == 0
            )
    answered = {arm: (y >= 0) == (scores[arm] >= 0) for arm in (BASE, CANDIDATE)}
    agreement_delta = []
    for draw in draws:
        candidate, reference = (draw[masks[arm][draw]] for arm in (CANDIDATE, BASE))
        if candidate.size and reference.size:
            agreement_delta.append(
                answered[CANDIDATE][candidate].mean() - answered[BASE][reference].mean()
            )
    return {
        "arm_metrics": points,
        "paired_index_contrasts": index,
        "matched_coverage": covered,
        "strong_directional_transitions": transitions,
        "candidate_vs_base_coverage_agreement": interval(np.asarray(agreement_delta)),
        "candidate_score_change_vs_raw_density": score_movement(
            scores[CANDIDATE], scores[DENSITY]
        ),
        "promotion_gates": gates,
        "passes_promotion": all(gates.values()),
    }


def run(config, output, scratch):
    if os.path.lexists(output) or not output.parent.is_dir():
        raise FitStageError("use_new_output_under_existing_parent")
    with TemporaryDirectory(prefix="e523-inputs-", dir=scratch) as work:
        inputs, measures, witness = bind_inputs(config, Path(work))
        data, lock_sha = e492.load_inputs(inputs)
        if lock_sha != binder.LOCK_SHA or not np.array_equal(
            measures["density"], data.density
        ):
            raise ValueError("Bound detector measurements differ from E492")
        reference, provenance = verify_reference(Path(config["e492_fit"]), inputs, data)
        with threadpool_limits(limits=4, user_api="blas"):
            replay, designs = replay_reference_designs(data)
            parity = verify_parity(replay, reference, data.ids)
            priors = [
                exposure_prior(
                    fold, measures["count"][fit], measures["sample_area"][fit]
                )
                for fold, fit, _, _, _ in designs
            ]
            qualified = all(prior["qualification"] == "qualified" for prior in priors)
            report = {
                "experiment": "E523",
                "scope": "original_training_grouped_oof",
                "training_slides": len(data.ids),
                "normalized_families": len(set(data.families)),
                "archive_inputs": [],
                "test_inputs": [],
                "paired_family_bootstrap_draws": e492.DRAWS,
                "paired_family_bootstrap_seed": e492.SEED,
                "input_provenance": provenance
                | {"detector_numeric_witness_sha256": witness},
                "e492_rowwise_parity": parity,
                "fold_count_model": priors,
                "candidate_fit_performed": qualified,
                "promotion_gates": {"count_model_qualified": qualified},
                "passes_promotion": False,
            }
            if qualified:
                scores, diagnostics = fit_adjustment(
                    data, measures, designs, priors, reference
                )
                report["fold_candidate_diagnostics"] = diagnostics
                report.update(evaluate(data, reference | scores))
    encoded = json.dumps(report, allow_nan=False, sort_keys=True)
    with TemporaryDirectory(prefix=".e523-", dir=output.parent) as temp:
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
        parser.exit(1, f"E523 stage failed: {exc}\n")
    except binder.BindingError as exc:
        parser.exit(1, f"E523 input binding failed: {exc}\n")
    except OSError as exc:
        parser.exit(1, f"E523 storage access failed with errno {exc.errno}\n")
    except (ValueError, KeyError, TypeError, AttributeError, np.linalg.LinAlgError):
        parser.exit(1, "E523 invalid input, score parity, fit or selection\n")


if __name__ == "__main__":
    main()
