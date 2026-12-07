"""Fit E520 on the original family-excluded training folds."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml.assemble_e492_train_inputs import LOCK_SHA
from scripts.ml.evaluate_e511_three_arm_endpoints import DENSITY, fixed_coverage_mask
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.run_e492_protected_fit import FitStageError, build_fit_inputs
from scripts.ml.run_e516_cross_scale_density import verify_parity, verify_reference


INCUMBENT = e492.INCUMBENT
BASE = e492.OPTIMUS
DIRECTIONAL = "h1_directional_wls"
CANDIDATE = "h1_directional_wls_mitosis"
SYMMETRIC = "h1_symmetric_wls"
SYMMETRIC_DENSITY = "h1_symmetric_wls_mitosis"
ARM_PAIRS = ((BASE, DENSITY), (DIRECTIONAL, CANDIDATE), (SYMMETRIC, SYMMETRIC_DENSITY))
ARMS = (INCUMBENT, *(arm for pair in ARM_PAIRS for arm in pair))
CONTRASTS = (
    (CANDIDATE, BASE),
    (CANDIDATE, DENSITY),
    (CANDIDATE, DIRECTIONAL),
    (CANDIDATE, SYMMETRIC_DENSITY),
    (DIRECTIONAL, BASE),
    (SYMMETRIC, BASE),
    (SYMMETRIC_DENSITY, SYMMETRIC),
    (DENSITY, BASE),
    (CANDIDATE, INCUMBENT),
)
HIGH = "strong_high_risk"
LOW = "strong_low_risk"
STRONG = 0.30
MIN_AUROC_GAIN = 0.005
AUROC_RETENTION_MARGIN = -0.003
MAE_RETENTION_MARGIN = 0.001


def weight_vectors(target):
    """Return OLS, directional WLS and symmetric WLS weights in ARM_PAIRS order."""
    return (
        np.ones(len(target)),
        np.where(target <= -STRONG, 2.0, 1.0),
        np.where(np.abs(target) >= STRONG, 2.0, 1.0),
    )


def fit(data):
    y = data.target.astype(float)
    h1_key = "l1_optimus_1"
    h1 = data.features[h1_key].astype(float)
    l2 = data.features["l2"].astype(float)
    h1_gram, l2_gram = h1 @ h1.T, l2 @ l2.T
    density = np.log1p(data.density.astype(float))
    predictions = {arm: np.full(len(y), np.nan) for arm in ARMS}
    partitions = []
    for fold, training, held in e492.cross_validation(
        np.arange(len(y)), data.folds, data.families, y
    ):
        inner = e492.cross_validation(training, data.folds, data.families, y)
        if {k for k, _, _ in inner} != set(range(1, 6)) - {fold} or not np.array_equal(
            np.sort(np.concatenate([rows for _, _, rows in inner])), training
        ):
            raise ValueError(f"Original inner assessments differ in fold {fold}")
        inner_scores = np.full(len(y), np.nan)
        for _, inner_fit, inner_held in inner:
            inner_scores[inner_held] = e492.base_scores(
                h1_key, h1, h1_gram, y, inner_fit, inner_held
            )
        h1_scores = e492.base_scores(h1_key, h1, h1_gram, y, training, held)
        predictions[INCUMBENT][held] = e492.base_scores(
            "l2", l2, l2_gram, y, training, held
        )
        formats = np.unique(data.formats[training])
        years = np.unique(data.years[training])
        train = e492.stacker_inputs(
            inner_scores[training],
            data.formats[training],
            data.years[training],
            formats,
            years,
        )
        test = e492.stacker_inputs(
            h1_scores, data.formats[held], data.years[held], formats, years
        )
        train_density = np.column_stack((train, density[training]))
        test_density = np.column_stack((test, density[held]))
        for arms, weights in zip(ARM_PAIRS, weight_vectors(y[training]), strict=True):
            root = np.sqrt(weights)
            for arm, x_fit, x_held in zip(
                arms, (train, train_density), (test, test_density), strict=True
            ):
                beta, _, rank, _ = np.linalg.lstsq(
                    x_fit * root[:, None], y[training] * root, rcond=None
                )
                if rank != x_fit.shape[1]:
                    raise ValueError(f"Degenerate stacker design in outer fold {fold}")
                predictions[arm][held] = x_held @ beta
        partitions.append(
            {
                "outer_fold": fold,
                "fit_rows": len(training),
                "assessment_rows": len(held),
                "purged_rows": len(y) - len(training) - len(held),
                "inner": [
                    {
                        "fold": k,
                        "fit_rows": len(fit_rows),
                        "assessment_rows": len(assess_rows),
                        "purged_rows": len(training) - len(fit_rows) - len(assess_rows),
                    }
                    for k, fit_rows, assess_rows in inner
                ],
            }
        )
    if not all(np.isfinite(score).all() for score in predictions.values()):
        raise ValueError("An arm did not score every original held row")
    return predictions, partitions


def interval(samples):
    finite = samples[np.isfinite(samples)]
    return {
        "draws": len(finite),
        "quantiles_025_500_975": np.quantile(finite, (0.025, 0.5, 0.975)).tolist()
        if finite.size
        else None,
    }


def rates(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.full(np.shape(numerator), np.nan),
        where=denominator > 0,
    )


def policy_comparison(y, predictions, masks, draw_weights, eligible):
    points, boot, misses = {}, {}, {}
    eligible_draws = {risk: draw_weights @ rows for risk, rows in eligible.items()}
    for arm, keep in masks.items():
        correct = (predictions[arm] >= 0) == (y >= 0)
        answered_correct = keep & correct
        points[arm] = {
            "answered": int(keep.sum()),
            "agreement": float(answered_correct.sum() / keep.sum()),
        }
        boot[arm] = {
            "agreement": rates(draw_weights @ answered_correct, draw_weights @ keep)
        }
        misses[arm] = {}
        for risk, rows in eligible.items():
            miss = keep & rows & ~correct
            misses[arm][risk] = miss
            boot[arm][risk] = rates(draw_weights @ miss, eligible_draws[risk])
            points[arm][risk] = {
                "eligible": int(rows.sum()),
                "answered": int((keep & rows).sum()),
                "correctly_answered": int((answered_correct & rows).sum()),
                "missed": int(miss.sum()),
            }
    contrasts = {}
    for candidate, baseline in CONTRASTS:
        contrast = {
            "delta_agreement": points[candidate]["agreement"]
            - points[baseline]["agreement"],
            "paired_agreement": interval(
                boot[candidate]["agreement"] - boot[baseline]["agreement"]
            ),
            "common_answered": int((masks[candidate] & masks[baseline]).sum()),
        }
        for risk in eligible:
            old, new = misses[baseline][risk], misses[candidate][risk]
            resolved = old & ~new
            contrast[risk] = {
                "introduced": int((new & ~old).sum()),
                "resolved": int(resolved.sum()),
                "resolved_by_correct_answer": int((resolved & masks[candidate]).sum()),
                "resolved_by_deferral": int((resolved & ~masks[candidate]).sum()),
                "delta_misses_per_eligible": (
                    (int(new.sum()) - int(old.sum())) / int(eligible[risk].sum())
                    if eligible[risk].any()
                    else None
                ),
                "paired_delta_misses_per_eligible": interval(
                    boot[candidate][risk] - boot[baseline][risk]
                ),
            }
        contrasts[f"{candidate}_vs_{baseline}"] = contrast
    return {"arms": points, "contrasts": contrasts}


def paired_index(terms, points, boot):
    result = {}
    for i, metric in enumerate(("auroc", "index_mae")):
        result[metric] = {
            "delta": float(
                sum(coef * points[arm][metric] for arm, coef in terms.items())
            ),
            **interval(sum(coef * boot[arm][i] for arm, coef in terms.items())),
        }
    return result


def evaluate(data, predictions, *, draws_count=e492.DRAWS):
    y = data.target
    draws = e492.stratified_record_draws(y >= 0, data.families, draws_count, e492.SEED)
    points = {arm: point_estimates(y, score) for arm, score in predictions.items()}
    boot = {
        arm: bootstrap_metrics(y, score, draws) for arm, score in predictions.items()
    }
    contrasts = {
        f"{candidate}_vs_{baseline}": paired_index(
            {candidate: 1, baseline: -1}, points, boot
        )
        for candidate, baseline in CONTRASTS
    }
    draw_weights = np.stack([np.bincount(draw, minlength=len(y)) for draw in draws])
    all_rows = np.ones(len(y), dtype=bool)
    eligible = {HIGH: y <= -STRONG, LOW: y >= STRONG}
    zero = policy_comparison(
        y, predictions, dict.fromkeys(ARMS, all_rows), draw_weights, eligible
    )
    coverage = policy_comparison(
        y,
        predictions,
        {
            arm: fixed_coverage_mask(score, data.ids)
            for arm, score in predictions.items()
        },
        draw_weights,
        eligible,
    )
    base_key = f"{CANDIDATE}_vs_{BASE}"
    density_key = f"{CANDIDATE}_vs_{DENSITY}"
    primary = contrasts[base_key]
    retention = contrasts[density_key]
    covered = coverage["arms"]
    gates = {
        "auroc_gain_and_positive_ci_vs_h1": primary["auroc"]["delta"] >= MIN_AUROC_GAIN
        and primary["auroc"]["quantiles_025_500_975"][0] > 0,
        "lower_mae_vs_h1": primary["index_mae"]["delta"] < 0,
        "zero_corrects_strong_high_risk_miss_vs_h1": zero["contrasts"][base_key][HIGH][
            "resolved"
        ]
        > 0,
        "coverage_preserves_agreement_vs_h1": covered[CANDIDATE]["agreement"]
        >= covered[BASE]["agreement"],
        "coverage_preserves_strong_high_risk_correct_vs_h1": covered[CANDIDATE][HIGH][
            "correctly_answered"
        ]
        >= covered[BASE][HIGH]["correctly_answered"],
        "retains_density_auroc": retention["auroc"]["quantiles_025_500_975"][0]
        > AUROC_RETENTION_MARGIN,
        "retains_density_mae": retention["index_mae"]["quantiles_025_500_975"][2]
        < MAE_RETENTION_MARGIN,
        "zero_fewer_strong_high_risk_misses_vs_density": zero["arms"][CANDIDATE][HIGH][
            "missed"
        ]
        < zero["arms"][DENSITY][HIGH]["missed"],
        "coverage_no_more_strong_high_risk_misses_vs_density": covered[CANDIDATE][HIGH][
            "missed"
        ]
        <= covered[DENSITY][HIGH]["missed"],
    }
    for name, policy in (("zero", zero), ("coverage", coverage)):
        for risk in eligible:
            gates[f"{name}_no_introduced_{risk}_miss_vs_h1"] = (
                policy["contrasts"][base_key][risk]["introduced"] == 0
            )
    return {
        "arm_metrics": points,
        "paired_index_contrasts": contrasts,
        "directional_loss_by_density_interaction": paired_index(
            {CANDIDATE: 1, DIRECTIONAL: -1, DENSITY: -1, BASE: 1}, points, boot
        ),
        "zero_cutoff": zero,
        "matched_coverage": coverage,
        "promotion_gates": gates,
        "passes_promotion": all(gates.values()),
    }


def run(config, output, scratch):
    if os.path.lexists(output) or not output.parent.is_dir():
        raise FitStageError("use_new_output_under_existing_parent")
    with TemporaryDirectory(prefix="e520-inputs-", dir=scratch) as work:
        inputs = build_fit_inputs(config, Path(work))
        data, lock_sha = e492.load_inputs(inputs)
        if lock_sha != LOCK_SHA:
            raise ValueError("Unexpected E492 source lock")
        reference, provenance = verify_reference(Path(config["e492_fit"]), inputs, data)
        with threadpool_limits(limits=4, user_api="blas"):
            predictions, partitions = fit(data)
            parity = verify_parity(predictions, reference, data.ids)
            metrics = evaluate(data, predictions | reference)
    report = {
        "experiment": "E520",
        "scope": "original_training_grouped_oof",
        "training_slides": len(data.ids),
        "normalized_families": len(set(data.families)),
        "archive_inputs": [],
        "test_inputs": [],
        "paired_family_bootstrap_draws": e492.DRAWS,
        "paired_family_bootstrap_seed": e492.SEED,
        "input_provenance": provenance,
        "e492_rowwise_parity": parity,
        "partitions": partitions,
    } | metrics
    encoded = json.dumps(report, allow_nan=False, sort_keys=True)
    with TemporaryDirectory(prefix=".e520-", dir=output.parent) as temp:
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
        parser.exit(1, f"E520 stage failed: {exc}\n")
    except OSError as exc:
        parser.exit(1, f"E520 storage access failed with errno {exc.errno}\n")
    except (ValueError, KeyError, TypeError, AttributeError, np.linalg.LinAlgError):
        parser.exit(1, "E520 invalid input, score parity, fit or selection\n")


if __name__ == "__main__":
    main()
