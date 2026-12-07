"""Ablate format and accession year on sealed E492 development training folds."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml.assemble_e492_train_inputs import LOCK_SHA
from scripts.ml.e147_cluster_feature_contract import sealed
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    DENSITY,
    NOMINAL_ANSWER_NUMERATOR,
    answer_summary,
    fixed_coverage_mask,
)
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.run_e492_protected_fit import FitStageError, build_fit_inputs
from scripts.ml.run_e516_cross_scale_density import verify_parity, verify_reference


SCOPE = "exploratory_original_training_grouped_oof_metadata_ablation"
METADATA = ("both", "format_only", "year_only", "neither")
STACKERS = e492.ARMS[1:]
H1_ARMS = (e492.OPTIMUS, DENSITY)
OFFSETS = (0.0, -0.02, 0.02, -0.04, 0.04)


def model(arm, metadata):
    return f"{arm}__{metadata}"


def partitions(data, rows):
    return e492.cross_validation(rows, data.folds, data.families, data.target)


def inner_partitions(data, fit):
    inner = partitions(data, fit)
    if not np.array_equal(np.sort(np.concatenate([held for _, _, held in inner])), fit):
        raise ValueError("Nested assessments must partition the fitting roster")
    return inner


def stacker_scores(data, key, matrix, gram, fit, held, inner, density, variants):
    y = data.target.astype(float)
    inner_scores = np.full(len(y), np.nan)
    for _, ridge_fit, ridge_held in inner:
        inner_scores[ridge_held] = e492.base_scores(
            key, matrix, gram, y, ridge_fit, ridge_held
        )
    held_scores = e492.base_scores(key, matrix, gram, y, fit, held)
    formats, years = np.unique(data.formats[fit]), np.unique(data.years[fit])
    train_full = e492.stacker_inputs(
        inner_scores[fit], data.formats[fit], data.years[fit], formats, years
    )
    held_full = e492.stacker_inputs(
        held_scores, data.formats[held], data.years[held], formats, years
    )
    boundary = 1 + len(formats)
    columns = {
        "format_only": slice(boundary),
        "year_only": np.r_[0:2, boundary : train_full.shape[1]],
        "neither": slice(2),
    }
    result = {}
    arm = e492.STACKS[key]
    for variant in variants:
        train, test = train_full, held_full
        if variant != "both":
            train, test = train[:, columns[variant]], test[:, columns[variant]]
        for suffix in ("", "_mitosis"):
            if suffix:
                train = np.column_stack((train, density[fit]))
                test = np.column_stack((test, density[held]))
            weights, _, rank, _ = np.linalg.lstsq(train, y[fit], rcond=None)
            if rank != train.shape[1]:
                raise ValueError("Degenerate metadata ablation stacker")
            result[model(arm + suffix, variant)] = test @ weights
    return held_scores, result


def fit_ablation(data, *, include_policy=True):
    n = len(data.ids)
    matrices = {key: values.astype(float) for key, values in data.features.items()}
    grams = {key: matrix @ matrix.T for key, matrix in matrices.items()}
    density = np.log1p(data.density.astype(float))
    scores = {
        model(arm, variant): np.full(n, np.nan)
        for arm in STACKERS
        for variant in METADATA
    }
    scores[e492.INCUMBENT] = np.full(n, np.nan)
    fold_receipts, calibration = [], []
    for fold, fit, held in partitions(data, np.arange(n)):
        inner = inner_partitions(data, fit)
        if {other for other, _, _ in inner} != set(range(1, 6)) - {fold}:
            raise ValueError("Expected the four original inner folds")
        for key, matrix in matrices.items():
            base, stackers = stacker_scores(
                data, key, matrix, grams[key], fit, held, inner, density, METADATA
            )
            if key == "l2":
                scores[e492.INCUMBENT][held] = base
            for name, prediction in stackers.items():
                scores[name][held] = prediction
        fold_receipts.append(
            {
                "fold": fold,
                "held_rows": len(held),
                "fit_rows": len(fit),
                "purged_rows": n - len(fit) - len(held),
                "inner": [
                    {
                        "fold": key,
                        "fit_rows": len(train),
                        "held_rows": len(assess),
                        "purged_rows": len(fit) - len(train) - len(assess),
                    }
                    for key, train, assess in inner
                ],
            }
        )
        if include_policy:
            calibration.append(
                (
                    fold,
                    fit,
                    held,
                    policy_calibration(data, matrices, grams, inner, density),
                )
            )
    if not all(np.isfinite(score).all() for score in scores.values()):
        raise ValueError("Every arm must score every original training row")
    return scores, fold_receipts, calibration


def policy_calibration(data, matrices, grams, inner, density):
    key = "l1_optimus_1"
    variants = ("both", "neither")
    scores = {
        model(arm, variant): np.full(len(data.ids), np.nan)
        for arm in H1_ARMS
        for variant in variants
    }
    for _, fit, held in inner:
        ridge_folds = inner_partitions(data, fit)
        _, stackers = stacker_scores(
            data,
            key,
            matrices[key],
            grams[key],
            fit,
            held,
            ridge_folds,
            density,
            variants,
        )
        for name, prediction in stackers.items():
            scores[name][held] = prediction
    return scores, [(fold, held) for fold, _, held in inner]


def coverage_quotas(groups):
    counts = {fold: len(rows) for fold, rows in groups}
    total = sum(counts.values())
    budget = total * NOMINAL_ANSWER_NUMERATOR // e492.TRAIN_ROWS
    quotas = {fold: count * budget // total for fold, count in counts.items()}
    by_remainder = sorted(
        counts, key=lambda fold: (-(counts[fold] * budget % total), fold)
    )
    for fold in by_remainder[: budget - sum(quotas.values())]:
        quotas[fold] += 1
    return quotas


def ranked_answers(scores, ties, groups, quotas, offset):
    priority = np.abs(scores) + offset * (scores < 0)
    mask = np.zeros(len(scores), dtype=bool)
    for fold, rows in groups:
        order = np.lexsort((ties[rows], -priority[rows]))
        mask[rows[order[: quotas[fold]]]] = True
    return mask


def decisions(target, score, keep):
    high = score < 0
    return {
        "correct": keep & (high == (target < 0)),
        "strong_high_correct": keep & (target <= -0.30) & high,
        "strong_low_correct": keep & (target >= 0.30) & ~high,
        "strong_high_miss": keep & (target <= -0.30) & ~high,
        "strong_low_miss": keep & (target >= 0.30) & high,
    }


def policy_guards(candidate, baseline):
    return {
        "preserves_total_correct": bool(
            candidate["correct"].sum() >= baseline["correct"].sum()
        ),
        "preserves_strong_low_correct": bool(
            candidate["strong_low_correct"].sum()
            >= baseline["strong_low_correct"].sum()
        ),
        **{
            f"no_new_strong_{risk}_misses": not np.any(
                candidate[f"strong_{risk}_miss"] & ~baseline[f"strong_{risk}_miss"]
            )
            for risk in ("high", "low")
        },
    }


def select_offset(target, scores, ties, groups):
    quotas = coverage_quotas(groups)
    symmetric = decisions(
        target, scores, ranked_answers(scores, ties, groups, quotas, 0.0)
    )
    best = (symmetric["strong_high_correct"].sum(), symmetric["correct"].sum())
    selected = 0.0
    for offset in OFFSETS[1:]:
        candidate = decisions(
            target, scores, ranked_answers(scores, ties, groups, quotas, offset)
        )
        performance = (
            candidate["strong_high_correct"].sum(),
            candidate["correct"].sum(),
        )
        if performance > best and all(policy_guards(candidate, symmetric).values()):
            selected, best = offset, performance
    return selected


def policy_masks(data, scores, calibration):
    names = [
        model(arm, metadata) for arm in H1_ARMS for metadata in ("both", "neither")
    ]
    masks = {
        f"{name}__{policy}": np.zeros(len(data.ids), dtype=bool)
        for name in names
        for policy in ("symmetric", "asymmetric")
    }
    ties = np.array(
        [hashlib.sha256(f"20261206:{case}".encode()).hexdigest() for case in data.ids]
    )
    quotas = coverage_quotas([(fold, held) for fold, _, held, _ in calibration])
    receipts = []
    for fold, fit, held, (inner_scores, inner_groups) in calibration:
        if not all(np.isfinite(value[fit]).all() for value in inner_scores.values()):
            raise ValueError("Policy calibration must score every outer fit row")
        fold_offsets = {}
        for name in names:
            offset = select_offset(data.target, inner_scores[name], ties, inner_groups)
            fold_offsets[name] = offset
            for policy, value in (("symmetric", 0.0), ("asymmetric", offset)):
                keep = ranked_answers(scores[name], ties, [(fold, held)], quotas, value)
                masks[f"{name}__{policy}"][held] = keep[held]
        receipts.append(
            {
                "fold": fold,
                "held_answers": quotas[fold],
                "inner_quotas": coverage_quotas(inner_groups),
                "offsets": fold_offsets,
            }
        )
    return masks, receipts


def coverage_metrics(target, scores, masks, draws, contrasts, budget):
    if any(int(mask.sum()) != budget for mask in masks.values()):
        raise ValueError("Require the same answer budget in every arm")
    results = {}
    by_arm = {}
    sampled = {}
    strong_high = target <= -0.30

    def counts(values):
        return np.array([values[draw].sum() for draw in draws])

    denominators = counts(strong_high)
    if not denominators.all():
        raise ValueError("Strong high-risk support is missing in a bootstrap draw")
    for name, score in scores.items():
        keep = masks[name]
        by_arm[name] = calls = decisions(target, score, keep)
        drawn_answers = counts(keep)
        if not drawn_answers.all():
            raise ValueError("An answer arm has no answered rows in a bootstrap draw")
        sampled[name] = {
            "agreement": counts(calls["correct"]) / drawn_answers,
            "strong_high_answer_yield": counts(calls["strong_high_correct"])
            / denominators,
        }
        results[name] = answer_summary(target, score, keep) | {
            **{metric: int(value.sum()) for metric, value in calls.items()},
            "strong_high_answer_yield": float(
                calls["strong_high_correct"].sum() / strong_high.sum()
            ),
        }
    paired = []
    for kind, candidate, baseline in contrasts:
        before, after = by_arm[baseline], by_arm[candidate]
        row = {"contrast": kind, "candidate": candidate, "baseline": baseline}
        for metric in ("agreement", "strong_high_answer_yield"):
            row[f"delta_{metric}"] = (
                results[candidate][metric] - results[baseline][metric]
            )
            row[f"delta_{metric}_ci"] = np.quantile(
                sampled[candidate][metric] - sampled[baseline][metric], (0.025, 0.975)
            ).tolist()
        row["delta_strong_high_correct"] = (
            results[candidate]["strong_high_correct"]
            - results[baseline]["strong_high_correct"]
        )
        for risk in ("strong_high_miss", "strong_low_miss"):
            row[f"introduced_{risk}"] = int((after[risk] & ~before[risk]).sum())
            row[f"resolved_{risk}"] = int((before[risk] & ~after[risk]).sum())
        row["delta_strong_low_correct"] = (
            results[candidate]["strong_low_correct"]
            - results[baseline]["strong_low_correct"]
        )
        paired.append(row)
    return {"arms": results, "paired_contrasts": paired}


def score_contrasts():
    for arm in STACKERS:
        for kind, candidate, baseline in (
            ("format_and_year", "both", "neither"),
            ("format_given_year", "both", "year_only"),
            ("year_given_format", "both", "format_only"),
            ("format_alone", "format_only", "neither"),
            ("year_alone", "year_only", "neither"),
        ):
            yield kind, model(arm, candidate), model(arm, baseline)
    for metadata in METADATA:
        for arm in e492.STACKS.values():
            yield (
                "density_increment",
                model(arm + "_mitosis", metadata),
                model(arm, metadata),
            )
        yield "h1_vs_incumbent", model(e492.OPTIMUS, metadata), e492.INCUMBENT
        yield "h1_density_vs_incumbent", model(DENSITY, metadata), e492.INCUMBENT
        yield (
            "h1_vs_l1_virchow2",
            model(e492.OPTIMUS, metadata),
            model(e492.VIRCHOW, metadata),
        )
        yield (
            "h1_density_vs_l1_virchow2_density",
            model(DENSITY, metadata),
            model(e492.VIRCHOW + "_mitosis", metadata),
        )


def policy_contrasts():
    for metadata in ("both", "neither"):
        h1, density = (model(arm, metadata) for arm in H1_ARMS)
        yield "density_asymmetric", f"{density}__asymmetric", f"{h1}__asymmetric"
        yield "density_symmetric", f"{density}__symmetric", f"{h1}__symmetric"
        yield "h1_policy", f"{h1}__asymmetric", f"{h1}__symmetric"
        yield "density_policy", f"{density}__asymmetric", f"{density}__symmetric"
        yield "combined", f"{density}__asymmetric", f"{h1}__symmetric"
    for arm in H1_ARMS:
        for policy in ("symmetric", "asymmetric"):
            yield (
                "metadata",
                f"{model(arm, 'both')}__{policy}",
                f"{model(arm, 'neither')}__{policy}",
            )


def policy_screen(policy, metadata):
    h1, density = (model(arm, metadata) for arm in H1_ARMS)
    candidate = f"{density}__asymmetric"
    rows = {
        (row["candidate"], row["baseline"]): row for row in policy["paired_contrasts"]
    }
    primary = rows[candidate, f"{h1}__asymmetric"]
    symmetric = rows[candidate, f"{density}__symmetric"]
    guards = {
        "at_least_five_additional_correct_strong_high_answers": primary[
            "delta_strong_high_correct"
        ]
        >= 5,
        "paired_lower_bound_above_zero": primary["delta_strong_high_answer_yield_ci"][0]
        > 0,
        "preserves_density_symmetric_strong_high_correct": symmetric[
            "delta_strong_high_correct"
        ]
        >= 0,
    }
    for label, row in (("h1_asymmetric", primary), ("density_symmetric", symmetric)):
        guards[f"preserves_total_correct_vs_{label}"] = row["delta_agreement"] >= 0
        guards[f"preserves_strong_low_correct_vs_{label}"] = (
            row["delta_strong_low_correct"] >= 0
        )
        for risk in ("high", "low"):
            guards[f"no_new_strong_{risk}_misses_vs_{label}"] = (
                row[f"introduced_strong_{risk}_miss"] == 0
            )
    effect = (
        symmetric["delta_strong_high_answer_yield"]
        - rows[f"{h1}__asymmetric", f"{h1}__symmetric"][
            "delta_strong_high_answer_yield"
        ]
    )
    return {
        "gates": guards,
        "passes": all(guards.values()),
        "descriptive_density_by_margin_yield_interaction": effect,
    }


def evaluate(data, scores, calibration, *, draws_count=e492.DRAWS):
    y = data.target
    draws = e492.stratified_record_draws(y >= 0, data.families, draws_count, e492.SEED)
    points = {arm: point_estimates(y, score) for arm, score in scores.items()}
    boot = {arm: bootstrap_metrics(y, score, draws) for arm, score in scores.items()}
    comparisons = tuple(score_contrasts())
    contrasts = [
        e492.contrast_row(
            "descriptive",
            kind,
            candidate,
            baseline,
            {candidate: 1, baseline: -1},
            points,
            boot,
            e492.directional_signs(y, scores[baseline], scores[candidate]),
        )
        for kind, candidate, baseline in comparisons
    ]
    for metadata in METADATA:
        h1, h1_fcos, virchow, virchow_fcos = (
            model(arm, metadata)
            for arm in (e492.OPTIMUS, DENSITY, e492.VIRCHOW, e492.VIRCHOW + "_mitosis")
        )
        contrasts.append(
            e492.contrast_row(
                "descriptive",
                "density_by_encoder_interaction",
                h1,
                virchow,
                {h1_fcos: 1, h1: -1, virchow_fcos: -1, virchow: 1},
                points,
                boot,
                None,
            )
        )
    budget = len(y) * NOMINAL_ANSWER_NUMERATOR // e492.TRAIN_ROWS
    masks = {arm: fixed_coverage_mask(score, data.ids) for arm, score in scores.items()}
    global_coverage = coverage_metrics(y, scores, masks, draws, comparisons, budget)
    per_fold_masks, policy_receipts = policy_masks(data, scores, calibration)
    policy_scores = {name: scores[name.rsplit("__", 1)[0]] for name in per_fold_masks}
    policy = coverage_metrics(
        y, policy_scores, per_fold_masks, draws, policy_contrasts(), budget
    )
    policy["fold_receipts"] = policy_receipts
    policy["e541_development_screens"] = {
        metadata: policy_screen(policy, metadata) for metadata in ("both", "neither")
    }
    return {
        "zero_cutoff": points,
        "paired_zero_cutoff_contrasts": contrasts,
        "global_matched_coverage": global_coverage,
        "h1_symmetric_and_asymmetric_at_fold_matched_coverage": policy,
        "fixed_e492_thresholds": e492.risk_coverage(y, scores),
        "matched_answer_budget": budget,
        "strong_high_risk_eligible": int((y <= -0.30).sum()),
        "strong_low_risk_eligible": int((y >= 0.30).sum()),
    }


def run(config, scratch):
    with TemporaryDirectory(prefix="e542-inputs-", dir=scratch) as work:
        inputs = build_fit_inputs(config, Path(work))
        data, lock_sha = e492.load_inputs(inputs)
        if lock_sha != LOCK_SHA:
            raise ValueError("Unexpected E492 source lock")
        fit = Path(config["e492_fit"])
        _, provenance = verify_reference(fit, inputs, data)
        old_scores = sealed(
            fit / "predictions.private.npz", provenance["e492_predictions_sha256"]
        )
        with np.load(old_scores, allow_pickle=False) as archive:
            reference = {arm: archive[arm] for arm in e492.ARMS}
        with threadpool_limits(limits=4, user_api="blas"):
            scores, folds, calibration = fit_ablation(data)
            replay = {arm: scores[model(arm, "both")] for arm in STACKERS}
            replay[e492.INCUMBENT] = scores[e492.INCUMBENT]
            parity = verify_parity(replay, reference, data.ids)
            scores.update({model(arm, "both"): reference[arm] for arm in STACKERS})
            scores[e492.INCUMBENT] = reference[e492.INCUMBENT]
            metrics = evaluate(data, scores, calibration)
    return {
        "experiment": "E542",
        "scope": SCOPE,
        "training_slides": len(data.ids),
        "normalized_families": len(set(data.families)),
        "archive_inputs": [],
        "test_inputs": [],
        "independent_inputs": [],
        "input_provenance": provenance,
        "e492_rowwise_parity": parity,
        "held_fold_receipts": folds,
        "paired_family_bootstrap_draws": e492.DRAWS,
        "paired_family_bootstrap_seed": e492.SEED,
    } | metrics


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(json.loads(args.config.read_bytes()), args.scratch)
        print(json.dumps(report, allow_nan=False, sort_keys=True), flush=True)
    except FitStageError as exc:
        parser.exit(1, f"E542 stage failed: {exc}\n")
    except OSError as exc:
        parser.exit(1, f"E542 storage access failed with errno {exc.errno}\n")
    except (ValueError, KeyError, TypeError, AttributeError, np.linalg.LinAlgError):
        parser.exit(1, "E542 invalid training input, replay, fit or evaluation\n")


if __name__ == "__main__":
    main()
