"""Compare sign-specific answer margins on the two frozen E492 H1 scores."""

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
from scripts.ml.evaluate_e511_three_arm_endpoints import NOMINAL_ANSWER_NUMERATOR
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.run_e492_protected_fit import FitStageError, build_fit_inputs
from scripts.ml.run_e516_cross_scale_density import verify_parity, verify_reference
from scripts.ml.run_e518_density_veto import BASE, DENSITY, h1_stacker


OFFSETS = (0.0, -0.02, 0.02, -0.04, 0.04)
ARMS = ("h1_symmetric", "h1_asymmetric", "density_symmetric", "density_asymmetric")
H1_SYM, H1_ASYM, DENSITY_SYM, DENSITY_ASYM = ARMS
CONTRASTS = (
    (DENSITY_ASYM, H1_ASYM),
    (DENSITY_ASYM, DENSITY_SYM),
    (H1_ASYM, H1_SYM),
    (DENSITY_SYM, H1_SYM),
    (DENSITY_ASYM, H1_SYM),
)
PRIMARY_GAIN = 5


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


def outcomes(target, score, keep):
    negative = score < 0
    return {
        "correct": keep & (negative == (target < 0)),
        "strong_high_correct": keep & (target <= -0.30) & negative,
        "strong_low_correct": keep & (target >= 0.30) & ~negative,
        "strong_high_miss": keep & (target <= -0.30) & ~negative,
        "strong_low_miss": keep & (target >= 0.30) & negative,
    }


def guards(candidate, baseline):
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


def choose_offset(target, scores, ties, groups):
    quotas = coverage_quotas(groups)
    symmetric = outcomes(
        target, scores, ranked_answers(scores, ties, groups, quotas, 0)
    )
    best = (
        int(symmetric["strong_high_correct"].sum()),
        int(symmetric["correct"].sum()),
    )
    selected = 0.0
    for offset in OFFSETS[1:]:
        keep = ranked_answers(scores, ties, groups, quotas, offset)
        candidate = outcomes(target, scores, keep)
        performance = (
            int(candidate["strong_high_correct"].sum()),
            int(candidate["correct"].sum()),
        )
        if performance > best and all(guards(candidate, symmetric).values()):
            best, selected = performance, offset
    return selected


def answer_masks(data, reference):
    y = data.target.astype(float)
    h1 = data.features["l1_optimus_1"].astype(float)
    gram = h1 @ h1.T
    ties = np.array(
        [hashlib.sha256(f"20261206:{case}".encode()).hexdigest() for case in data.ids]
    )
    outer = e492.cross_validation(np.arange(len(y)), data.folds, data.families, y)
    groups = [(fold, held) for fold, _, held in outer]
    quotas = coverage_quotas(groups)
    masks = {arm: np.zeros(len(y), dtype=bool) for arm in ARMS}
    ledger = []
    for fold, fit, held in outer:
        inner = e492.cross_validation(fit, data.folds, data.families, y)
        inner_groups = [(key, assessed) for key, _, assessed in inner]
        inner_scores = {key: np.full(len(y), np.nan) for key in (BASE, DENSITY)}
        for _, inner_fit, inner_held in inner:
            predictions = h1_stacker(
                data, h1, gram, inner_fit, inner_held, include_density=True
            )
            for key, scores in predictions.items():
                inner_scores[key][inner_held] = scores
        if not all(np.isfinite(scores[fit]).all() for scores in inner_scores.values()):
            raise ValueError("An inner stacker omitted calibration rows")
        receipt = {
            "fold": fold,
            "held_rows": len(held),
            "held_answers": quotas[fold],
            "calibration_answers_by_fold": coverage_quotas(inner_groups),
        }
        for key, symmetric, asymmetric in (
            (BASE, H1_SYM, H1_ASYM),
            (DENSITY, DENSITY_SYM, DENSITY_ASYM),
        ):
            offset = choose_offset(y, inner_scores[key], ties, inner_groups)
            for arm, value in ((symmetric, 0), (asymmetric, offset)):
                masks[arm][held] = ranked_answers(
                    reference[key], ties, [(fold, held)], quotas, value
                )[held]
            receipt[f"{asymmetric}_offset"] = offset
        ledger.append(receipt)
    if any(int(mask.sum()) != sum(quotas.values()) for mask in masks.values()):
        raise ValueError("The answer budgets differ")
    return masks, ledger


def evaluate(data, reference, masks, *, draws_count=e492.DRAWS):
    y = data.target
    strong_high = y <= -0.30
    draws = e492.stratified_record_draws(y >= 0, data.families, draws_count, e492.SEED)
    eligible = np.array([strong_high[draw].sum() for draw in draws])
    if not eligible.all():
        raise ValueError("Strong high-risk support is missing in a bootstrap draw")
    decisions, answers, yields = {}, {}, {}
    for arm, score in zip(
        ARMS, (reference[BASE],) * 2 + (reference[DENSITY],) * 2, strict=True
    ):
        keep = masks[arm]
        decisions[arm] = outcomes(y, score, keep)
        hits = decisions[arm]["strong_high_correct"]
        yields[arm] = np.array([hits[draw].sum() for draw in draws]) / eligible
        answers[arm] = {
            **{name: int(values.sum()) for name, values in decisions[arm].items()},
            "answered": int(keep.sum()),
            "high_risk_calls": int((keep & (score < 0)).sum()),
            "deferred_high_risk": int((~keep & (y < 0)).sum()),
            "deferred_nonnegative": int((~keep & (y >= 0)).sum()),
            "agreement": float(decisions[arm]["correct"].sum() / keep.sum()),
            "strong_high_answer_yield": float(hits.sum() / strong_high.sum()),
        }
    contrasts = {}
    for candidate, baseline in CONTRASTS:
        after, before = decisions[candidate], decisions[baseline]
        contrasts[f"{candidate}_vs_{baseline}"] = {
            "delta_strong_high_correct": answers[candidate]["strong_high_correct"]
            - answers[baseline]["strong_high_correct"],
            "delta_strong_high_answer_yield": answers[candidate][
                "strong_high_answer_yield"
            ]
            - answers[baseline]["strong_high_answer_yield"],
            "delta_strong_high_answer_yield_ci": np.quantile(
                yields[candidate] - yields[baseline], (0.025, 0.975)
            ).tolist(),
            "delta_agreement": answers[candidate]["agreement"]
            - answers[baseline]["agreement"],
            "directional_miss_transitions": {
                risk: {
                    "introduced": int((after[risk] & ~before[risk]).sum()),
                    "resolved": int((before[risk] & ~after[risk]).sum()),
                }
                for risk in ("strong_high_miss", "strong_low_miss")
            },
        }
    primary = contrasts[f"{DENSITY_ASYM}_vs_{H1_ASYM}"]
    screen = {
        "at_least_five_additional_correct_strong_high_answers": primary[
            "delta_strong_high_correct"
        ]
        >= PRIMARY_GAIN,
        "paired_lower_bound_above_zero": primary["delta_strong_high_answer_yield_ci"][0]
        > 0,
        "preserves_density_symmetric_strong_high_correct": answers[DENSITY_ASYM][
            "strong_high_correct"
        ]
        >= answers[DENSITY_SYM]["strong_high_correct"],
        **{
            f"vs_{baseline}_{name}": passed
            for baseline in (H1_ASYM, DENSITY_SYM)
            for name, passed in guards(
                decisions[DENSITY_ASYM], decisions[baseline]
            ).items()
        },
    }
    return {
        "strong_high_risk_eligible": int(strong_high.sum()),
        "strong_low_risk_eligible": int((y >= 0.30).sum()),
        "matched_coverage": answers,
        "paired_contrasts": contrasts,
        "descriptive_density_by_margin_yield_interaction": contrasts[
            f"{DENSITY_ASYM}_vs_{DENSITY_SYM}"
        ]["delta_strong_high_answer_yield"]
        - contrasts[f"{H1_ASYM}_vs_{H1_SYM}"]["delta_strong_high_answer_yield"],
        "screen_gates": screen,
        "passes_development_screen": all(screen.values()),
    }


def run(config, output, scratch):
    if os.path.lexists(output) or not output.parent.is_dir():
        raise FitStageError("use_new_output_under_existing_parent")
    with TemporaryDirectory(prefix="e541-inputs-", dir=scratch) as work:
        inputs = build_fit_inputs(config, Path(work))
        data, lock_sha = e492.load_inputs(inputs)
        if lock_sha != LOCK_SHA:
            raise ValueError("Unexpected E492 source lock")
        reference, provenance = verify_reference(Path(config["e492_fit"]), inputs, data)
        with threadpool_limits(limits=4, user_api="blas"):
            replay, _ = e492.fit_nested_optimus_mitosis(data)
            parity = verify_parity(replay, reference, data.ids)
            masks, ledger = answer_masks(data, reference)
            metrics = evaluate(data, reference, masks)
    if (
        sum(ledger_row["held_answers"] for ledger_row in ledger)
        != NOMINAL_ANSWER_NUMERATOR
    ):
        raise ValueError("Require the original 662-answer budget")
    report = {
        "experiment": "E541",
        "scope": "exploratory_original_training_grouped_oof",
        "training_slides": len(data.ids),
        "normalized_families": len(set(data.families)),
        "archive_inputs": [],
        "test_inputs": [],
        "paired_family_bootstrap_draws": e492.DRAWS,
        "paired_family_bootstrap_seed": e492.SEED,
        "input_provenance": provenance,
        "e492_rowwise_parity": parity,
        "held_fold_receipts": ledger,
        "zero_cutoff": {
            arm: point_estimates(data.target, score) for arm, score in reference.items()
        },
    } | metrics
    encoded = json.dumps(report, allow_nan=False, sort_keys=True)
    with TemporaryDirectory(prefix=".e541-", dir=output.parent) as temp:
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
        parser.exit(1, f"E541 stage failed: {exc}\n")
    except OSError as exc:
        parser.exit(1, f"E541 storage access failed with errno {exc.errno}\n")
    except (ValueError, KeyError, TypeError, AttributeError, np.linalg.LinAlgError):
        parser.exit(1, "E541 invalid input, score parity, fit or selection\n")


if __name__ == "__main__":
    main()
