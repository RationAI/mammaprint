"""Audit fixed H1 cutoff scores at matched answer coverage."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import load_membership
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import SCORE_COLUMNS
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import (
    COHORTS,
    DRAWS,
    POOL_WORKERS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRONG,
    TOL,
    WIDTHS,
    arm_metrics,
    open_archives,
    refuse_unpublished,
)
from scripts.ml.run_e564_residual90_cutoff_transfer import (
    AND,
    BASELINE,
    BLEND,
    ENCODERS,
    MASKS,
    evaluate,
    pool_slide,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E567"
H1 = "h1_residual90"
VIRCHOW = "virchow2_residual90"
ARMS = (BASELINE, AND, BLEND)
COMPARISONS = ((BLEND, BASELINE), (AND, BASELINE), (BLEND, AND))
ANSWER_NUMERATOR = 662
ANSWER_DENOMINATOR = 1428
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"


def coverage_mask(score, slide_ids):
    """Use E511's label-blind margin ranking and hashed tie break."""
    answer_count = len(score) * ANSWER_NUMERATOR // ANSWER_DENOMINATOR
    ties = [
        hashlib.sha256(f"20261206:{slide}".encode()).hexdigest() for slide in slide_ids
    ]
    order = np.lexsort((ties, -np.abs(score)))
    keep = np.zeros(len(score), dtype=bool)
    keep[order[:answer_count]] = True
    return keep


def directions(target):
    return {"strong_high_risk": target <= -STRONG, "strong_low_risk": target >= STRONG}


def summarize_policy(target, score, keep):
    correct = (score >= 0) == (target >= 0)
    answered = int(keep.sum())
    return {
        "answered": answered,
        "coverage": answered / len(target),
        "correct_answers": int((keep & correct).sum()),
        "agreement": float(correct[keep].mean()),
        "deferred": int((~keep).sum()),
        "deferred_high_risk": int((~keep & (target < 0)).sum()),
        "deferred_low_risk": int((~keep & (target >= 0)).sum()),
        "strong_directions": {
            name: {
                "eligible": int(risk.sum()),
                "answered": int((risk & keep).sum()),
                "correct_answers": int((risk & keep & correct).sum()),
                "misses": int((risk & keep & ~correct).sum()),
                "deferred": int((risk & ~keep).sum()),
            }
            for name, risk in directions(target).items()
        },
    }


def paired_rate(target, before, after, draws):
    delta = after.astype(int) - before.astype(int)
    estimates = [
        delta[draw][target[draw]].mean() for draw in draws if target[draw].any()
    ]
    return {
        "delta": float(delta[target].mean()) if target.any() else None,
        "ci95": np.quantile(estimates, (0.025, 0.975)).tolist() if estimates else None,
    }


def compare(target, reference, candidate, before, after, draws):
    old_correct = (reference >= 0) == (target >= 0)
    new_correct = (candidate >= 0) == (target >= 0)
    shared = before & after
    disagree = (reference >= 0) != (candidate >= 0)
    agreement = []
    for draw in draws:
        old_rows, new_rows = draw[before[draw]], draw[after[draw]]
        if old_rows.size and new_rows.size:
            agreement.append(
                new_correct[new_rows].mean() - old_correct[old_rows].mean()
            )
    strong = {}
    for name, risk in directions(target).items():
        old_miss = risk & before & ~old_correct
        new_miss = risk & after & ~new_correct
        strong[name] = {
            "baseline_misses": int(old_miss.sum()),
            "candidate_misses": int(new_miss.sum()),
            "misses_corrected_by_changed_call": int(
                (shared & old_miss & new_correct).sum()
            ),
            "misses_introduced_by_changed_call": int(
                (shared & new_miss & old_correct).sum()
            ),
            "misses_removed_by_deferral": int((old_miss & ~after).sum()),
            "misses_introduced_by_new_answer": int((new_miss & ~before).sum()),
            "newly_deferred": int((risk & before & ~after).sum()),
            "newly_answered": int((risk & after & ~before).sum()),
            "paired_miss_fraction_of_all_strong_cases": paired_rate(
                risk, old_miss, new_miss, draws
            ),
            "paired_deferral_fraction_of_all_strong_cases": paired_rate(
                risk, ~before, ~after, draws
            ),
        }
    return {
        "all_score_sign_disagreements": int(disagree.sum()),
        "shared_answer_sign_disagreements": int((shared & disagree).sum()),
        "shared_answers": int(shared.sum()),
        "newly_deferred": int((before & ~after).sum()),
        "newly_answered": int((after & ~before).sum()),
        "delta_agreement": float(
            new_correct[after].mean() - old_correct[before].mean()
        ),
        "paired_agreement_ci95": np.quantile(agreement, (0.025, 0.975)).tolist()
        if agreement
        else None,
        "strong_directions": strong,
    }


def summarize(slide_ids, target, families, scores, expected):
    keep = {arm: coverage_mask(score, slide_ids) for arm, score in scores.items()}
    full = np.ones(len(target), dtype=bool)
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    point_metrics = {}
    for arm, score in scores.items():
        point_metrics[arm] = arm_metrics(target, score)
        if not all(
            abs(point_metrics[arm][key] - value) <= TOL
            for key, value in expected[arm].items()
        ):
            raise ValueError("An H1 score did not replay the E564 metrics")
    return {
        "slides": len(target),
        "families": len(set(families)),
        "full_cohort_metrics": point_metrics,
        "matched_coverage": {
            arm: summarize_policy(target, score, keep[arm])
            for arm, score in scores.items()
        },
        "comparisons": {
            f"{after}_minus_{before}": {
                "all_cases": compare(
                    target, scores[before], scores[after], full, full, draws
                ),
                "matched_coverage": compare(
                    target,
                    scores[before],
                    scores[after],
                    keep[before],
                    keep[after],
                    draws,
                ),
            }
            for after, before in COMPARISONS
        },
    }


def run(config, scratch):
    specs = config["archives"]
    if set(specs) != {H1, VIRCHOW} or (
        config["reference_roster"]["sha256"] != ROSTER_SHA256
        or config["data_mapping"]["sha256"] != MAPPING_SHA256
    ):
        raise ValueError(
            "Expected the two E564 archives and the pinned development roster and mapping"
        )
    refuse_unpublished(specs)
    roster = load_reference_roster(config)
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    slides = sorted(roster)
    splits = np.array([roster[s]["split"] for s in slides])
    records = [roster[s]["record_num"] for s in slides]
    folds = np.array([roster[s]["fold"] for s in slides])
    families = np.array([canonical_family(record) for record in records])
    if any(
        s not in mapping or mapping[s].split != split or mapping[s].record_num != record
        for s, split, record in zip(slides, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in slides], dtype=np.float64)
    scopes = {name: np.flatnonzero(splits == name) for name in SPLIT_COUNTS}
    if {
        name: len(rows) for name, rows in scopes.items()
    } != SPLIT_COUNTS or not np.isfinite(target).all():
        raise ValueError("Unexpected development coverage")
    archives, receipts = {}, {}
    for arm, spec in specs.items():
        archives[arm], receipts[arm] = open_archives(spec, roster)
        if receipts[arm] != spec["inventory"]:
            raise ValueError("An E564 archive inventory changed")

    def one(slide):
        split = roster[slide]["split"]
        fields = ["x", "y", "embedding"]
        h1 = archives[H1][split].table(slide, scratch, fields)
        virchow = archives[VIRCHOW][split].table(
            slide, scratch, [*fields, *SCORE_COLUMNS]
        )
        means, counts = pool_slide(h1, virchow, slide)
        return means[H1], counts

    features = np.empty(
        (len(MASKS), len(slides), WIDTHS[ENCODERS[H1]]), dtype=np.float32
    )
    counts = np.empty((len(slides), len(MASKS)), dtype=np.int64)
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for start in range(0, len(slides), 4 * POOL_WORKERS):
            batch = slides[start : start + 4 * POOL_WORKERS]
            for i, (means, count) in enumerate(pool.map(one, batch), start):
                features[:, i] = means
                counts[i] = count

    coverage = {}
    for name, rows in scopes.items():
        coverage[name] = {
            arm: {
                "tiles": int(counts[rows, i].sum()),
                "slides_with_tiles": int(np.count_nonzero(counts[rows, i])),
            }
            for i, arm in enumerate(MASKS)
            if arm in ARMS
        }
    if coverage != config["coverage"]:
        raise ValueError("The covered tiles or slides differ from E564")
    train, val = scopes["train"], scopes["val"]
    with threadpool_limits(limits=POOL_WORKERS, user_api="blas"):
        predictions = evaluate(features, counts, target, families, folds, train, val)
    cohort_results = {
        name: summarize(
            np.asarray(slides)[rows],
            target[rows],
            families[rows],
            {arm: scores[arm] for arm in ARMS},
            config["expected"][name],
        )
        for name, rows, scores in zip(COHORTS, (train, val), predictions, strict=True)
    }
    return {
        "experiment": EXPERIMENT,
        "primary_cohort": COHORTS[0],
        "answer_fraction_numerator": ANSWER_NUMERATOR,
        "answer_fraction_denominator": ANSWER_DENOMINATOR,
        "archive_inputs": receipts,
        "tile_coverage": coverage,
        "validation_fit_slides": len(purged_indices(families, train, val)),
        "cohorts": cohort_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    report = run(json.loads(args.config.read_bytes()), args.scratch)
    print(json.dumps(report, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
