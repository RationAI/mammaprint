"""Report family-bootstrap tier and magnitude accuracy on the frozen E130 scores."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.ml.backfill_e287_a2_reporting_intervals import (
    SCOPES,
    digest,
    family_draws,
    load_scores,
)


LOCK_SHA = "d72695b9c6f2356313210fedd78783c2a96b79325f64fff4669af570a6059fd3"
INPUTS = (
    "e09_manifest",
    "e09_predictions",
    "e130_scores",
    "e144_deidentified_reference",
)
TIERS = ("high_2", "high_1", "low", "ultralow")
BANDS = ("0_to_lt_0.05", "0.05_to_lt_0.10", "0.10_to_0.20", "gt_0.20")
TAIL_OUTCOMES = ("exact_tier", "same_sign_adjacent", "wrong_sign")


def tiers(index):
    return np.select([index <= -0.57, index < 0, index <= 0.355], [0, 1, 2], default=3)


def magnitude_bands(index):
    magnitude = np.abs(index)
    return np.select(
        [magnitude < 0.05, magnitude < 0.10, magnitude <= 0.20], [0, 1, 2], default=3
    )


def confusion_tables(reference_code, magnitude_code):
    tier = np.bincount(reference_code, minlength=16).reshape(4, 4)
    magnitude = np.bincount(magnitude_code, minlength=8).reshape(4, 2)
    return tier, magnitude


def kappa(tier):
    count = int(tier.sum())
    observed_agreement = np.trace(tier) / count
    expected_agreement = (tier.sum(axis=0) @ tier.sum(axis=1)) / count**2
    if expected_agreement == 1:
        return np.nan
    return (observed_agreement - expected_agreement) / (1 - expected_agreement)


def proportions(tier, magnitude):
    tier_n = tier.sum(axis=1)
    band_n = magnitude.sum(axis=1)
    tail_n = int(tier_n[[0, 3]].sum())
    tail_exact = int(tier[0, 0] + tier[3, 3])
    tail_adjacent = int(tier[0, 1] + tier[3, 2])
    return {
        "exact_tier_accuracy": (int(np.trace(tier)), int(tier_n.sum())),
        **{
            f"recall_{name}": (int(tier[i, i]), int(tier_n[i]))
            for i, name in enumerate(TIERS)
        },
        **{
            f"sign_accuracy_{name}": (int(magnitude[i, 1]), int(band_n[i]))
            for i, name in enumerate(BANDS)
        },
        "tail_exact_tier": (tail_exact, tail_n),
        "tail_same_sign_adjacent": (tail_adjacent, tail_n),
        "tail_wrong_sign": (tail_n - tail_exact - tail_adjacent, tail_n),
    }


def intervals(samples, replicates):
    valid = np.asarray(samples)[np.isfinite(samples)]
    return {
        "ci95": (
            np.quantile(valid, (0.025, 0.975)).tolist()
            if len(valid) >= 0.95 * replicates
            else None
        ),
        "valid_draws": len(valid),
    }


def report_proportion(successes, total, families, samples, replicates):
    row = {
        "count": successes,
        "slides": total,
        "families": families,
        "estimate": successes / total,
        **intervals(samples, replicates),
    }
    if successes in (0, total):
        row["ci95"] = None
        row["interval_reason"] = "degenerate at an observed boundary"
        if families == total:
            tail = 0.05 ** (1 / total)
            row["one_sided_exact_binomial_95"] = (
                {"upper": 1 - tail} if successes == 0 else {"lower": tail}
            )
    return row


def verify_e144(tier, magnitude, reference):
    if tier.tolist() != reference["tier_confusion"]:
        raise ValueError("Four-tier confusion changed from E144")
    if not np.isclose(kappa(tier), reference["tier_kappa_unweighted"], rtol=0, atol=1e-12):
        raise ValueError("Four-tier kappa changed from E144")
    metrics = proportions(tier, magnitude)
    for name in TIERS:
        prior = reference["by_reference_tier"][name]
        if metrics[f"recall_{name}"] != (prior["exact_tier_correct"], prior["n"]):
            raise ValueError(f"Tier counts changed from E144 ({name})")
    for name in BANDS:
        prior = reference["by_reference_absolute_index"][name]
        if metrics[f"sign_accuracy_{name}"] != (prior["sign_correct"], prior["n"]):
            raise ValueError(f"Magnitude counts changed from E144 ({name})")


def summarize(target, prediction, families, reference, rng, replicates):
    recorded_tier = tiers(target)
    magnitude = magnitude_bands(target)
    tier_code = 4 * recorded_tier + tiers(prediction)
    magnitude_code = 2 * magnitude + ((target < 0) == (prediction < 0))
    tier_table, magnitude_table = confusion_tables(tier_code, magnitude_code)
    verify_e144(tier_table, magnitude_table, reference)
    point = proportions(tier_table, magnitude_table)
    samples = {metric: [] for metric in point}
    kappa_samples = []
    for indices in family_draws(families, rng, replicates):
        tier, band = confusion_tables(tier_code[indices], magnitude_code[indices])
        for metric, (successes, denominator) in proportions(tier, band).items():
            samples[metric].append(successes / denominator if denominator else np.nan)
        kappa_samples.append(kappa(tier))

    all_families = len(set(families))
    tail_families = len(set(families[(recorded_tier == 0) | (recorded_tier == 3)]))
    eligible_families = {
        "exact_tier_accuracy": all_families,
        **{
            f"recall_{name}": len(set(families[recorded_tier == i]))
            for i, name in enumerate(TIERS)
        },
        **{
            f"sign_accuracy_{name}": len(set(families[magnitude == i]))
            for i, name in enumerate(BANDS)
        },
        **{f"tail_{name}": tail_families for name in TAIL_OUTCOMES},
    }
    return {
        "slides": len(target),
        "families": all_families,
        "proportions": {
            metric: report_proportion(
                *counts, eligible_families[metric], samples[metric], replicates
            )
            for metric, counts in point.items()
        },
        "four_tier_kappa": {
            "estimate": float(kappa(tier_table)),
            **intervals(kappa_samples, replicates),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name in INPUTS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    if args.lock.is_symlink() or digest(args.lock) != LOCK_SHA:
        raise ValueError("The E311 reporting protocol changed")
    lock = json.loads(args.lock.read_bytes())
    for name, pin in lock["inputs"].items():
        path = getattr(args, name)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError(f"The pinned input changed ({name})")
    y, p, family, _, _, _, split = load_scores(args, lock["inputs"])
    reference = json.loads(args.e144_deidentified_reference.read_bytes())
    if reference["source_score_sha256"] != lock["inputs"]["e130_scores"]:
        raise ValueError("E144 was not based on the pinned E130 scores")
    rng = np.random.default_rng(lock["resampling"]["seed"])
    result = {
        "experiment": lock["experiment"],
        "scope": lock["scope"],
        "source_sha256": lock["inputs"]
        | {"protocol": LOCK_SHA, "worker": digest(Path(__file__))},
        "resampling": lock["resampling"],
        "cohorts": {},
    }
    for label, scope in SCOPES.items():
        mask = split == label
        result["cohorts"][scope] = summarize(
            y[mask],
            p[mask],
            family[mask],
            reference["cohorts"][scope]["slide_level"],
            rng,
            lock["resampling"]["replicates"],
        )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
