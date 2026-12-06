"""Report fixed-score slide and accession-proxy intervals for E144 endpoints."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.ml.backfill_e287_a2_reporting_intervals import (
    SCOPES,
    YEAR_PARITY,
    digest,
    family_draws,
    load_scores,
    measure,
)
from scripts.ml.backfill_e311_tier_magnitude_intervals import intervals, kappa, tiers


LOCK_SHA = "6b38ca3e15386f66ad3006ad43d33e359f3c7cb70b94048d2abd0c572564cd05"
INPUTS = (
    "e09_manifest",
    "e09_predictions",
    "e130_scores",
    "e144_deidentified_reference",
)
E144_NAMES = YEAR_PARITY | {
    "exact_four_tier_accuracy": "tier_exact_accuracy",
    "four_tier_kappa": "tier_kappa_unweighted",
}


def metrics(target, prediction, tier_code):
    confusion = np.bincount(tier_code, minlength=16).reshape(4, 4)
    return measure(target, prediction) | {
        "exact_four_tier_accuracy": float(np.trace(confusion) / len(target)),
        "four_tier_kappa": float(kappa(confusion)),
    }


def summarize(target, prediction, families, reference, metric_names, rng, replicates):
    if len(target) != reference["n"]:
        raise ValueError("Reporting denominator changed from E144")
    tier_code = 4 * tiers(target) + tiers(prediction)
    point = metrics(target, prediction, tier_code)
    for metric, prior in E144_NAMES.items():
        if not np.isclose(point[metric], reference[prior], atol=1e-12, rtol=0):
            raise ValueError(f"Point estimate changed from E144 ({metric})")
    draws = {name: [] for name in metric_names}
    for indices in family_draws(families, rng, replicates):
        sampled = metrics(target[indices], prediction[indices], tier_code[indices])
        for name in metric_names:
            draws[name].append(sampled[name])
    return {
        "rows": len(target),
        "families": len(np.unique(families)),
        "metrics": {
            name: {"estimate": point[name], **intervals(draws[name], replicates)}
            for name in metric_names
        },
    }


def collapse_families(target, prediction, family):
    proxy_target, proxy_prediction, proxy_family = [], [], []
    exclusions = repeated = 0
    for name in np.unique(family):
        rows = family == name
        recorded = target[rows]
        if np.any(recorded != recorded[0]):
            exclusions += 1
            continue
        repeated += len(recorded) > 1
        proxy_target.append(recorded[0])
        proxy_prediction.append(float(prediction[rows].mean()))
        proxy_family.append(name)
    return (
        (
            np.asarray(proxy_target),
            np.asarray(proxy_prediction),
            np.asarray(proxy_family),
        ),
        exclusions,
        repeated,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name in INPUTS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    if args.lock.is_symlink() or digest(args.lock) != LOCK_SHA:
        raise ValueError("The E350 reporting protocol changed")
    lock = json.loads(args.lock.read_bytes())
    for name, pin in lock["inputs"].items():
        path = getattr(args, name)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError(f"The pinned input changed ({name})")
    target, prediction, family, _, _, _, split = load_scores(args, lock["inputs"])
    reference = json.loads(args.e144_deidentified_reference.read_bytes())
    if reference["source_score_sha256"] != lock["inputs"]["e130_scores"]:
        raise ValueError("E144 does not correspond to the pinned E130 scores")
    options = (
        lock["metrics"],
        np.random.default_rng(lock["resampling"]["seed"]),
        lock["resampling"]["replicates"],
    )
    result = {
        "experiment": lock["experiment"],
        "scope": lock["scope"],
        "resampling": lock["resampling"],
        "source_sha256": lock["inputs"]
        | {"protocol": LOCK_SHA, "worker": digest(Path(__file__))},
        "cohorts": {},
    }
    for label, scope in SCOPES.items():
        mask = split == label
        slides = target[mask], prediction[mask], family[mask]
        proxies, excluded, repeated = collapse_families(*slides)
        prior = reference["cohorts"][scope]
        if (
            excluded != prior["families_with_conflicting_index_excluded"]
            or repeated != prior["families_retained_with_multiple_slides"]
        ):
            raise ValueError("Accession eligibility changed from E144")
        result["cohorts"][scope] = {
            "slide_level": summarize(*slides, prior["slide_level"], *options),
            "accession_family_proxy": summarize(
                *proxies, prior["accession_family_proxy"], *options
            ),
            "families_with_conflicting_index_excluded": excluded,
            "families_retained_with_multiple_slides": repeated,
        }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
