"""Report uncertainty for the frozen L2 CM5 predictions by year and sending institution."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from scripts.ml.record_families import canonical_family


LOCK_SHA = "f8de5403ab0eb5ae5f606b1f6c5a57819002631eed3f23d68da81ee7dd189636"
INPUTS = (
    "e09_manifest",
    "e09_predictions",
    "e130_scores",
    "e141_crosswalk",
    "e143_deidentified_reference",
    "e143_protected_linkage_freeze",
    "e144_deidentified_reference",
)
SCOPES = {"train_oof": "record_grouped_oof_v1", "archived_val": "archived_val_304"}
YEAR_PARITY = {
    "observed_negative_fraction": "high_risk_negative_fraction_observed",
    "predicted_negative_fraction": "high_risk_negative_fraction_predicted",
}
YEAR_PARITY.update(
    {
        key: key
        for key in (
            "auroc",
            "mae",
            "pearson",
            "spearman",
            "sign_accuracy",
            "sign_kappa",
        )
    }
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def load_scores(args, pins):
    manifest = json.loads(args.e09_manifest.read_bytes())
    if manifest["artifacts"]["predictions.private.csv"] != pins["e09_predictions"]:
        raise ValueError("The sealed E09 manifest does not confirm the prediction CSV")
    rows = read_csv(args.e09_predictions)
    with np.load(args.e130_scores, allow_pickle=False) as scores:
        target = scores["labels"]
        prediction = scores["scores"][:, 0]
        family = scores["families"]
        year = scores["years"]
        folds = scores["folds"]
    slide = np.asarray([row["slide_id"] for row in rows])
    split = np.asarray([row["scope"] for row in rows])
    if (
        Counter(split) != {"train_oof": 1428, "archived_val": 304}
        or len(set(slide)) != len(rows)
        or not np.isfinite(target).all()
        or not np.isfinite(prediction).all()
        or not np.array_equal(target, [float(row["target"]) for row in rows])
        or not np.array_equal(
            family, [canonical_family(row["record_num"]) for row in rows]
        )
        or not np.array_equal(folds, [int(row["fold"]) for row in rows])
        or not np.array_equal(
            year,
            [
                int(row["assay_year"]) if row["assay_year"] != "unknown" else 0
                for row in rows
            ],
        )
        or not set(year) <= {0, 2023, 2024, 2025, 2026}
    ):
        raise ValueError(
            "E130 rows do not reconcile to the sealed E09 ordering and metadata"
        )
    return target, prediction, family, year, folds, slide, split


def sending_groups(args, slide, family, folds):
    frozen = json.loads(args.e143_protected_linkage_freeze.read_bytes())
    rows = read_csv(args.e141_crosswalk)
    crosswalk = {row["slide_id"]: row for row in rows}
    if set(crosswalk) != set(slide) or len(rows) != len(slide):
        raise ValueError(
            "The sending-institution crosswalk does not cover the exact OOF roster"
        )
    domain = np.asarray([crosswalk[s]["lab_id"] for s in slide])
    state = np.asarray([crosswalk[s]["link_status"] for s in slide])
    order = np.argsort(slide, kind="stable")
    assignments = list(
        zip(*(x[order].tolist() for x in (slide, family, folds, domain)), strict=True)
    )
    assignment_digest = hashlib.sha256(
        json.dumps(assignments, separators=(",", ":")).encode()
    ).hexdigest()
    supported = {s for s in set(domain) - {""} if len(set(family[domain == s])) >= 30}
    if (
        not np.array_equal(folds, [int(crosswalk[s]["fold"]) for s in slide])
        or not np.array_equal(domain != "", state == "Linked")
        or dict(Counter(state)) != frozen["link_status_counts"]
        or assignment_digest != frozen["private_ordered_group_assignments_sha256"]
        or supported != set(frozen["group_support"])
        or len(supported) != 9
    ):
        raise ValueError(
            "The protected institution assignment or frozen support changed"
        )
    for group in supported:
        mask = domain == group
        prior = frozen["group_support"][group]
        if (int(mask.sum()), len(set(family[mask]))) != (
            prior["held_slides"],
            prior["held_normalized_families"],
        ):
            raise ValueError("Sending-institution support differs from the E143 freeze")
    return domain, state, sorted(supported)


def correlation(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / denominator) if denominator else np.nan


def measure(target, prediction):
    observed = target < 0
    predicted = prediction < 0
    n_negative = int(observed.sum())
    n_nonnegative = len(target) - n_negative
    observed_fraction = float(observed.mean())
    predicted_fraction = float(predicted.mean())
    sign_accuracy = float(np.mean(observed == predicted))
    expected_agreement = observed_fraction * predicted_fraction + (
        1 - observed_fraction
    ) * (1 - predicted_fraction)
    # Nonnegative labels and increasing scores give the same AUROC as
    # negative labels and decreasing scores.
    prediction_rank = rankdata(prediction)
    auc = np.nan
    if n_negative and n_nonnegative:
        auc = prediction_rank[~observed].sum() - n_nonnegative * (n_nonnegative + 1) / 2
        auc /= n_nonnegative * n_negative
    return {
        "auroc": float(auc),
        "mae": float(np.mean(np.abs(target - prediction))),
        "pearson": correlation(target, prediction),
        "spearman": correlation(rankdata(target), prediction_rank),
        "sign_accuracy": sign_accuracy,
        "sign_kappa": (
            (sign_accuracy - expected_agreement) / (1 - expected_agreement)
            if expected_agreement < 1
            else np.nan
        ),
        "observed_negative_fraction": observed_fraction,
        "predicted_negative_fraction": predicted_fraction,
        "predicted_minus_observed_negative_fraction": predicted_fraction
        - observed_fraction,
    }


def family_draws(families, rng, replicates):
    _, inverse = np.unique(families, return_inverse=True)
    family_indices = np.argsort(inverse, kind="stable")
    members = np.split(family_indices, np.cumsum(np.bincount(inverse))[:-1])
    for sample in rng.integers(len(members), size=(replicates, len(members))):
        yield np.concatenate([members[i] for i in sample])


def summarize(target, prediction, families, rng, lock):
    counts = [len(set(families[target < 0])), len(set(families[target >= 0]))]
    minimum = lock["grouping"][
        "minimum_distinct_families_per_reference_sign_for_intervals"
    ]
    replicates = lock["reporting"]["replicates"]
    point = measure(target, prediction)
    draws = {key: [] for key in point}
    if min(counts) >= minimum:
        for ix in family_draws(families, rng, replicates):
            for key, value in measure(target[ix], prediction[ix]).items():
                if np.isfinite(value):
                    draws[key].append(value)
    metrics = {}
    for key, value in point.items():
        valid = draws[key]
        metrics[key] = {
            "estimate": value if np.isfinite(value) else None,
            "ci95": np.quantile(valid, (0.025, 0.975)).tolist()
            if len(valid) >= 0.95 * replicates
            else None,
            "valid_draws": len(valid),
        }
    return {
        "slides": len(target),
        "families": len(set(families)),
        "reference_negative_slides": int(np.sum(target < 0)),
        "reference_nonnegative_slides": int(np.sum(target >= 0)),
        "families_with_negative_reference": counts[0],
        "families_with_nonnegative_reference": counts[1],
        "metrics": metrics,
    }


def verify_point(result, source, mapping):
    for metric, old_key in mapping.items():
        if not np.isclose(
            result["metrics"][metric]["estimate"], source[old_key], rtol=0, atol=1e-10
        ):
            raise ValueError(f"{metric} differs from the published reference")


def run(args, lock):
    reference_year = json.loads(args.e144_deidentified_reference.read_bytes())
    reference_site = json.loads(args.e143_deidentified_reference.read_bytes())
    if reference_year["source_score_sha256"] != lock["inputs"]["e130_scores"]:
        raise ValueError("E144 was not based on the pinned E130 scores")
    y, p, family, year, folds, slide, split = load_scores(args, lock["inputs"])
    rng = np.random.default_rng(lock["reporting"]["seed"])
    year_output = {}
    for label, scope in SCOPES.items():
        cohort = split == label
        results = {}
        for value in (2023, 2024, 2025, 2026):
            mask = cohort & (year == value)
            if int(mask.sum()) < 12 or len(set(y[mask] < 0)) < 2:
                continue
            row = summarize(y[mask], p[mask], family[mask], rng, lock)
            source = reference_year["cohorts"][scope]["by_year"][str(value)]
            if row["slides"] != source["n"]:
                raise ValueError("Year support differs from E144")
            verify_point(row, source, YEAR_PARITY)
            results[str(value)] = row
        if set(results) != set(reference_year["cohorts"][scope]["by_year"]):
            raise ValueError("E144 year eligibility differs")
        year_output[scope] = {
            "slides": int(cohort.sum()),
            "year_unknown_slides": int(np.sum(cohort & (year == 0))),
            "by_year": results,
        }
    train = split == "train_oof"
    y, p, family = (array[train] for array in (y, p, family))
    domain, state, supported = sending_groups(args, slide[train], family, folds[train])
    site_output = {}
    for group in supported:
        mask = domain == group
        row = summarize(y[mask], p[mask], family[mask], rng, lock)
        source = reference_site["within_institution_grouped_oof"][group]
        if (row["slides"], row["reference_negative_slides"]) != (
            source["slides"],
            source["reference_negative"],
        ):
            raise ValueError("Sending-institution support differs from E143")
        verify_point(
            row,
            source["metrics"]["raw_alpha100"],
            {"auroc": "val_auroc", "mae": "val_index_mae"},
        )
        site_output[group] = row
    return {
        "experiment": lock["experiment"],
        "source_sha256": lock["inputs"]
        | {"protocol": LOCK_SHA, "worker": digest(Path(__file__))},
        "scope": lock["scope"],
        "reporting": lock["reporting"],
        "verification": "All eight common point estimates in each of the eight year strata agree with E144. For all nine anonymous institutions, raw AUROC and MAE agree with E143 within 1e-10.",
        "year": year_output,
        "sending_institution_training_oof": {
            "slides": len(domain),
            "anonymous_institutions_linked": len(set(domain) - {""}),
            "link_status_counts": dict(sorted(Counter(state).items())),
            "eligible_slides": sum(row["slides"] for row in site_output.values()),
            "linked_slides_in_smaller_groups": int(
                ((domain != "") & ~np.isin(domain, supported)).sum()
            ),
            "by_anonymous_institution": site_output,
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
        raise ValueError("The E287 reporting protocol changed")
    lock = json.loads(args.lock.read_bytes())
    for name, pin in lock["inputs"].items():
        path = getattr(args, name)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError(f"The pinned input changed ({name})")
    result = run(args, lock)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
