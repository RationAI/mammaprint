"""Analyse the returned E613 blinded concept ratings (descriptive, interpretive only).

Inputs are the custody role table (``panel-roles.csv``, no slide identifiers), the
completed rating sheet of reader 1, optionally the reader 2 subset sheet, and
optionally the E613 contributions ``aggregate.json`` for the cluster-drop rule.

Preregistered families, each controlled by Benjamini-Hochberg at q < 0.05:

1. primary: per feature, high-risk-direction vs low-risk-direction vs random panels
   (one chi-square test per feature);
2. pairwise: per feature, high vs random, low vs random and high vs low;
3. misses: per feature, strong high-risk miss panels vs random and vs low;
4. clusters: per cluster with at least ``MIN_CLUSTER_PANELS`` directional panels and
   per feature, that cluster's directional panels vs random panels.

Chi-square tests use Pearson's statistic without continuity correction on the
assessable categories. Rows or columns with no counts are dropped; a table smaller
than 2 x 2 is reported as untestable and left out of its family. Ungradable panels
are excluded. Reader 1 is primary; reader 2 gives Cohen's kappa on the overlap.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency

from scripts.ml.run_e613_h1_concept_review_packet import (
    CONCEPTS,
    CONTROL,
    HIGH,
    LOW,
    MISS,
    ROLES,
)


FEATURES = tuple(name for name in CONCEPTS if name != "gradability")
NOT_ASSESSABLE = "not_assessable"
ORDINAL = {
    "nuclear_atypia": ("1", "2", "3"),
    "tubule_formation": ("over_75pct", "10_to_75pct", "under_10pct"),
}
Q = 0.05
MIN_CLUSTER_PANELS = 5
POSITIVE_CONTROL = {
    "nuclear_atypia": "3",
    "tubule_formation": "under_10pct",
    "mitoses_seen": "yes",
}
DROP_COHORT = "grouped_oof_1428"
DROP_GROUPS = ("assay_high_risk_index_below_0", "assay_low_risk_index_0_or_above")


# ------------------------------------------------------------------ statistics


def benjamini_hochberg(pvalues):
    """Step-up BH adjusted p-values; ``None`` entries stay ``None`` and are not counted."""
    index = [i for i, p in enumerate(pvalues) if p is not None]
    adjusted = [None] * len(pvalues)
    if not index:
        return adjusted
    p = np.array([pvalues[i] for i in index], dtype=np.float64)
    if ((p < 0) | (p > 1)).any() or not np.isfinite(p).all():
        raise ValueError("p-values must lie in [0, 1]")
    m = len(p)
    order = np.argsort(p, kind="stable")
    scaled = p[order] * m / np.arange(1, m + 1)
    q = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    for position, i in enumerate(order):
        adjusted[index[i]] = float(q[position])
    return adjusted


def chi_square(table):
    """Pearson chi-square on a groups x categories count table, empty margins dropped."""
    table = np.asarray(table, dtype=np.float64)
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    if table.ndim != 2 or min(table.shape) < 2:
        return None
    statistic, p, dof, expected = chi2_contingency(table, correction=False)
    return {
        "statistic": float(statistic),
        "dof": int(dof),
        "p": float(p),
        "min_expected": float(expected.min()),
        "cells_expected_below_5": int((expected < 5).sum()),
    }


def cohen_kappa(first, second, categories=None, weighted=False):
    """Cohen's kappa; quadratic weights over ordered ``categories`` when weighted."""
    if len(first) != len(second) or not first:
        return None
    labels = list(categories) if categories else sorted(set(first) | set(second))
    position = {label: i for i, label in enumerate(labels)}
    k = len(labels)
    observed = np.zeros((k, k))
    for a, b in zip(first, second, strict=True):
        observed[position[a], position[b]] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    if weighted:
        grid = np.arange(k)
        weights = (grid[:, None] - grid[None, :]) ** 2 / max((k - 1) ** 2, 1)
    else:
        weights = 1.0 - np.eye(k)
    disagreement = float((weights * expected).sum())
    if disagreement == 0:
        return None
    return float(1.0 - (weights * observed).sum() / disagreement)


# ------------------------------------------------------------------ inputs


def read_roles(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    roles = {}
    for row in rows:
        if row["role"] not in ROLES or row["panel_code"] in roles:
            raise ValueError("Invalid or repeated panel in the role table")
        roles[row["panel_code"]] = {
            "role": row["role"],
            "cluster": int(row["cluster"]) if row["cluster"] != "" else None,
            "second_reader": row["second_reader"] == "1",
        }
    return roles


def read_ratings(path: Path, expected: set[str]) -> tuple[str, dict[str, dict]]:
    """One completed sheet: every expected panel once, only dictionary values."""
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    readers = {row["reader_id"].strip() for row in rows}
    if len(readers) != 1 or "" in readers:
        raise ValueError("A rating sheet must name exactly one reader")
    ratings = {}
    for row in rows:
        code = row["panel_code"]
        if code in ratings or code not in expected:
            raise ValueError("A rating sheet repeats or adds a panel")
        values = {}
        for name, allowed in CONCEPTS.items():
            value = row[name].strip()
            if value not in allowed:
                raise ValueError(f"Invalid {name} value in the rating sheet")
            values[name] = value
        ratings[code] = values
    if set(ratings) != expected:
        raise ValueError("A rating sheet does not cover its panels")
    return readers.pop(), ratings


# ------------------------------------------------------------------ analysis


def categories(feature):
    return tuple(value for value in CONCEPTS[feature] if value != NOT_ASSESSABLE)


def contingency(ratings, groups, feature):
    """Counts per group and assessable category, plus the not-assessable count."""
    levels = categories(feature)
    table, missing = [], {}
    for name, codes in groups.items():
        values = [ratings[code][feature] for code in codes]
        table.append([values.count(level) for level in levels])
        missing[name] = values.count(NOT_ASSESSABLE)
    counts = {
        name: dict(zip(levels, row, strict=True))
        for name, row in zip(groups, table, strict=True)
    }
    return np.array(table), counts, missing


def proportions(counts):
    total = sum(counts.values())
    return {k: (v / total if total else None) for k, v in counts.items()}


def run_family(ratings, comparisons):
    """Run every (label, feature, groups) comparison, then BH across the family."""
    results = []
    for label, feature, groups in comparisons:
        table, counts, missing = contingency(ratings, groups, feature)
        results.append(
            {
                "comparison": label,
                "feature": feature,
                "panels": {name: len(codes) for name, codes in groups.items()},
                "counts": counts,
                "proportions": {name: proportions(c) for name, c in counts.items()},
                "not_assessable": missing,
                "test": chi_square(table),
            }
        )
    q = benjamini_hochberg([r["test"]["p"] if r["test"] else None for r in results])
    for result, value in zip(results, q, strict=True):
        result["q"] = value
        result["significant"] = value is not None and value < Q
    return {
        "tests": len([r for r in results if r["test"]]),
        "untestable": len([r for r in results if not r["test"]]),
        "results": results,
    }


def drop_directions(aggregate):
    """Clusters whose removal moves assay high- and low-risk slides in opposite directions."""
    if aggregate is None:
        return None
    clusters = aggregate["cohorts"][DROP_COHORT]["clusters"]
    result = {}
    for entry in clusters:
        shift = entry["cluster_drop"]["mean_index_shift"]
        high, low = (shift[name] for name in DROP_GROUPS)
        result[entry["cluster"]] = {
            "mean_index_shift": shift,
            "opposite_directions": high is not None
            and low is not None
            and high * low < 0,
        }
    return result


def analyze(roles, reader_1, reader_2=None, contributions=None):
    first_id, first = reader_1
    gradable = {
        code for code, values in first.items() if values["gradability"] != "ungradable"
    }
    by_role = {
        role: sorted(c for c in gradable if roles[c]["role"] == role) for role in ROLES
    }
    primary = run_family(
        first,
        [
            ("high_vs_low_vs_random", f, {r: by_role[r] for r in (HIGH, LOW, CONTROL)})
            for f in FEATURES
        ],
    )
    pairs = ((HIGH, CONTROL), (LOW, CONTROL), (HIGH, LOW))
    pairwise = run_family(
        first,
        [
            (f"{a}_vs_{b}", f, {a: by_role[a], b: by_role[b]})
            for f in FEATURES
            for a, b in pairs
        ],
    )
    misses = run_family(
        first,
        [
            (f"{MISS}_vs_{b}", f, {MISS: by_role[MISS], b: by_role[b]})
            for f in FEATURES
            for b in (CONTROL, LOW)
        ],
    )
    directional = {}
    for code in gradable:
        if roles[code]["role"] != CONTROL:
            directional.setdefault(roles[code]["cluster"], []).append(code)
    eligible = sorted(
        k for k, codes in directional.items() if len(codes) >= MIN_CLUSTER_PANELS
    )
    clusters = run_family(
        first,
        [
            (
                f"cluster_{k}_vs_{CONTROL}",
                f,
                {f"cluster_{k}": sorted(directional[k]), CONTROL: by_role[CONTROL]},
            )
            for k in eligible
            for f in FEATURES
        ],
    )
    for result, (k, _) in zip(
        clusters["results"], ((k, f) for k in eligible for f in FEATURES), strict=True
    ):
        result["cluster"] = k

    pairwise_q = {(r["comparison"], r["feature"]): r for r in pairwise["results"]}
    positive = {}
    for feature, level in POSITIVE_CONTROL.items():
        entry = pairwise_q[(f"{HIGH}_vs_{LOW}", feature)]
        high = entry["proportions"][HIGH].get(level)
        low = entry["proportions"][LOW].get(level)
        positive[feature] = {
            "level": level,
            "high_risk_direction_proportion": high,
            "low_risk_direction_proportion": low,
            "q_high_vs_low": entry["q"],
            "retrieved": high is not None
            and low is not None
            and high > low
            and entry["significant"],
        }

    drops = drop_directions(contributions)
    candidates = []
    if drops is not None:
        for result in clusters["results"]:
            k = result["cluster"]
            if result["significant"] and drops.get(k, {}).get("opposite_directions"):
                candidates.append(
                    {
                        "cluster": k,
                        "feature": result["feature"],
                        "q": result["q"],
                        "proportions": result["proportions"],
                        "cluster_drop_mean_index_shift": drops[k]["mean_index_shift"],
                    }
                )

    agreement = None
    if reader_2 is not None:
        second_id, second = reader_2
        if second_id == first_id:
            raise ValueError("The second reader must differ from the first")
        overlap = sorted(set(second) & set(first))
        agreement = {"panels": len(overlap), "features": {}}
        for feature in CONCEPTS:
            a = [first[c][feature] for c in overlap]
            b = [second[c][feature] for c in overlap]
            entry = {
                "exact_agreement": float(
                    np.mean([x == y for x, y in zip(a, b, strict=True)])
                )
                if overlap
                else None,
                "kappa": cohen_kappa(a, b, CONCEPTS[feature]),
            }
            if feature in ORDINAL:
                pairs_ok = [
                    (x, y)
                    for x, y in zip(a, b, strict=True)
                    if x != NOT_ASSESSABLE and y != NOT_ASSESSABLE
                ]
                entry["quadratic_weighted_kappa_assessable"] = cohen_kappa(
                    [x for x, _ in pairs_ok],
                    [y for _, y in pairs_ok],
                    ORDINAL[feature],
                    weighted=True,
                )
                entry["assessable_pairs"] = len(pairs_ok)
            agreement["features"][feature] = entry

    return {
        "experiment": "E613",
        "interpretive_only": True,
        "q_threshold": Q,
        "panels": {
            "rated": len(first),
            "ungradable": len(first) - len(gradable),
            "gradable_by_role": {role: len(codes) for role, codes in by_role.items()},
        },
        "primary": primary,
        "pairwise": pairwise,
        "misses": misses,
        "clusters": {
            "minimum_directional_panels": MIN_CLUSTER_PANELS,
            "eligible_clusters": eligible,
            **clusters,
        },
        "positive_control": {
            "concepts": positive,
            "all_retrieved": all(v["retrieved"] for v in positive.values()),
        },
        "candidate_concepts": candidates if drops is not None else None,
        "second_reader": agreement,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--reader-1", type=Path, required=True)
    parser.add_argument("--reader-2", type=Path)
    parser.add_argument("--contributions-aggregate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roles = read_roles(args.roles)
    reader_1 = read_ratings(args.reader_1, set(roles))
    reader_2 = (
        read_ratings(args.reader_2, {c for c, r in roles.items() if r["second_reader"]})
        if args.reader_2
        else None
    )
    contributions = (
        json.loads(args.contributions_aggregate.read_bytes())
        if args.contributions_aggregate
        else None
    )
    result = analyze(roles, reader_1, reader_2, contributions)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
