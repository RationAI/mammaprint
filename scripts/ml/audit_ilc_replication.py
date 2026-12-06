"""Describe within-donor E99/E100 results under paired aggregation sensitivities."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from preprocessing.slide_statistics import file_digest
from scripts.ml.evaluate_e94_mask_retention import THRESHOLD_SHA, lock
from scripts.ml.evaluate_e99_ilc_masks import (
    DONOR,
    E101_APPROVED_DONOR,
    GROUPS,
    REPLICATION_DONORS,
    REPLICATION_MIN_PAIRS,
    SPACING,
)


TOTAL = "beetle_total_epithelium"
REF = "skrede_tumour"
REGIONS = ("tumor", "cellular_stroma", "acellular_stroma")
FILES = {
    "primary": "fields.csv",
    "boundary_5um": "boundary-5um.csv",
    "boundary_10um": "boundary-10um.csv",
}
TOL = 1e-12
TUMOR_RETENTION_TOLERANCE = 0.05


def finite(row, key):
    value = float(row[key])
    if not np.isfinite(value):
        raise ValueError(f"Invalid finite result {key}")
    return value


def read_fields(path, groups):
    with path.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    rows = {}
    for row in records:
        key = (row["field"], row["arm"])
        if key in rows or row["group"] != groups.get(row["field"]):
            raise ValueError("Duplicate or unmatched paired field result")
        for region in REGIONS:
            area = finite(row, f"{region}_map_area_um2")
            kept = finite(row, f"{region}_retained_area_um2")
            if not 0 <= kept <= area + TOL:
                raise ValueError("Retained physical area exceeds mapped support")
            if area and not np.isclose(
                kept / area,
                finite(row, f"{region}_retained_fraction"),
                rtol=0,
                atol=TOL,
            ):
                raise ValueError("Area and fraction columns disagree")
        rows[key] = row
    if set(rows) != {(field, arm) for field in groups for arm in SPACING}:
        raise ValueError("Every selected field needs the three pinned model arms")
    for field in groups:
        for region in REGIONS:
            # 0.5 and 1 µm model grids independently integrate the same source map.
            areas = [
                finite(rows[field, arm], f"{region}_map_area_um2") for arm in SPACING
            ]
            if np.ptp(areas) > 1e-5:
                raise ValueError("The model arms do not share identical map support")
    return rows


def extent(values):
    finite_values = [value for value in values if value is not None]
    if not finite_values:
        return None
    return [float(min(finite_values)), float(max(finite_values))]


def differences(values):
    array = np.asarray([value for value in values if value is not None])
    return {
        "positive": int(np.count_nonzero(array > TOL)),
        "ties": int(np.count_nonzero(np.abs(array) <= TOL)),
        "negative": int(np.count_nonzero(array < -TOL)),
        "missing": len(values) - len(array),
    }


def retained(rows, ids, arm, region):
    area = np.array([finite(rows[f, arm], f"{region}_map_area_um2") for f in ids])
    hit = np.array([finite(rows[f, arm], f"{region}_retained_area_um2") for f in ids])
    support = area > 0
    return {
        "map_area_um2": float(area.sum()),
        "fields_with_map_area": int(support.sum()),
        "equal_field": float(np.mean(hit[support] / area[support]))
        if support.any()
        else None,
        "mapped_area_pooled": float(hit.sum() / area.sum()) if support.any() else None,
    }


def contrast(rows, ids, region):
    views = {arm: retained(rows, ids, arm, region) for arm in SPACING}
    result = {}
    for agg in ("equal_field", "mapped_area_pooled"):
        a = views[TOTAL][agg]
        b = views[REF][agg]
        result[agg] = a - b if a is not None and b is not None else None
    return views, result


def class_summary(rows, pairs):
    result = {}
    for group in GROUPS:
        ids = [row[group] for row in pairs]
        result[group] = {}
        for region in REGIONS:
            values, diffs = contrast(rows, ids, region)
            loo = [
                contrast(rows, ids[:i] + ids[i + 1 :], region)[1]
                for i in range(len(ids))
            ]
            by_pair = [contrast(rows, [f], region)[1]["equal_field"] for f in ids]
            result[group][region] = {
                "per_arm": values,
                "total_minus_skrede": diffs,
                "leave_one_pair_out": {
                    agg: extent(row[agg] for row in loo) for agg in diffs
                },
                "leave_one_pair_out_missing": {
                    agg: sum(row[agg] is None for row in loo) for agg in diffs
                },
                "field_direction_counts": differences(by_pair),
            }
    return result


def rank_summary(rows, pairs):
    records = {}
    for arm in SPACING:
        rec = {}
        for key in ("footprint_mean_posterior", "footprint_retained_fraction"):
            a, b = [
                np.array([finite(rows[p[g], arm], key) for p in pairs]) for g in GROUPS
            ]
            delta = a - b
            margins = [np.delete(delta, i) for i in range(len(delta))]
            diffs = a[:, None] - b[None, :]
            rec[key] = {
                "mixed_higher_counts": differences(delta),
                "equal_field_mixed_mean": float(a.mean()),
                "equal_field_control_mean": float(b.mean()),
                "paired_median_difference": float(np.median(delta)),
                "leave_one_pair_out_paired_median": extent(
                    np.median(x) for x in margins
                ),
                "leave_one_pair_out_fraction_mixed_higher": extent(
                    np.mean(x > TOL) for x in margins
                ),
                "sample_field_auroc": float(
                    np.mean((diffs > TOL) + 0.5 * (np.abs(diffs) <= TOL))
                ),
            }
        records[arm] = rec
    return records


def criteria(regional, ranking):
    mixed = regional["primary"]["mixed"]
    tumor = list(mixed["tumor"]["total_minus_skrede"].values())
    acellular = list(mixed["acellular_stroma"]["total_minus_skrede"].values())
    a = ranking[TOTAL]["footprint_mean_posterior"]
    b = ranking[REF]["footprint_mean_posterior"]
    return {
        "mixed_mapped_tumor_within_five_points_both_poolings": all(
            x is not None and x >= -TUMOR_RETENTION_TOLERANCE for x in tumor
        ),
        "mixed_acellular_retention_lower_both_poolings": all(
            x is not None and x < -TOL for x in acellular
        ),
        "continuous_rank_direction": a["leave_one_pair_out_paired_median"][0] > TOL
        and a["mixed_higher_counts"]["positive"]
        >= b["mixed_higher_counts"]["positive"],
    }


def audit(args):
    selection = lock(args.selection, args.selection_sha256)
    report = lock(args.results / "report.json", args.report_sha256)
    pairs = selection["pairs"]
    donor = selection["donor"]
    groups = {pair[g]: g for pair in pairs for g in GROUPS}
    if (
        donor not in (DONOR, *REPLICATION_DONORS, E101_APPROVED_DONOR)
        or report["donor"] != donor
        or report["selection_sha256"] != args.selection_sha256
        or not report["threshold_sha256"]
        == selection["threshold_lock_sha256"]
        == THRESHOLD_SHA
        or report["independent_donors"] != 1
        or len(pairs) != report["selected_pairs"]
        or len(pairs) < 5
        or not len(groups) == 2 * len(pairs) == report["fields"]
        or groups != {field["alias"]: field["group"] for field in selection["selected"]}
        or (
            donor == E101_APPROVED_DONOR
            and (
                selection.get("replication_experiment") != "E101"
                or report.get("replication_experiment") != "E101"
                or len(pairs) != REPLICATION_MIN_PAIRS
            )
        )
    ):
        raise ValueError("The run and locked exact-pair cohort disagree")
    source = {
        stage: read_fields(args.results / name, groups) for stage, name in FILES.items()
    }
    regional = {stage: class_summary(table, pairs) for stage, table in source.items()}
    ranking = rank_summary(source["primary"], pairs)
    return {
        "schema_version": 1,
        "donor": donor,
        "replication_experiment": selection.get("replication_experiment"),
        "pairs": len(pairs),
        "threshold_sha256": THRESHOLD_SHA,
        "selection_sha256": args.selection_sha256,
        "source_report_sha256": args.report_sha256,
        "source_fields_sha256": {
            h: file_digest(args.results / name) for h, name in FILES.items()
        },
        "regional": regional,
        "ranking": ranking,
        "descriptive_criteria": criteria(regional, ranking),
        "scope": "one donor, model-assisted map region estimates",
    }


def combine(args):
    first = lock(args.original, args.original_sha256)
    second = lock(args.replication, args.replication_sha256)
    if (
        first["donor"] != DONOR
        or second["donor"] not in (*REPLICATION_DONORS, E101_APPROVED_DONOR)
        or (
            second["donor"] == E101_APPROVED_DONOR
            and (
                second.get("replication_experiment") != "E101"
                or second["pairs"] != REPLICATION_MIN_PAIRS
            )
        )
        or any(
            r["threshold_sha256"] != THRESHOLD_SHA or r["pairs"] < 5
            for r in (first, second)
        )
    ):
        raise ValueError(
            "Expected the locked original donor and one eligible preselected replication donor"
        )
    names = ("mixed", "map_stroma_only")
    comparison = {}
    for group in names:
        comparison[group] = {}
        for region in REGIONS:
            masks = [
                r["regional"]["primary"][group][region]["total_minus_skrede"]
                for r in (first, second)
            ]
            comparison[group][region] = {
                key: {
                    "by_donor": {
                        r["donor"]: value[key]
                        for r, value in zip((first, second), masks, strict=True)
                    },
                    "equal_donor_mean": float(np.mean([m[key] for m in masks]))
                    if all(m[key] is not None for m in masks)
                    else None,
                }
                for key in ("equal_field", "mapped_area_pooled")
            }
    return {
        "schema_version": 1,
        "threshold_sha256": THRESHOLD_SHA,
        "independent_donors": 2,
        "criteria_met_by_both": {
            k: all(x["descriptive_criteria"][k] for x in (first, second))
            for k in first["descriptive_criteria"]
        },
        "mixed_pairs_higher_by_donor_and_arm": {
            r["donor"]: {
                arm: row["footprint_mean_posterior"]["mixed_higher_counts"]
                for arm, row in r["ranking"].items()
            }
            for r in (first, second)
        },
        "comparison": comparison,
        "scope": "descriptive equal-donor contrasts",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("audit")
    both = commands.add_parser("combine")
    for key in ("selection", "results"):
        single.add_argument(f"--{key}", type=Path, required=True)
    for key in ("selection", "report"):
        single.add_argument(f"--{key}-sha256", required=True)
    for key in ("original", "replication"):
        both.add_argument(f"--{key}", type=Path, required=True)
        both.add_argument(f"--{key}-sha256", required=True)
    for command in (single, both):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = (audit if args.command == "audit" else combine)(args)
    with args.output.open("x") as output:
        json.dump(payload, output, indent=2)
        output.write("\n")
