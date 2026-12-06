"""Audit format overlap within the frozen strong-index OOF year and side strata."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np


CROSSWALK_SHA = "1a15064e81242d81d979ba2c5cb08ad41e1d3f1e42ab9bdff75886c596b1f912"
PREDICTIONS_SHA = "38d7761bea4da656d22ee29a2263fa4d214dffc47ec23b4ca231672762abaa84"
ANALYSIS_LOCK_SHA = "976a87e401f7d5819dec0822603ded42971933275b633812c0f1c6949e238059"
ARMS = ("calibrated_l2", "l2_plus_l1_plus_l4", "conditional_l2_l1_l4")
FORMATS = ("MRXS", "TIFF")
SIDES = ("Recorded positive", "Recorded negative")
YEARS = (2023, 2024, 2025, 2026)


@dataclass(frozen=True)
class Slide:
    family: str
    side: str
    year: int
    format: str
    wrong: bool
    unanimous: bool

    @property
    def stratum(self):
        return self.side, self.year


def sealed(path, sha):
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Sealed {path.suffix} checksum mismatch")


def cohort(crosswalk, predictions):
    sealed(crosswalk, CROSSWALK_SHA)
    sealed(predictions, PREDICTIONS_SHA)
    with crosswalk.open(newline="") as stream:
        cached = list(csv.DictReader(stream))
    acquisition = {
        row["slide_id"]: (int(row["fold"]), int(row["record_year"]), row["format"])
        for row in cached
    }
    with np.load(predictions, allow_pickle=False) as archive:
        slides = archive["slides"]
        targets = archive["labels"]
        folds = archive["folds"]
        families = archive["families"]
        wrong = np.stack(
            [(archive[arm] >= 0) != (targets >= 0) for arm in ARMS], axis=1
        )
    if (
        len(cached) != 1428
        or len(acquisition) != 1428
        or set(slides) != acquisition.keys()
    ):
        raise ValueError("Frozen grouped OOF roster mismatch")
    rows = []
    for i, slide in enumerate(slides):
        fold, year, fmt = acquisition[slide]
        if folds[i] != fold or int(families[i].split("/")[0]) != year:
            raise ValueError("Protected link fold or assay year disagrees")
        if abs(targets[i]) < 0.30:
            continue
        if fmt not in FORMATS or year not in YEARS:
            raise ValueError("Unknown format or year in frozen strong cohort")
        side = SIDES[0] if targets[i] >= 0 else SIDES[1]
        rows.append(
            Slide(
                families[i],
                side,
                year,
                fmt,
                bool(wrong[i, 0]),
                bool(wrong[i].all() or not wrong[i].any()),
            )
        )
    expected = {
        (SIDES[0], True): 16,
        (SIDES[0], False): 171,
        (SIDES[1], True): 23,
        (SIDES[1], False): 223,
    }
    if Counter((s.side, s.wrong) for s in rows) != expected:
        raise ValueError("E141 primary counts changed")
    if Counter(s.wrong for s in rows if s.unanimous) != {True: 37, False: 392}:
        raise ValueError("E141 strict counts changed")
    return rows


def cell(rows):
    errors_per_family = Counter(row.family for row in rows if row.wrong)
    return {
        "slides": len(rows),
        "wrong": sum(errors_per_family.values()),
        "families": len({row.family for row in rows}),
        "wrong_families": len(errors_per_family),
        "correct_families": len({row.family for row in rows if not row.wrong}),
        "max_wrong_slides_in_one_family": max(errors_per_family.values(), default=0),
    }


def mixed_families(rows):
    by_family = defaultdict(set)
    for row in rows:
        by_family[row.family].add(row.format)
    return sum(len(formats) == 2 for formats in by_family.values())


def pooled_difference(cells):
    mrxs, tiff = (cells[fmt] for fmt in FORMATS)
    return 100 * (mrxs["wrong"] / mrxs["slides"] - tiff["wrong"] / tiff["slides"])


def differences(rows, weights):
    rates = dict.fromkeys(FORMATS, 0.0)
    for stratum, weight in weights.items():
        subset = [row for row in rows if row.stratum == stratum]
        for fmt in FORMATS:
            selected = [row for row in subset if row.format == fmt]
            if not selected:
                return None
            rates[fmt] += weight * sum(row.wrong for row in selected) / len(selected)
    return {
        "mrxs_rate": rates["MRXS"],
        "tiff_rate": rates["TIFF"],
        "mrxs_minus_tiff_percentage_points": 100 * (rates["MRXS"] - rates["TIFF"]),
    }


def profile(rows, strata, weights):
    table = []
    support = [row for row in rows if row.stratum in weights]
    for side, year in strata:
        group = [row for row in rows if row.stratum == (side, year)]
        table.append(
            {
                "side": side,
                "year": year,
                "formats": {
                    fmt: cell([r for r in group if r.format == fmt]) for fmt in FORMATS
                },
                "mixed_format_families": mixed_families(group),
            }
        )
    estimates = differences(support, weights)
    deletions = [
        differences([row for row in support if row.family != family], weights)
        for family in sorted({row.family for row in support})
    ]
    tested = [
        value["mrxs_minus_tiff_percentage_points"]
        for value in deletions
        if value is not None
    ]
    arm_data = {
        fmt: cell([row for row in rows if row.format == fmt]) for fmt in FORMATS
    }
    pooled = {
        fmt: cell([row for row in support if row.format == fmt]) for fmt in FORMATS
    }
    return {
        "slides": len(rows),
        "families": len({row.family for row in rows}),
        "strata": table,
        "marginal_format_cells": arm_data,
        "common_support_format_cells": pooled,
        "mixed_format_families_full": mixed_families(rows),
        "mixed_format_families_common_support": mixed_families(support),
        "common_support_rows": len(support),
        "common_support_families": len({row.family for row in support}),
        "common_support_wrong": sum(row.wrong for row in support),
        "side_year_fixed_weight_contrast": estimates,
        "leave_one_family_fixed_weight_minmax_pp": [min(tested), max(tested)],
        "leave_one_family_undefined_count": len(deletions) - len(tested),
    }


def run(args):
    rows = cohort(args.crosswalk, args.predictions)
    strata = tuple(product(SIDES, YEARS))
    overlap = {
        key: sum(r.stratum == key for r in rows)
        for key in strata
        if {r.format for r in rows if r.stratum == key} == set(FORMATS)
    }
    weights = {key: n / sum(overlap.values()) for key, n in overlap.items()}
    result = {
        "experiment_id": "E312",
        "recorded_index_abs_threshold": 0.30,
        "positive_includes_zero": True,
        "strict_arm_disagreements_excluded": sum(not row.unanimous for row in rows),
        "inputs_sha256": {
            "protected_crosswalk": CROSSWALK_SHA,
            "grouped_oof_npz": PREDICTIONS_SHA,
        },
        "common_support_weights_primary_pool": [
            {"side": side, "year": year, "weight": weight}
            for (side, year), weight in weights.items()
        ],
        "primary": profile(rows, strata, weights),
        "strict": profile([row for row in rows if row.unanimous], strata, weights),
    }
    result["analysis_lock_sha256"] = ANALYSIS_LOCK_SHA
    result["worker_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["inference_ready"] = all(
        cell["wrong_families"] >= 5 and cell["correct_families"] >= 10
        for arm in ("primary", "strict")
        for row in result[arm]["strata"]
        if (row["side"], row["year"]) in weights
        for cell in row["formats"].values()
    )
    result["formal_uncertainty_not_estimated"] = (
        "Each compared stratum-format cell requires at least five distinct wrong-sign "
        "families. Both primary TIFF overlap cells had one each; strict had zero and one."
    )
    for arm in ("primary", "strict"):
        summary = result[arm]
        summary["marginal_format_risk_difference_percentage_points"] = (
            pooled_difference(summary["marginal_format_cells"])
        )
        summary["outside_common_support_rows"] = (
            summary["slides"] - summary["common_support_rows"]
        )
        summary["common_support_unweighted_risk_difference_percentage_points"] = (
            pooled_difference(summary["common_support_format_cells"])
        )
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("crosswalk", "predictions", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    run(cli.parse_args())
