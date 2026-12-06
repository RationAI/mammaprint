"""Replay equal-source-dose BEETLE grid policies on the fixed Serra fields."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from scripts.ml.audit_e103_ilc_mask_calibration import calibrated_cutoff, load_donor
from scripts.ml.audit_e302_ilc_joint_gate import (
    CELL_AREA,
    DONORS,
    LABELS,
    SIDE,
    TARGETS,
    check,
    read,
    write,
)
from scripts.ml.audit_e306_serra_l2_tiles import TILE_UM, fractional_class_areas
from scripts.ml.evaluate_e99_ilc_masks import FOOTPRINT, integrated_classes


LOCK_SHA = "56a1d337928309e0f10f5984c85a29de8980f640dcd42d7527ddf3a72a266c27"
CHANNEL = "beetle_total_epithelium"
GRIDS = (1, 2, 4)
LOW = (FOOTPRINT - TILE_UM) / 2
HIGH = LOW + TILE_UM
EPS = 1e-8


def score_integration_weights():
    spacing = FOOTPRINT / SIDE
    edges = np.arange(SIDE) * spacing
    grids = {}
    for grid in GRIDS:
        cuts = np.linspace(LOW, HIGH, grid + 1)
        axes = (
            np.maximum(
                0,
                np.minimum(edges + spacing, cuts[1:, None])
                - np.maximum(edges, cuts[:-1, None]),
            )
            / spacing
        )
        weights = [np.outer(y, x).ravel() for y in axes for x in axes]
        check(
            all(
                weight.sum() * CELL_AREA == (TILE_UM / grid) ** 2 for weight in weights
            ),
            "Unequal posterior cell support",
        )
        grids[grid] = weights
    return grids


def freeze_scores(spec, weights):
    """Calculate all prespecified scores using only posterior bytes and the field roster."""
    selection = read(Path(spec["selection"]), spec["selection_sha256"])
    prediction_path = Path(spec["predictions"])
    prediction = read(prediction_path, spec["predictions_sha256"])
    entries = {row["alias"]: row for row in prediction["fields"]}
    check(
        len(entries) == len(selection["selected"]) == 10
        and prediction["geometry_lock_sha256"] == spec["selection_sha256"],
        "Score roster or geometry changed",
    )
    result = {"mixed": [], "map_stroma_only": []}
    digest = hashlib.sha256()
    for field in selection["selected"]:
        entry = entries[field["alias"]]
        relative = Path(entry["posterior_file"])
        check(
            relative.name == str(relative), "Posterior path escapes its sealed folder"
        )
        path = prediction_path.parent / relative
        check(
            hashlib.sha256(path.read_bytes()).hexdigest() == entry["posterior_sha256"],
            "Sealed BEETLE posterior bytes changed",
        )
        with np.load(path, allow_pickle=False) as arrays:
            score = arrays[CHANNEL]
        check(
            score.shape == (SIDE, SIDE)
            and score.dtype == np.float32
            and np.all(np.isfinite(score) & (score >= 0) & (score <= 1)),
            "Raw BEETLE posterior has invalid geometry or scores",
        )
        values = {
            grid: np.array([np.dot(score.ravel(), w) / w.sum() for w in grid_weights])
            for grid, grid_weights in weights.items()
        }
        for vector in values.values():
            check(
                abs(vector.mean() - values[1][0]) < 1e-12,
                "Posterior averages did not coarsen",
            )
            digest.update(vector.astype("<f8").tobytes())
        result[field["group"]].append((path, values))
    return result, digest.hexdigest()


def label_rows(donor, spec, frozen, expected_receipt):
    groups, receipt = load_donor(donor, spec)
    check(receipt == expected_receipt, "Registered annotation/score lineage changed")
    result = {}
    for group, fields in groups.items():
        check(
            len(fields) == len(frozen[group]) == 5, "The original field count changed"
        )
        dest = []
        for (path, start, end, rasters), (scored_path, scores) in zip(
            fields, frozen[group], strict=True
        ):
            check(path == scored_path, "Scored and mapped field order differ")
            labels = rasters[0]
            xy_low = start + (end - start) * (LOW / FOOTPRINT)
            xy_high = start + (end - start) * (HIGH / FOOTPRINT)
            original = fractional_class_areas(labels, start, end, LOW, HIGH)
            areas = {}
            for grid in GRIDS:
                fractions = integrated_classes(labels, xy_low, xy_high, grid)
                areas[grid] = {
                    label: cell.ravel() * (TILE_UM / grid) ** 2
                    for label, cell in fractions.items()
                }
                check(
                    all(
                        abs(cell.sum() - original[label]) < 1e-6
                        for label, cell in areas[grid].items()
                    ),
                    "Partitioned mapped class area does not sum to E306",
                )
            dest.append((scores, areas))
        result[group] = dest
    return result


def source_arrays(rows, grid):
    scores = np.concatenate([score[grid] for score, _ in rows])
    mass = np.concatenate([area[grid]["tumor"] for _, area in rows])
    check(mass.sum() > EPS, "A source donor has no mapped tumor")
    return scores, mass / mass.sum()


def rules_for(donor_arrays, hard_options):
    scores = np.concatenate([pair[0] for pair in donor_arrays])
    mass = np.concatenate([pair[1] / len(donor_arrays) for pair in donor_arrays])
    unique, inverse = np.unique(scores, return_inverse=True)
    by_score = np.bincount(inverse, weights=mass, minlength=len(unique))
    if hard_options is not None:
        check(
            np.array_equal(unique[::-1], [x["cutoff_inclusive"] for x in hard_options]),
            "One-cell score ordering differs from E306",
        )
        for score, option in zip(unique[::-1], hard_options, strict=True):
            donor_inclusive = [m[s >= score].sum() for s, m in donor_arrays]
            check(
                np.allclose(
                    donor_inclusive,
                    option["source_retention_by_donor"],
                    atol=1e-10,
                    rtol=0,
                ),
                "One-cell source mass steps differ from E306",
            )
    rules = {}
    for target in TARGETS:
        cutoff, tie_weight = calibrated_cutoff(unique, by_score, target)
        tied = scores == cutoff
        before = float(mass[scores > cutoff].sum())
        tie_mass = float(mass[tied].sum())
        achieved = before + tie_weight * tie_mass
        check(
            abs(achieved - target) < 1e-10,
            "Fractional tie did not match expected source dose",
        )
        rules[str(target)] = {
            "cutoff": cutoff,
            "tie_weight": tie_weight,
            "tied_source_cells": int(tied.sum()),
            "tied_source_tumor_positive_cells": int((tied & (mass > 0)).sum()),
            "source_strict_retention": before,
            "source_inclusive_retention": before + tie_mass,
            "source_achieved_retention": achieved,
            "source_retention_by_donor": {
                donor: float(m[s > cutoff].sum() + tie_weight * m[s == cutoff].sum())
                for donor, (s, m) in zip(DONORS, donor_arrays, strict=True)
            },
        }
    return rules


def calibrate(args, protocol, baseline, e306):
    inputs = read(args.sources, protocol["source_input_manifest_sha256"])
    check(
        set(inputs) == set(DONORS), "Calibration admits only the sealed source donors"
    )
    weights = score_integration_weights()
    scores = {donor: freeze_scores(inputs[donor], weights) for donor in DONORS}
    source = {
        donor: label_rows(
            donor, inputs[donor], scores[donor][0], baseline["source_receipts"][donor]
        )["mixed"]
        for donor in DONORS
    }
    rules = {}
    for grid in GRIDS:
        hard = e306["source_attainable_states"][CHANNEL] if grid == 1 else None
        rules[str(grid)] = rules_for(
            [source_arrays(source[donor], grid) for donor in DONORS], hard
        )
    write(
        args.output,
        {
            "experiment": "E317",
            "held_reads": 0,
            "source_grid_rules": rules,
            "source_score_seals": {donor: x[1] for donor, x in scores.items()},
        },
    )


def weighted_classes(rows, grid, weights):
    totals = {
        label: np.array([area[grid][label].sum() for _, area in rows])
        for label in LABELS
    }
    retained = {
        label: np.array(
            [
                np.dot(area[grid][label], w)
                for (_, area), w in zip(rows, weights, strict=True)
            ]
        )
        for label in LABELS
    }
    positive = totals["tumor"] > EPS
    return {
        "expected_class_fractions": {
            label: float(v.sum() / totals[label].sum())
            if totals[label].sum() > EPS
            else None
            for label, v in retained.items()
        },
        "expected_mapped_area_um2": {
            label: float(v.sum()) for label, v in retained.items()
        },
        "minimum_positive_field_tumor_retention": (
            float((retained["tumor"][positive] / totals["tumor"][positive]).min())
            if positive.any()
            else None
        ),
        "tumor_positive_fields": int(positive.sum()),
    }


def assess(args, protocol, e306, held_e306):
    source = read(args.calibration, args.calibration_sha256)
    check(
        source["experiment"] == "E317" and source["held_reads"] == 0,
        "The source-only score seal changed",
    )
    pins = protocol["held_source_receipts"]
    spec = {
        "annotation": str(args.annotation),
        "selection": str(args.selection),
        "selection_sha256": pins["selection_sha256"],
        "predictions": str(args.predictions),
        "predictions_sha256": pins["prediction_manifest_sha256"],
    }
    frozen, score_sha = freeze_scores(spec, score_integration_weights())
    results = {}
    for group, rows in label_rows(protocol["held"], spec, frozen, pins).items():
        comparator = e306["operating_points"][CHANNEL]["0.99"]["cutoff_inclusive"]
        hard = weighted_classes(rows, 1, [score[1] >= comparator for score, _ in rows])
        original = held_e306["results"][group]["operating_points"][CHANNEL]["0.99"]
        check(
            all(
                abs(v - original["whole_tile_retained_area_um2"][label]) < 1e-6
                for label, v in hard["expected_mapped_area_um2"].items()
            ),
            "One-cell held inclusive comparison differs from E306",
        )
        outcome = {"e306_inclusive_beetle_reference": hard}
        for target in TARGETS:
            key = str(target)
            fitted = {}
            for grid in GRIDS:
                cut = source["source_grid_rules"][str(grid)][key]
                c, f = cut["cutoff"], cut["tie_weight"]
                weights = [
                    np.where(score[grid] > c, 1.0, np.where(score[grid] == c, f, 0.0))
                    for score, _ in rows
                ]
                fitted[str(grid)] = {
                    **weighted_classes(rows, grid, weights),
                    "held_cells_tied": sum(
                        int((score[grid] == c).sum()) for score, _ in rows
                    ),
                }
            fitted["uniform"] = weighted_classes(
                rows, 1, [np.full(1, target)] * len(rows)
            )
            outcome[key] = fitted
        results[group] = outcome
    write(
        args.output,
        {
            "experiment": "E317",
            "held_donor": protocol["held"],
            "calibration_sha256": args.calibration_sha256,
            "held_score_seal": score_sha,
            "source": source,
            "held": results,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("calibrate", "assess"), required=True)
    for name in (
        "lock",
        "e302-lock",
        "baseline",
        "sources",
        "e306-source",
        "e306-held",
        "calibration",
        "annotation",
        "selection",
        "predictions",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--calibration-sha256")
    args = parser.parse_args()
    lock = read(args.lock, LOCK_SHA)
    pins = lock["inputs"]
    protocol = read(args.e302_lock, pins["e302_protocol_sha256"])
    hard = read(args.e306_source, pins["e306_source_sha256"])
    if args.stage == "calibrate":
        baseline = read(args.baseline, protocol["baseline_e106_cutoff_lock_sha256"])
        calibrate(args, protocol, baseline, hard)
    else:
        assess(args, protocol, hard, read(args.e306_held, pins["e306_held_sha256"]))


if __name__ == "__main__":
    main()
