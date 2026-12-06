"""Measure fixed whole-tile gate resolution on the original registered ILC fields."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.ml.audit_e103_ilc_mask_calibration import load_donor
from scripts.ml.audit_e302_ilc_joint_gate import (
    ARMS,
    CELL_AREA,
    DONORS,
    JOINT,
    LABELS,
    SIDE,
    TARGETS,
    check,
    read,
    score_fields,
    write,
)
from scripts.ml.audit_e302_ilc_joint_gate import (
    LOCK_SHA as E302_SHA,
)
from scripts.ml.evaluate_e99_ilc_masks import FOOTPRINT, integrated_classes


LOCK_SHA = "de4d36b79dea24929fce19d689e4f6fd05771518830fba0d8bfd3858a35dfc61"
TILE_UM = 217.5
TOL = 1e-10
POLICIES = (*ARMS, *JOINT)


def fractional_class_areas(labels, xy_lo, xy_hi, low_um, high_um):
    low = xy_lo + (xy_hi - xy_lo) * (low_um / FOOTPRINT)
    high = xy_lo + (xy_hi - xy_lo) * (high_um / FOOTPRINT)
    xs = np.asarray([low[0], high[0]])
    ys = np.asarray([low[1], high[1]])
    x0 = np.arange(labels.shape[1])
    y0 = np.arange(labels.shape[0])
    x = np.maximum(0, np.minimum(xs[1], x0 + 1) - np.maximum(xs[0], x0))
    y = np.maximum(0, np.minimum(ys[1], y0 + 1) - np.maximum(ys[0], y0))
    area = np.outer(y / y.sum(), x / x.sum()) * TILE_UM**2
    from scripts.ml.evaluate_e99_ilc_masks import LABELS as CODES

    result = integrated_classes(labels, low, high, 1)
    direct = {label: float(area[labels == CODES[label]].sum()) for label in LABELS}
    check(
        all(abs(result[k].item() * TILE_UM**2 - v) < 1e-6 for k, v in direct.items()),
        "Original categorical map area does not independently replay",
    )
    return direct


def tile_rows(groups, baseline, pixel_cutoffs=None):
    outputs = {}
    low_um = (FOOTPRINT - TILE_UM) / 2
    high_um = low_um + TILE_UM
    step = FOOTPRINT / SIDE
    edges = np.arange(SIDE) * step
    axis = (
        np.maximum(0, np.minimum(edges + step, high_um) - np.maximum(edges, low_um))
        / step
    )
    footprint_weight = np.outer(axis, axis).ravel()
    total = float(footprint_weight.sum())
    check(total * CELL_AREA == TILE_UM**2, "Wrong footprint on the posterior grid")
    scales = {}
    for arm in ARMS:
        rules = baseline["model_cutoffs"][arm]["targets"]
        start = rules["0.99"]["cutoff"]
        scales[arm] = (start, rules["0.95"]["cutoff"] - start)
    old_rules = (
        None
        if pixel_cutoffs is None
        else {
            **{arm: baseline["model_cutoffs"][arm]["targets"] for arm in ARMS},
            **pixel_cutoffs["policies"],
        }
    )
    for group, fields in groups.items():
        dest = []
        scored = score_fields(fields, baseline, include_secondary=False)
        for (_, region_lo, region_hi, rasters), (scores, _, _) in zip(
            fields, scored, strict=True
        ):
            labels = rasters[0]
            direct = fractional_class_areas(
                labels, region_lo, region_hi, low_um, high_um
            )
            averaged = {
                arm: float(np.dot(scores[arm], footprint_weight) / total)
                for arm in ARMS
            }
            scaled = [(averaged[arm] - scales[arm][0]) / scales[arm][1] for arm in ARMS]
            averaged.update({key: float(fn(*scaled)) for key, fn in JOINT.items()})
            if old_rules is None:
                dest.append({"scores": averaged, "areas": direct})
                continue
            # Every full cell uses the exact registered area. Recompute the border
            # cells after clipping, because a fractional cell can straddle labels.
            clipped = clipped_class_areas(labels, region_lo, region_hi, low_um, high_um)
            check(
                all(abs(clipped[k].sum() - v) < 1e-6 for k, v in direct.items()),
                "Clipped per-cell area does not equal direct footprint",
            )
            old = {}
            for policy, thresholds in old_rules.items():
                values = scores[policy]
                old[policy] = {}
                for target, rule in thresholds.items():
                    keep = values > rule["cutoff"]
                    tie = values == rule["cutoff"]
                    old[policy][target] = {
                        k: float(v[keep].sum() + rule["tie_fraction"] * v[tie].sum())
                        for k, v in clipped.items()
                    }
            dest.append({"scores": averaged, "areas": direct, "pixel": old})
        outputs[group] = dest
    return outputs


def clipped_class_areas(labels, region_lo, region_hi, low_um, high_um):
    from scripts.ml.evaluate_e99_ilc_masks import LABELS as CODES
    from scripts.ml.evaluate_e99_ilc_masks import point_integral

    step = FOOTPRINT / SIDE
    physical = np.arange(SIDE + 1) * step
    clipped = physical.clip(low_um, high_um) / FOOTPRINT
    x, y = (region_lo + clipped[:, None] * (region_hi - region_lo)).T
    # Match the label-raster-to-µm scale used by the registered field reader.
    map_cell_area = FOOTPRINT**2 / float(np.prod(region_hi - region_lo))
    result = {}
    live = (np.diff(y)[:, None] > 0) & (np.diff(x)[None, :] > 0)
    for label in LABELS:
        integral = point_integral(labels == CODES[label])
        corners = integral(x[None, :], y[:, None])
        area = np.diff(np.diff(corners, axis=0), axis=1) * map_cell_area
        result[label] = np.where(live, area.clip(0), 0).ravel()
    return result


def cutoff_options(matrix, classes_normalized, donor_ids, policy):
    values = np.asarray([row["scores"][policy] for row in matrix])
    inputs = []
    before = 0.0
    retained = 0
    for cutoff in np.unique(values)[::-1]:
        tie = values == cutoff
        selected = values >= cutoff
        if not tie.any():
            continue
        after = float(classes_normalized[selected].sum())
        retained += int(tie.sum())
        inputs.append(
            {
                "cutoff_inclusive": float(cutoff),
                "source_retention_before": before,
                "source_retention_after": after,
                "retained_source_mixed_tiles": retained,
                "tied_source_mixed_tiles": int(tie.sum()),
                "tied_positive_tumor_tiles": int(
                    np.count_nonzero(tie & (classes_normalized > 0))
                ),
                "source_retention_by_donor": [
                    float(2 * classes_normalized[selected & (donor_ids == i)].sum())
                    for i in range(len(DONORS))
                ],
            }
        )
        before = after
    return inputs


def calibrate(args, protocol, baseline):
    source = read(args.sources, protocol["source_input_manifest_sha256"])
    check(set(source) == set(DONORS), "Expected only original source donors")
    tile_sets = []
    support = []
    for donor in DONORS:
        groups, receipt = load_donor(donor, source[donor])
        check(receipt == baseline["source_receipts"][donor], "A source lineage changed")
        rows = tile_rows({"mixed": groups["mixed"]}, baseline)
        area = np.asarray([r["areas"]["tumor"] for r in rows["mixed"]])
        check(area.sum() > 0, "Source has no mapped tumor support")
        normalized = area / (2 * area.sum())
        support.append(
            {
                "public_donor": donor,
                "source_mixed_tiles": len(area),
                "source_mixed_tiles_with_mapped_tumor": int(np.count_nonzero(area)),
                "tumor_area_um2": float(area.sum()),
                "smallest_nonzero_contribution_to_equal_donor_retention": float(
                    normalized[normalized > 0].min()
                ),
            }
        )
        tile_sets.append((rows["mixed"], normalized))
    matrix = [r for source_rows, _ in tile_sets for r in source_rows]
    mass = np.concatenate([w for _, w in tile_sets])
    donor_ids = np.concatenate(
        [np.full(len(weights), i) for i, (_, weights) in enumerate(tile_sets)]
    )
    points = {}
    all_options = {}
    for policy in POLICIES:
        options = cutoff_options(matrix, mass, donor_ids, policy)
        choices = {
            str(target): next(
                option
                for option in options
                if option["source_retention_after"] >= target - TOL
            )
            for target in TARGETS
        }
        points[policy] = choices
        all_options[policy] = options
    common = [
        option["source_retention_after"]
        for option in all_options[ARMS[0]]
        if all(
            any(
                abs(other["source_retention_after"] - option["source_retention_after"])
                <= TOL
                for other in all_options[policy]
            )
            for policy in POLICIES[1:]
        )
    ]
    nonzero = mass[mass > 0]
    write(
        args.output,
        {
            "experiment": "E306",
            "protocol_sha256": LOCK_SHA,
            "held_reads": 0,
            "sources": support,
            "operating_points": points,
            "source_attainable_states": all_options,
            "common_positive_attainable_retention_fractions": common,
            "source_positive_tile_contribution_range": [
                float(nonzero.min()),
                float(nonzero.max()),
            ],
            "score_tolerance_for_attainment": TOL,
        },
    )


def assess(args, protocol, baseline, pixel_rules):
    cutoffs = read(args.calibration, args.calibration_sha256)
    check(
        cutoffs["protocol_sha256"] == LOCK_SHA and cutoffs["held_reads"] == 0,
        "The source-only whole-tile seal changed",
    )
    held = protocol["held_source_receipts"]
    inputs = {
        "annotation": str(args.annotation),
        "selection": str(args.selection),
        "selection_sha256": held["selection_sha256"],
        "predictions": str(args.predictions),
        "predictions_sha256": held["prediction_manifest_sha256"],
    }
    groups, receipt = load_donor(protocol["held"], inputs)
    check(receipt == held, "The original held geometry and posterior pins changed")
    summaries = {}
    for group, rows in tile_rows(groups, baseline, pixel_rules).items():
        totals = {label: sum(row["areas"][label] for row in rows) for label in LABELS}
        ratings = {}
        keep_patterns = {str(target): {} for target in TARGETS}
        for policy in POLICIES:
            ratings[policy] = {}
            for target in TARGETS:
                rule = cutoffs["operating_points"][policy][str(target)]
                selected = [
                    r for r in rows if r["scores"][policy] >= rule["cutoff_inclusive"]
                ]
                keep_patterns[str(target)][policy] = tuple(
                    r["scores"][policy] >= rule["cutoff_inclusive"] for r in rows
                )
                retained = {
                    label: sum(r["areas"][label] for r in selected) for label in LABELS
                }
                ratings[policy][str(target)] = {
                    "retained_whole_tiles": len(selected),
                    "retained_whole_tile_area_um2": len(selected) * TILE_UM**2,
                    "held_tiles_at_exact_cutoff": sum(
                        r["scores"][policy] == rule["cutoff_inclusive"] for r in rows
                    ),
                    "whole_tile_retained_area_um2": retained,
                    "whole_tile_retained_fraction": {
                        label: value / totals[label] if totals[label] > 1e-8 else None
                        for label, value in retained.items()
                    },
                    "pixel_retained_fraction_same_footprint": {
                        label: sum(r["pixel"][policy][str(target)][label] for r in rows)
                        / totals[label]
                        if totals[label] > 1e-8
                        else None
                        for label in LABELS
                    },
                }
        mapped = [r["areas"]["tumor"] for r in rows if r["areas"]["tumor"] > 1e-8]
        membership_groups = {}
        for target, patterns in keep_patterns.items():
            groups_by_pattern = {}
            for policy, pattern in patterns.items():
                groups_by_pattern.setdefault(pattern, []).append(policy)
            membership_groups[target] = list(groups_by_pattern.values())
        summaries[group] = {
            "fixed_tiles": len(rows),
            "tiles_with_mapped_tumor": len(mapped),
            "mapped_area_um2": totals,
            "minimum_positive_tumor_area_um2_per_tile": min(mapped) if mapped else None,
            "policies_with_identical_held_membership": membership_groups,
            "operating_points": ratings,
        }
    write(
        args.output,
        {
            "experiment": "E306",
            "protocol_sha256": LOCK_SHA,
            "cutoff_seal_sha256": args.calibration_sha256,
            "held_donor": protocol["held"],
            "footprint_um": TILE_UM,
            "results": summaries,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("calibrate", "assess"), required=True)
    for name in (
        "lock",
        "e302-lock",
        "baseline",
        "pixel-cutoffs",
        "sources",
        "calibration",
        "annotation",
        "selection",
        "predictions",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--calibration-sha256")
    args = parser.parse_args()
    task = read(args.lock, LOCK_SHA)
    check(
        task["inputs"]["geometry_and_source_lineage_protocol_e302_sha256"] == E302_SHA,
        "Incorrect reference protocol",
    )
    protocol = read(args.e302_lock, E302_SHA)
    baseline = read(args.baseline, protocol["baseline_e106_cutoff_lock_sha256"])
    if args.stage == "calibrate":
        calibrate(args, protocol, baseline)
    else:
        pixel_rules = read(
            args.pixel_cutoffs, task["inputs"]["e302_pixel_joint_cutoffs_sha256"]
        )
        assess(args, protocol, baseline, pixel_rules)


if __name__ == "__main__":
    main()
