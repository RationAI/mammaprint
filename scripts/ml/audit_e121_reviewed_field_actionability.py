"""Replay hard removal from frozen E110 regions on archived L2 CM5 tile scores."""

from __future__ import annotations

import argparse
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.ml import audit_e113_exact_mask_pairs as geometry
from scripts.ml.audit_l2_spatial_evidence_locality import (
    STRIDE,
    TILE_EXTENT,
    field_geometry,
)


LOCK_SHA = "8b53f64b532c080a42cf5e9e5fb05f42a46ef9da74fcab480320489a63bc4347"
RULES = ("frozen_four", "any_overlap")
TOL = 1e-12
AREA_ZERO = 1e-10
PRIORITIES = ("largest_tumor_stroma_swap", "ambiguous_stroma_shift")


def load_score_bag(spec, public):
    raw = geometry.checked(Path(spec["bag_path"]), spec["bag_sha256"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        xy, score = data["tile_xy"], data["centered_evidence"]
        baseline = float(data["baseline_score"])
    if (
        xy.shape != (len(score), 2)
        or score.ndim != 1
        or xy.dtype.kind not in "ui"
        or not np.isfinite(score).all()
        or len(score) != public["bag_tiles"]
        or abs(float(score.mean())) > 1e-10
        or not math.isclose(baseline, public["baseline"], abs_tol=TOL, rel_tol=0)
        or len(np.unique(xy, axis=0)) != len(xy)
        or ((xy - xy.min(axis=0)) % STRIDE).any()
    ):
        raise ValueError(
            "The archived L2 CM5 bag does not reproduce E93 score identity"
        )
    return xy, score, baseline


def intersect_area(lower_a, upper_a, lower_b, upper_b):
    return np.maximum(
        0, np.minimum(upper_a, upper_b) - np.maximum(lower_a, lower_b)
    ).prod(axis=-1)


def row_membership(target, old, xy, scores, parent):
    native_box = np.asarray(target["native_l0_box_xyxy"], dtype=float).reshape(2, 2)
    l2_ratio = np.asarray(old["l2_mpp"]) / np.asarray(target["native_mpp_xy"])
    lo, hi = native_box / l2_ratio
    keys = [tuple(x) for x in target["l2_tile_starts_xy"]]
    base = np.min(keys, axis=0)
    x, y = (int(value) for value in base)
    expected = {(x, y), (x + STRIDE, y), (x, y + STRIDE), (x + STRIDE, y + STRIDE)}
    if (
        len(keys) != 4
        or set(keys) != expected
        or not np.isfinite(l2_ratio).all()
        or (l2_ratio <= 0).any()
    ):
        raise ValueError("The fixed four-tile lattice support differs")
    row_by_key = {tuple(row): i for i, row in enumerate(xy)}
    selected = np.array([row_by_key[key] for key in keys], dtype=int)
    if not parent[selected].all() or not math.isclose(
        float(scores[selected].mean()),
        target["mean_centered_evidence"],
        abs_tol=TOL,
        rel_tol=0,
    ):
        raise ValueError(
            "Crop model evidence differs from its fixed E110 contributor rows"
        )
    touched_areas = intersect_area(xy, xy + TILE_EXTENT, lo, hi)
    touched = np.flatnonzero(touched_areas > AREA_ZERO)
    nominal_end = base + STRIDE + TILE_EXTENT
    overlap = float(intersect_area(base, nominal_end, lo, hi))
    # The four overlapping original tiles exactly cover the nominal square union.
    if not set(selected) <= set(touched):
        raise ValueError(
            "Frozen contributor support does not intersect the native crop"
        )
    return {
        "frozen_four": selected,
        "any_overlap": touched,
        "extra_touch_rows_below_one_percent_tile_area": int(
            sum(
                AREA_ZERO < touched_areas[i] < 0.01 * TILE_EXTENT**2
                for i in set(touched) - set(selected)
            )
        ),
        "crop_fraction_covered_by_four_tile_union": overlap / float(np.prod(hi - lo)),
        "minimum_original_tile_fraction_inside_native_crop": float(
            touched_areas[selected].min() / TILE_EXTENT**2
        ),
    }


def replay(scores, baseline, removed):
    n = len(scores)
    k = len(removed)
    if len(set(removed)) != k or k >= n:
        raise ValueError(
            "Removed rows must be unique and leave positive original bag support"
        )
    whole_sum = math.fsum(scores)
    removed_sum = math.fsum(scores[removed])
    delta = (whole_sum * k / n - removed_sum) / (n - k)
    keep = np.ones(n, dtype=bool)
    keep[removed] = False
    direct_after = math.fsum(baseline + scores[keep] - whole_sum / n) / (n - k)
    independent_delta = float(np.mean(scores[keep]) - np.mean(scores))
    error = max(abs(direct_after - baseline - delta), abs(independent_delta - delta))
    if error > TOL:
        raise ValueError("Direct retained-row and removed-row score replays disagree")
    return {
        "tiles_removed": k,
        "bag_tile_fraction_removed": k / n,
        "negative_rows": int(np.count_nonzero(scores[removed] < 0)),
        "positive_rows": int(np.count_nonzero(scores[removed] > 0)),
        "delta": float(delta),
        "zero_crossed": (baseline >= 0) != (baseline + delta >= 0),
        "fraction_of_below_zero_gap_closed": float(delta / -baseline)
        if baseline < 0
        else None,
        "direct_replay_absolute_error": float(error),
    }


def compare_memberships(xy, scores, baseline, members, rule):
    bag_mass = math.fsum(-scores[scores < 0])
    if bag_mass <= 0:
        raise ValueError("The original bag contains no negative centered-score mass")
    absolute_areas = {arm: members[arm][rule] for arm in ("high", "low")}
    fields = {}
    for arm, rows in absolute_areas.items():
        negative = rows[scores[rows] < 0]
        companion = absolute_areas["high" if arm == "low" else "low"]
        companion = companion[~np.isin(companion, negative)]
        order = np.lexsort((xy[companion, 1], xy[companion, 0], -scores[companion]))
        k = len(negative)
        fields[arm] = {
            "whole_field": replay(scores, baseline, rows),
            "negative_only_oracle": replay(scores, baseline, negative),
            "negative_mass_fraction_of_bag": math.fsum(-scores[negative]) / bag_mass,
            "companion_tiles_available": len(companion),
            "equal_count_companion_highest_scores": replay(
                scores, baseline, companion[order[:k]]
            )
            if 0 < k <= len(companion)
            else None,
        }
    all_reviewed = np.union1d(*absolute_areas.values())
    negative = all_reviewed[scores[all_reviewed] < 0]
    return {
        "fields": fields,
        "two_field_negative_only_oracle": replay(scores, baseline, negative),
        "two_field_negative_mass_fraction_of_bag": math.fsum(-scores[negative])
        / bag_mass,
    }


def spread(values):
    if not values:
        return None
    return {"min": min(values), "median": float(np.median(values)), "max": max(values)}


def summarize_replays(rows):
    deltas = [row["delta"] for row in rows]
    below_zero_upward = [
        row["fraction_of_below_zero_gap_closed"]
        for row in rows
        if row["fraction_of_below_zero_gap_closed"] is not None and row["delta"] > TOL
    ]
    return {
        "comparisons": len(rows),
        "tiles_removed": spread([row["tiles_removed"] for row in rows]),
        "fraction_of_bag_tiles_removed": spread(
            [row["bag_tile_fraction_removed"] for row in rows]
        ),
        "delta_index_units": spread(deltas),
        "increase_decrease_flat": [
            sum(v > TOL for v in deltas),
            sum(v < -TOL for v in deltas),
            sum(abs(v) <= TOL for v in deltas),
        ],
        "strongest_positive_fraction_of_below_zero_gap_closed": max(
            below_zero_upward, default=None
        ),
        "zero_crossings": sum(row["zero_crossed"] for row in rows),
        "maximum_direct_replay_absolute_error": max(
            (row["direct_replay_absolute_error"] for row in rows), default=0
        ),
    }


def summarize_rule(cases, rule):
    fields = [field for case in cases for field in case[rule]["fields"].values()]
    companions = [
        row
        for field in fields
        if (row := field["equal_count_companion_highest_scores"]) is not None
    ]
    negative_present = sum(
        field["negative_only_oracle"]["tiles_removed"] > 0 for field in fields
    )
    return {
        "whole_one_field": summarize_replays(
            [field["whole_field"] for field in fields]
        ),
        "one_field_negative_only": summarize_replays(
            [field["negative_only_oracle"] for field in fields]
        ),
        "both_fields_negative_only": summarize_replays(
            [case[rule]["two_field_negative_only_oracle"] for case in cases]
        ),
        "equal_count_companion": summarize_replays(companions)
        | {
            "nonempty_negative_oracles": negative_present,
            "matched_companions_all_strictly_positive": sum(
                row["tiles_removed"] == row["positive_rows"] for row in companions
            ),
            "eligible_oracles_without_an_equal_count_companion": negative_present
            - len(companions),
        },
        "one_field_negative_mass_fraction_of_bag": spread(
            [field["negative_mass_fraction_of_bag"] for field in fields]
        ),
        "both_fields_negative_mass_fraction_of_bag": spread(
            [case[rule]["two_field_negative_mass_fraction_of_bag"] for case in cases]
        ),
    }


def concise_priority(result):
    # Exact bag denominators can cross-link a known E93 case to a morphology priority.
    private_denominators = {
        "fraction_of_below_zero_gap_closed",
        "bag_tile_fraction_removed",
    }

    def omit_denominators(value):
        if isinstance(value, dict):
            return {
                key: item
                for key, item in value.items()
                if key not in private_denominators
            }
        return value

    return {
        rule: {
            "fields": {
                arm: {
                    key: omit_denominators(value)
                    for key, value in item.items()
                    if key != "companion_tiles_available"
                }
                for arm, item in result[rule]["fields"].items()
            },
            "two_field_negative_only_oracle": omit_denominators(
                result[rule]["two_field_negative_only_oracle"]
            ),
            "two_field_negative_mass_fraction_of_bag": result[rule][
                "two_field_negative_mass_fraction_of_bag"
            ],
        }
        for rule in RULES
    }


def run(args):
    pins = geometry.checked_json(args.lock, LOCK_SHA)["input_sha256"]
    public = geometry.checked_json(
        args.results / "l2-spatial-evidence-locality.json",
        pins["e93_public_bag_baselines"],
    )
    receipt = geometry.checked_json(
        args.results / "e110-mitosis-project-sampling/source-preflight.json",
        pins["e110_public_sampling"],
    )
    all_registered = geometry.checked_json(
        args.results / "e110-mitosis-project-sampling/all-native-registrations.json",
        pins["e110_public_registration"],
    )
    mask_lock = geometry.checked_json(
        args.results / "e113-exact-mask-pair-audit/preanalysis-lock.json",
        pins["e113_registration_lock"],
    )
    raw = mask_lock["pins"]
    exact_plan = pins["e110_exact_private_plan"]
    if (
        public["bags_manifest_sha256"] != pins["e93_bags_and_field_keys"]
        or public["registration_sha256"] != raw["e81_registered_fields"]
        or public["split"] != "archived_val"
        or receipt["private_request_plan_sha256"] != exact_plan
        or all_registered["input_request_plan_sha256"] != exact_plan
        or all_registered["status"] != "verified_all_twelve"
        or raw["e110_request_plan"] != exact_plan
    ):
        raise ValueError(
            "Public E93/E110 confirmation does not bind the exact L2 crop plan"
        )
    plan = geometry.checked_json(
        args.e110 / "native-request-plan.private.json", exact_plan
    )
    native = geometry.checked_json(
        args.e110 / "locked-native-batch/verified-source-crops.private.json",
        raw["e110_verified_native_registrations"],
    )
    specs = geometry.checked_json(
        args.e81 / "joined/replay-manifest.private.json",
        pins["e93_bags_and_field_keys"],
    )
    req = geometry.checked_json(
        args.e81 / "request-plan.private.json", raw["e81_request_plan"]
    )
    reg = geometry.checked_json(
        args.e81 / "registered/ready-manifest.json", raw["e81_registered_fields"]
    )
    priority_route = geometry.checked_json(
        args.e119_route, pins["e119_private_priority_route"]
    )
    if (
        priority_route["native_source_verified_sha256"]
        != raw["e110_verified_native_registrations"]
    ):
        raise ValueError("E119 priorities do not bind the verified native source")
    case_rows = geometry.indexed(plan["case_packets"], "source_slot")
    score_rows = geometry.indexed(specs["slides"], "alias")
    public_rows = geometry.indexed(public["slides"], "alias")
    original, registered = (
        geometry.indexed(rows["fields"], "field") for rows in (req, reg)
    )
    all_rois = [
        (case["source_slot"], target)
        for case in plan["case_packets"]
        for target in case["rois"]
    ]
    native_rows = native["ordered_verified_sources"]
    if (
        len(case_rows) != 6
        or set(case_rows) != set(score_rows)
        or set(case_rows) != set(public_rows)
        or len(all_rois) != len(native_rows)
        or len(all_rois) != 12
    ):
        raise ValueError("E121 inputs do not preserve the six frozen case pairs")
    references = {
        (slot, target["direction"]): ref
        for (slot, target), ref in zip(all_rois, native_rows, strict=True)
    }
    priorities = defaultdict(dict)
    for row in priority_route["protected_route"].values():
        ordinal = row["native_source_ordinal"]
        slot, target = all_rois[ordinal - 1]
        priority, arm = row["private_priority"], row["protected_evidence_direction"]
        if (
            slot != row["private_pair_slot"]
            or arm != target["direction"]
            or arm in priorities[priority]
            or row["native_mpp_xy"] != target["native_mpp_xy"]
            or row["original_png_sha256"]
            != references[(slot, arm)]["sealed_native_png_sha256"]
        ):
            raise ValueError("E119 priority identity or crop role differs")
        priorities[priority][arm] = slot
    if set(priorities) != set(PRIORITIES) or any(
        set(pair) != {"high", "low"} or pair["high"] != pair["low"]
        for pair in priorities.values()
    ):
        raise ValueError("Two fixed E119 priorities are required")

    results = {}
    excluded = Counter()
    for slot, case in case_rows.items():
        try:
            xy, score, baseline = load_score_bag(score_rows[slot], public_rows[slot])
            parent_rows = {
                a: mask
                for a, _, _, mask in field_geometry(
                    score_rows[slot], registered, xy, xy.min(axis=0)
                )
            }
            members = {}
            for target in case["rois"]:
                field, arm = target["existing_context_field"], target["direction"]
                geometry.physical_bounds(
                    target,
                    slot,
                    original[field],
                    registered[field],
                    references[(slot, arm)],
                    mask_lock,
                )
                members[arm] = row_membership(
                    target, original[field], xy, score, parent_rows[field]
                )
            if set(members) != {"high", "low"}:
                raise ValueError("Missing paired evidence direction")
            effects = {
                rule: compare_memberships(xy, score, baseline, members, rule)
                for rule in RULES
            }
            results[slot] = effects | {
                "members": members,
                "bag_tiles": len(score),
                "baseline_below_zero": baseline < 0,
            }
        except (KeyError, OSError, ValueError):
            excluded["case_missing_verified_geometry_or_score_identity"] += 1
    selected_priorities = {label: pair["high"] for label, pair in priorities.items()}
    if len(set(selected_priorities.values())) != 2 or any(
        slot not in results for slot in selected_priorities.values()
    ):
        raise ValueError(
            "At least one E119 priority lacks verified score-to-field support"
        )
    cases = list(results.values())
    all_members = [m for case in cases for m in case["members"].values()]
    summaries = {rule: summarize_rule(cases, rule) for rule in RULES}
    return {
        "experiment": "E121",
        "analysis_lock_sha256": LOCK_SHA,
        "verified_pairs": len(cases),
        "excluded_cases_by_reason": dict(excluded),
        "verified_reviewed_crops": len(all_members),
        "original_bag_tile_counts": spread([r["bag_tiles"] for r in cases]),
        "baselines_below_zero": sum(r["baseline_below_zero"] for r in cases),
        "all_original_four_contributors_present": all(
            len(m["frozen_four"]) == 4 for m in all_members
        ),
        "crop_fraction_covered_by_four_tile_union": spread(
            [m["crop_fraction_covered_by_four_tile_union"] for m in all_members]
        ),
        "minimum_original_tile_fraction_inside_native_crop": min(
            m["minimum_original_tile_fraction_inside_native_crop"] for m in all_members
        ),
        "extra_touch_rows_below_one_percent_tile_area": sum(
            m["extra_touch_rows_below_one_percent_tile_area"] for m in all_members
        ),
        "summary": summaries,
        "e119_priorities_without_source_aliases": {
            name: concise_priority(results[slot])
            for name, slot in selected_priorities.items()
        },
        "raw_he_files_opened": 0,
        "labels_loaded": 0,
        "model_runs": 0,
        "network_reads": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "e110", "e81", "e119-route", "results", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
