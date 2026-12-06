"""Compare fixed mean and positive-area tumor summaries on locked L2-size TIGER tiles."""

import argparse
import os
from pathlib import Path
from statistics import fmean

import numpy as np

from scripts.ml.audit_e158_tiger_regional_compartments import (
    load_frozen_probabilities,
    validate_probabilities,
)
from scripts.ml.audit_e161_tiger_held_regions import digest, write_json
from scripts.preprocessing.acquire_e161_tiger_roi_pairs import load_pinned


LOCK_SHA = "b50025978cc42b7961d15ae7520f9cdcb9909af45744ff661251e3566395a81d"
SUMMARY_KEYS = (
    "mean_tumor_probability",
    "fraction_tumor_probability_at_least_point_five",
    "mean_gate_positive_fraction",
    "area_gate_positive_fraction",
    "gate_disagreement_fraction",
)


def source_pair(args, lock):
    source = lock["source"]
    prepared = load_pinned(
        args.prepared / "manifest.json", source["frozen_E161_prepared_manifest_sha256"]
    )
    forward = load_pinned(
        args.forward / "manifest.json", source["frozen_E161_forward_manifest_sha256"]
    )
    if (
        forward["prepared_sha256"] != source["frozen_E161_prepared_manifest_sha256"]
        or list(prepared["fields"]) != source["field_aliases"]
        or list(forward["fields"]) != source["field_aliases"]
    ):
        raise ValueError("Held E161 field identities differ")
    return prepared["fields"], forward["fields"]


def load_support(base, bind):
    w, h = bind["size_xy"]
    owner_path = base / "owner.npy"
    support_path = base / "region-support.npz"
    if (
        digest(owner_path) != bind["owner_sha256"]
        or digest(support_path) != bind["support_sha256"]
        or any(
            p.is_symlink() or p.stat().st_mode & 0o077
            for p in (owner_path, support_path)
        )
    ):
        raise ValueError("Changed exact E161 native owner or label support")
    owner = np.load(owner_path, allow_pickle=False)
    if owner.shape != (h, w) or owner.dtype != np.int16:
        raise ValueError("Unexpected E161 native context axes")
    reference = np.zeros_like(owner, dtype=np.uint8)
    with np.load(support_path, allow_pickle=False) as data:
        raster = data["raster"]
        if raster.shape != (h, w):
            raise ValueError("Unexpected released reference frame")
        for code in (1, 2):
            x, y = data[f"x{code}"], data[f"y{code}"]
            indices = np.ravel_multi_index((y, x), (h, w))
            if (
                np.unique(indices).size != x.size
                or np.any(reference[y, x] != 0)
                or np.any(raster[y, x] != code)
                or np.any(owner[y, x] < 0)
            ):
                raise ValueError(
                    "Exact class index uniqueness or native context changed"
                )
            reference[y, x] = code
    expected = bind["metrics"]["disjoint_rectangle_accounting"]["scored_pure_regions"][
        "pixels"
    ]
    if np.count_nonzero(reference) != expected:
        raise ValueError("E161 primary reference area changed")
    return owner, reference


def summed_area(grid, dtype):
    summed = grid.cumsum(axis=0, dtype=dtype).cumsum(axis=1, dtype=dtype)
    return np.pad(summed, ((1, 0), (1, 0)))


def rectangle(integral, x, y, w, h):
    return (
        integral[y + h, x + w]
        - integral[y, x + w]
        - integral[y + h, x]
        + integral[y, x]
    )


def field_layout(locked, owner, reference):
    valid_posterior = owner >= 0
    valid_reference = reference > 0
    tumor = reference == 1
    grids = (valid_posterior, valid_reference, tumor)
    integrals = [summed_area(grid, np.int64) for grid in grids]
    h, w = owner.shape
    fw, fh = locked["extent_xy_native_px"]
    out = {}
    for phase in locked["phases"]:
        origin_x, origin_y = phase["origin_xy_native_px"]
        stride = phase["stride_native_px"]
        cells = []
        for y in range(origin_y, h - fh + 1, stride):
            for x in range(origin_x, w - fw + 1, stride):
                counts = [int(rectangle(p, x, y, fw, fh)) for p in integrals]
                direct = [
                    int(np.count_nonzero(p[y : y + fh, x : x + fw])) for p in grids
                ]
                if (
                    counts != direct
                    or not 0 <= counts[2] <= counts[1] <= counts[0] <= fw * fh
                ):
                    raise ValueError(
                        "Integral rectangle support disagrees with direct native indexing"
                    )
                cells.append([x, y, *counts])
        out[phase["name"]] = cells
    return out


def geometry(args, lock, bind):
    data = {}
    for alias, field in bind.items():
        owner, reference = load_support(args.prepared / alias, field)
        data[alias] = field_layout(lock["footprint_plan"], owner, reference)
    return {"schema_version": 1, "lock_sha256": LOCK_SHA, "fields": data}


def cut_bin(tumor, support):
    if not 0 <= tumor <= support or support < 1:
        raise ValueError("Invalid reference fraction denominator")
    return sum(10 * tumor >= step * support for step in (1, 5, 9))


def summarize_rows(rows):
    n = len(rows)
    gate = {
        "both_below": sum(not x["mean_gate"] and not x["area_gate"] for x in rows),
        "mean_only": sum(x["mean_gate"] and not x["area_gate"] for x in rows),
        "area_only": sum(not x["mean_gate"] and x["area_gate"] for x in rows),
        "both_at_or_above": sum(x["mean_gate"] and x["area_gate"] for x in rows),
    }
    if sum(gate.values()) != n:
        raise ValueError("Paired tile decisions failed count closure")
    result = {
        "tiles": n,
        "mean_tumor_probability": fmean(x["mean"] for x in rows) if n else None,
        "fraction_tumor_probability_at_least_point_five": fmean(
            x["fraction"] for x in rows
        )
        if n
        else None,
        "gate_decision_counts": gate,
        "mean_gate_positive_fraction": (gate["mean_only"] + gate["both_at_or_above"])
        / n
        if n
        else None,
        "area_gate_positive_fraction": (gate["area_only"] + gate["both_at_or_above"])
        / n
        if n
        else None,
        "gate_disagreement_fraction": (gate["mean_only"] + gate["area_only"]) / n
        if n
        else None,
        "ties": {
            "mean_probability_equals_0_50_tiles": sum(x["mean_tie"] for x in rows),
            "hard_area_fraction_equals_0_50_tiles": sum(x["area_tie"] for x in rows),
            "probability_equals_0_50_pixel_visits": sum(x["pixel_ties"] for x in rows),
            "tiles_with_any_probability_equal_to_0_50": sum(
                x["pixel_ties"] > 0 for x in rows
            ),
        },
    }
    return result


def probability_record(probability, threshold, scope, count, integral, x, y, w, h):
    values = probability[scope]
    hits = int(np.count_nonzero(values >= threshold))
    total = float(values.sum(dtype=np.float64))
    ties = int(np.count_nonzero(values == threshold))
    if len(values) != count or not np.isfinite(values).all():
        raise ValueError(
            "Claimed tile support differs from the finite probability cells"
        )
    area_total, area_hits, area_ties = [rectangle(g, x, y, w, h) for g in integral]
    expected = threshold * count
    relative_error = abs(total - area_total) / count
    if (
        (hits, ties) != (area_hits, area_ties)
        or relative_error > 1e-12
        or (total >= expected, total == expected)
        != (area_total >= expected, area_total == expected)
    ):
        raise ValueError(
            "Direct and integral score reductions disagree at the locked gate"
        )
    return {
        "mean": total / count,
        "fraction": hits / count,
        "mean_gate": total >= expected,
        "area_gate": hits >= expected,
        "mean_tie": total == expected,
        "area_tie": hits == expected,
        "pixel_ties": ties,
    }, float(relative_error)


def coverage_range(counts, n):
    return {
        "min": min(counts) / n if counts else None,
        "mean": fmean(counts) / n if counts else None,
        "max": max(counts) / n if counts else None,
    }


def field_scores(layout, reference, tumor_probability, lock):
    plan = lock["footprint_plan"]
    fw, fh = plan["extent_xy_native_px"]
    n = fw * fh
    threshold = lock["score_plan"]["pixel_probability_gate_inclusive"]
    if (
        threshold != 0.5
        or lock["score_plan"]["tile_summary_gate_inclusive"] != threshold
    ):
        raise ValueError("Expected fixed matched numeric gates at 0.50")
    if plan["primary_minimum_reference_support"] != 0.90:
        raise ValueError("Expected fixed exact 9/10 reference support")
    known = reference > 0
    valid = np.isfinite(tumor_probability)
    hits = tumor_probability >= threshold
    ties = tumor_probability == threshold
    raw_integral = [
        summed_area(np.where(valid, tumor_probability, 0), np.float64),
        summed_area(hits, np.int64),
        summed_area(ties, np.int64),
    ]
    pure_integral = [
        summed_area(np.where(known, tumor_probability, 0), np.float64),
        summed_area(hits & known, np.int64),
        summed_area(ties & known, np.int64),
    ]
    scores = {}
    max_error = 0.0
    n_score_verifications = 0
    for name, tiles in layout.items():
        counts = {
            "full_native_footprints": len(tiles),
            "without_entire_posterior_context": 0,
            "entire_posterior_context": 0,
            "primary_reference_eligible": 0,
            "weak_reference_support_despite_full_context": 0,
            "zero_reference_support_despite_full_context": 0,
        }
        raw = {"primary_eligible": [], "weak_reference": []}
        primary = []
        bins = [[] for _ in plan["bin_labels"]]
        coverage = {"all": [], "full_context": [], "primary": [], "weak_reference": []}
        changed = {"mean_gate": 0, "area_gate": 0, "either_gate": 0}
        for x, y, context, support, tumor in tiles:
            coverage["all"].append(support)
            if context != n:
                counts["without_entire_posterior_context"] += 1
                continue
            counts["entire_posterior_context"] += 1
            coverage["full_context"].append(support)
            loc = np.s_[y : y + fh, x : x + fw]
            where = tumor_probability[loc]
            entire, err = probability_record(
                where, threshold, valid[loc], n, raw_integral, x, y, fw, fh
            )
            max_error = max(max_error, err)
            n_score_verifications += 1
            if 10 * support < 9 * n:
                counts["weak_reference_support_despite_full_context"] += 1
                counts["zero_reference_support_despite_full_context"] += support == 0
                coverage["weak_reference"].append(support)
                raw["weak_reference"].append(entire)
                continue
            counts["primary_reference_eligible"] += 1
            coverage["primary"].append(support)
            raw["primary_eligible"].append(entire)
            qualified, err = probability_record(
                where, threshold, known[loc], support, pure_integral, x, y, fw, fh
            )
            max_error = max(max_error, err)
            n_score_verifications += 1
            for gate in ("mean_gate", "area_gate"):
                changed[gate] += int(entire[gate] != qualified[gate])
            changed["either_gate"] += int(
                (entire["mean_gate"], entire["area_gate"])
                != (qualified["mean_gate"], qualified["area_gate"])
            )
            qualified["tumor_cells"] = tumor
            qualified["scored_reference_cells"] = support
            primary.append(qualified)
            bins[cut_bin(tumor, support)].append(qualified)
        if (
            counts["entire_posterior_context"] != sum(map(len, raw.values()))
            or counts["full_native_footprints"] != len(coverage["all"])
            or len(primary) != sum(map(len, bins))
        ):
            raise ValueError("L2 footprint strata failed exact count closure")
        table = {}
        for name_bin, values in zip(plan["bin_labels"], bins, strict=True):
            row = summarize_rows(values)
            row["mean_reference_tumor_fraction"] = (
                fmean(a["tumor_cells"] / a["scored_reference_cells"] for a in values)
                if values
                else None
            )
            table[name_bin] = row
        scores[name] = {
            "coverage_counts": counts,
            "reference_cell_fraction": {
                key: coverage_range(values, n) for key, values in coverage.items()
            },
            "primary": summarize_rows(primary),
            "primary_by_tumor_fraction_bin": table,
            "primary_reference_composition_counts": {
                "exact_0_percent_tumor": sum(x["tumor_cells"] == 0 for x in primary),
                "exact_100_percent_tumor": sum(
                    x["tumor_cells"] == x["scored_reference_cells"] for x in primary
                ),
                "exact_equal_tumor_and_stroma_reference_cells": sum(
                    2 * x["tumor_cells"] == x["scored_reference_cells"] for x in primary
                ),
                "contains_both_reference_classes": sum(
                    0 < x["tumor_cells"] < x["scored_reference_cells"] for x in primary
                ),
                "mixed_10_to_under_90_percent": len(bins[1]) + len(bins[2]),
                "tumor_majority_with_both_model_summaries_below_gate": sum(
                    2 * x["tumor_cells"] >= x["scored_reference_cells"]
                    and not (x["mean_gate"] or x["area_gate"])
                    for x in primary
                ),
                "stroma_majority_with_both_model_summaries_above_gate": sum(
                    2 * x["tumor_cells"] < x["scored_reference_cells"]
                    and x["mean_gate"]
                    and x["area_gate"]
                    for x in primary
                ),
            },
            "entire_context_raw_probability": {
                key: summarize_rows(values) for key, values in raw.items()
            },
            "eligible_tile_gate_changes_when_using_entire_footprint": changed,
        }
    return scores, max_error, n_score_verifications


def equal_patient(values):
    observed = [value for value in values if value is not None]
    return {
        "contributing_fields": len(observed),
        "total_fields": len(values),
        "mean": fmean(observed) if observed else None,
        "range": [min(observed), max(observed)] if observed else None,
    }


def donor_summary(all_fields, plan):
    def summary(values):
        return {key: equal_patient([f[key] for f in values]) for key in SUMMARY_KEYS}

    all_phases = {}
    for phase in plan["phases"]:
        name = phase["name"]
        held = [field[name] for field in all_fields.values()]
        counts = {
            key: sum(f["coverage_counts"][key] for f in held)
            for key in held[0]["coverage_counts"]
        }
        all_phases[name] = {
            "coverage_counts_over_all_fields": counts,
            "primary_equal_field": summary([f["primary"] for f in held]),
            "by_bin_equal_field": {
                name_bin: summary(
                    [f["primary_by_tumor_fraction_bin"][name_bin] for f in held]
                )
                for name_bin in plan["bin_labels"]
            },
            "weak_reference_raw_equal_field": summary(
                [f["entire_context_raw_probability"]["weak_reference"] for f in held]
            ),
        }
    return all_phases


def evaluate(args, lock, bind, posterior_bind):
    sealed = load_pinned(args.layout, args.layout_sha256)
    if sealed != geometry(args, lock, bind):
        raise ValueError(
            "Score-independent lattice did not reproduce before loading maps"
        )
    result = {}
    max_error = 0.0
    n_checked = 0
    for alias, claim in sealed["fields"].items():
        owner, reference = load_support(args.prepared / alias, bind[alias])
        maps, channels = load_frozen_probabilities(
            args.forward / alias / "posteriors.npz",
            posterior_bind[alias]["posterior_sha256"],
        )
        if channels != ["tumor", "stroma", "inflam"]:
            raise ValueError("Original frozen tumor channel is unavailable")
        validate_probabilities(maps, owner)
        scores, err, checks = field_scores(claim, reference, maps[0], lock)
        result[alias] = scores
        max_error = max(max_error, err)
        n_checked += checks
    out = {
        "schema_version": 1,
        "experiment": "E163",
        "lock_sha256": LOCK_SHA,
        "pre_scoring_layout_sha256": args.layout_sha256,
        "fields": result,
        "equal_donor_summary": donor_summary(result, lock["footprint_plan"]),
        "independent_direct_integral_verification": {
            "every_locked_footprint_reference_and_context_counts": True,
            "footprint_probability_summary_comparisons": n_checked,
            "maximum_absolute_mean_difference": max_error,
            "all_exact_gate_decisions_and_ties_agree": True,
        },
    }
    write_json(args.output, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="op", required=True)
    for mode in ("prepare", "evaluate"):
        sub = ops.add_parser(mode)
        for key in ("lock", "prepared", "forward", "output"):
            sub.add_argument(f"--{key}", required=True, type=Path)
        if mode == "evaluate":
            sub.add_argument("--layout", type=Path, required=True)
            sub.add_argument("--layout-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    lock = load_pinned(args.lock, LOCK_SHA)
    root = Path(__file__).resolve().parents[2]
    provenance = lock["L2_geometry_provenance"]
    for key in ("level_yaml", "original_CM5_raw_source_card"):
        if digest(root / provenance[key]) != provenance[f"{key}_sha256"]:
            raise ValueError("Tracked original L2 physical provenance changed")
    if args.op == "prepare" and args.output.parent.stat().st_mode & 0o077:
        raise ValueError("Score-independent coordinates need an owner-private parent")
    bind, posterior_bind = source_pair(args, lock)
    if args.op == "prepare":
        write_json(args.output, geometry(args, lock, bind))
    else:
        evaluate(args, lock, bind, posterior_bind)
    print(digest(args.output))


if __name__ == "__main__":
    main()
