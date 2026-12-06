"""Prepare and, when explicitly authorized, reduce the fixed E434 footprint join."""

import argparse
import io
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import close_e430_blinded_cm5_tile_review as custody
import numpy as np


LOCK_SHA = "d7d58d4855c9e8bbe260a8fa668605ffd029b3c4d0e30f3e15a1636b5b4703d6"
CELL, SIDE = 50, 896
AREA = SIDE**2
SCORED, BLANK = 0, 1
CHANNELS = ("broad_epithelium", "other", "pooled_stroma")
APPEARANCE_CHANNELS = {
    "cohesive_epithelial_appearing_groups": "broad_epithelium",
    "fibrous_appearing_stroma": "pooled_stroma",
    "cellular_appearing_stroma": "pooled_stroma",
}
DIRECTIONS = ("higher", "lower", "tie", "unknown")
PUBLIC_NAMES = {
    "e429_public": "e429-localized-cm5-pair-feasibility.json",
    "e430_preparation": "e430-blinded-cm5-tile-review-preparation.json",
    "e430_closure_public": "e430-blinded-cm5-tile-review-closure.json",
    "e430_paired_public": "e430-blinded-cm5-tile-review-paired.json",
    "e421_preflight": "e421-tilseg-project-fields-preflight.json",
    "e421_lock": "e421-tilseg-project-fields-lock.json",
    "e420_complete": "e420-project-native-he-complete.json",
}


def load(path, sha, *, private=True):
    return json.loads(custody.pinned(path, sha, private=private))


def key(row):
    return row["case"], row["field"]


def original_key(row):
    return row["source_case_private"], row["source_field_private"]


def size(box):
    return (box[2] - box[0]) // CELL, (box[3] - box[1]) // CELL


def intersection_links(tile_origin, box):
    nx, ny = size(box)
    require = custody.require
    require(all(v % CELL == 0 for v in box) and nx > 0 and ny > 0,
            "The original E421 50px score lattice must be origin-aligned and complete")
    x, y = tile_origin
    x0, y0, x1, y1 = box
    require(x0 <= x < x + SIDE <= x1 and y0 <= y < y + SIDE <= y1,
            "The complete original CM5 footprint leaves its verified E421 field")
    xx = np.arange((x - x0) // CELL, (x + SIDE - 1 - x0) // CELL + 1)
    yy = np.arange((y - y0) // CELL, (y + SIDE - 1 - y0) // CELL + 1)
    wx = np.minimum(x0 + CELL * (xx + 1), x + SIDE) - np.maximum(x0 + CELL * xx, x)
    wy = np.minimum(y0 + CELL * (yy + 1), y + SIDE) - np.maximum(y0 + CELL * yy, y)
    bins = (xx[:, None] * ny + yy).ravel()
    weights = (wx[:, None] * wy).ravel()

    # Count literal native pixel positions on each axis as an independent check.
    literal_x = np.bincount((np.arange(SIDE) + x - x0) // CELL, minlength=nx)
    literal_y = np.bincount((np.arange(SIDE) + y - y0) // CELL, minlength=ny)
    exact = np.outer(literal_x, literal_y).ravel()
    require(np.array_equal(np.flatnonzero(exact), bins) and np.array_equal(exact[bins], weights)
            and weights.sum() == AREA and np.all((weights > 0) & (weights <= CELL**2)),
            "Independent literal native pixel area does not match the analytical intersections")
    return bins, weights


def summarize_tile(member, status, probability):
    cells = np.asarray(member["native_50px_flat_indices"])
    weights = np.asarray(member["native_overlap_px2"])
    good = status.ravel()[cells] == SCORED
    scored = int(weights[good].sum())
    values = probability.reshape(-1, 3)[cells[good]].astype(np.float64)
    mean = (values * weights[good, None]).sum(axis=0) / scored if scored else None
    require = custody.require
    require(scored == sum(int(weight) for weight, hit in zip(weights, good, strict=True) if hit),
            "Independent exact classified area count disagrees")
    if mean is not None:
        exact = [math.fsum(float(v) * int(w) for v, w in zip(axis, weights[good], strict=True)) / scored
                 for axis in values.T]
        require(np.allclose(mean, exact, rtol=0, atol=1e-14), "Independent channel area weighting disagrees")
    return {
        "nominal_native_area_px2": AREA,
        "classified_native_area_px2": scored,
        "blank_native_area_px2": AREA - scored,
        "raw_channel_means_over_classified_area":
            dict(zip(CHANNELS, mean.tolist(), strict=True)) if mean is not None else None,
    }


def dir_code(a, b):
    if a is None or b is None:
        return "unknown"
    return "higher" if a > b else "lower" if a < b else "tie"


def synthetic():
    bins, weights = intersection_links((17, 9), (0, 0, 1000, 1000))
    custody.require(np.any(weights < 2500) and np.any(weights == 2500),
                    "Synthetic offset fixture must check full and partial score cells")
    fixture = {
        "native_50px_flat_indices": bins.tolist(), "native_overlap_px2": weights.tolist(),
    }
    status = np.ones((20, 20), dtype=np.uint8)
    probs = np.full((20, 20, 3), np.nan, dtype=np.float32)
    a = summarize_tile(fixture, status, probs)
    custody.require(a["classified_native_area_px2"] == 0 and a["blank_native_area_px2"] == AREA
                    and a["raw_channel_means_over_classified_area"] is None, "All-blank policy changed")
    chosen = np.asarray([bins[0], bins[1]])
    status.ravel()[chosen] = SCORED
    probs.reshape(-1, 3)[chosen] = [[0.5, 0.125, 0.375], [0.25, 0.5, 0.25]]
    b = summarize_tile(fixture, status, probs)
    manual = (weights[0] * 0.5 + weights[1] * 0.25) / (weights[0] + weights[1])
    custody.require(
        b["classified_native_area_px2"] == weights[0] + weights[1]
        and b["blank_native_area_px2"] == AREA - b["classified_native_area_px2"]
        and b["raw_channel_means_over_classified_area"]["broad_epithelium"] == manual
        and [dir_code(*p) for p in ((2, 1), (1, 2), (2, 2), (None, 2))] == list(DIRECTIONS),
        "Partial support or sign fixture changed",
    )


def frozen_metadata(args, pins):
    docs = {name: load(args.public / filename, pins[name], private=False) for name, filename in PUBLIC_NAMES.items()}
    expect = pins["e421_pre_score_scope_and_repeat"]
    scope = load(args.pre_score / "scope.private.json", expect)
    repeat = load(args.pre_score_repeat / "scope.private.json", expect)
    p421 = docs["e421_preflight"]
    p420 = docs["e420_complete"]
    require = custody.require
    require(
        scope == repeat and p421["scope_sha256"] == expect and p421["native_RGB_or_model_opened"] is False
        and scope["lock_sha256"] == p421["lock_sha256"] == pins["e421_lock"]
        and scope["worker_sha256"] == p421["worker_sha256"]
        and p420["status"] == "verified_12_fields" and p420["receipt_totals"]["fields"] == 12
        and scope["approved_e420_request_plan_sha256"] == p420["hashes"]["plan"]
        and scope["verified_e420_first_receipt_sha256"] == p420["hashes"]["first"],
        "Exact E421 archived pre-score or E420 source lineage differs",
    )
    close = load(args.e430_closure / "blinded-closure-receipt.private.json", pins["e430_exact_blinded_closure"])
    frozen_matrix = load(args.e430_closure / "ordinal-matrix.private.json",
                         close["blinded_artifact_sha256"]["ordinal-matrix.private.json"])
    form_index = load(args.e430_closure / "forms-index.private.json",
                      close["blinded_artifact_sha256"]["forms-index.private.json"])
    for form in form_index.values():
        custody.pinned(args.e430_closure / form["relative_original_form"], form["sha256"])
    paired_sha = pins["e430_exact_paired_readout_and_repeat"]
    pairs = load(args.e430_pairs, paired_sha)
    paired_repeat = load(args.e430_pairs_repeat, paired_sha)
    exact_route = load(args.e430_route, pins["e430_exact_pair_map"])
    primary = load(args.e429_route, pins["e429_exact_primary_route"])
    require(
        docs["e430_closure_public"]["owner_only_closure_receipt_sha256"] == pins["e430_exact_blinded_closure"]
        and close["pair_routing_or_model_output_opened"] is False
        and docs["e430_preparation"]["owner_only_blind_lock_sha256"] == close["blind_lock_sha256"]
        and docs["e430_preparation"]["owner_only_private_route_sha256"] == pins["e430_exact_pair_map"]
        and docs["e430_paired_public"]["pre_reveal_closure_sha256"] == pins["e430_exact_blinded_closure"]
        and docs["e430_paired_public"]["owner_only_pair_readout_sha256"] == paired_sha
        and docs["e429_public"]["owner_primary_pair_plan_sha256"] == pins["e429_exact_primary_route"]
        and exact_route["original_e429_primary_routes_sha256"] == pins["e429_exact_primary_route"]
        and exact_route["verified_e420_native_handoff_sha256"] == p420["hashes"]["handoff"]
        and pairs == paired_repeat and len(scope["fields"]) == len(pairs) == len(primary) == 12
        and len(frozen_matrix["tiles"]) == 24,
        "Immutable E429/E430 exact route, ordinal closure or previously paired readout differs",
    )
    return docs, scope, frozen_matrix, pairs, exact_route, primary


def chosen_members(args, sources):
    _, scope, matrix, pairs, routes, original = sources
    require = custody.require
    ordinals = {row["tile_alias"]: row for row in matrix["tiles"]}
    route_by_alias = {
        row["tile_alias"]: {**row, "packet_alias": packet}
        for packet, visits in routes["routes_by_packet_alias"].items() for row in visits
    }
    pair_by_key = {original_key(row): row for row in pairs}
    old_by_key = {(row["case_private"], row["field_private"]): row for row in original}
    require(set(ordinals) == set(route_by_alias) and len(ordinals) == 24 and len(pair_by_key) == len(old_by_key) == 12
            and set(pair_by_key) == set(old_by_key) == {key(row) for row in scope["fields"]},
            "Unique exact frozen case/field and 24 tile aliases required")
    out = []
    chosen = set()
    for spec in scope["fields"]:
        case, role = key(spec)
        p = pair_by_key[case, role]
        row = old_by_key[case, role]
        name, digest = (spec[k] for k in ("e421_field_file", "e421_field_sha256"))
        raw = custody.pinned(args.pre_score / name, digest)
        require(raw == custody.pinned(args.pre_score_repeat / name, digest),
                "The two exact pre-score field archives differ")
        with np.load(io.BytesIO(raw), allow_pickle=False) as dat:
            xy, pos, cells, weights, gates, masks, signed = (dat[k] for k in (
                "xy_l0", "offsets", "cells", "weights", "gates", "original_mask_scores_epithelial_cancer", "signed",
            ))
        lookup = {tuple(q): i for i, q in enumerate(xy)}
        require(len(lookup) == len(xy) == spec["original_complete_footprints"] and len(pos) == len(xy) + 1,
                "Original pre-score row indexing changed")
        saved = {}
        for i, member in enumerate(("target", "comparator")):
            alias = p[f"{member}_tile"]
            tile, visit = ordinals[alias], route_by_alias[alias]
            old_index = row["field_row_indices_private"][i]
            bounds = row[f"{member}_native_xyxy_private"]
            left = tuple(bounds[:2])
            require(
                alias not in chosen and visit["packet_alias"] == tile["packet_alias"]
                and visit["case_private"] == case and visit["field_private"] == role and visit["member_private"] == member
                and visit["native_tile_bounds_private"] == bounds
                and visit["canonical_native_bounds_private"] == spec["l0_xyxy"]
                and bounds[2:] == [v + SIDE for v in left]
                and lookup[left] == old_index and tuple(xy[old_index]) == left
                and tile["gradability"] == p[f"{member}_gradability"],
                "Ordinal alias, original row index or exact source footprint differs",
            )
            chosen.add(alias)
            epi, cancer = [float(v) for v in masks[old_index]]
            require(cancer > 0.90 and (epi <= 0.50) == (member == "target") and gates[old_index, i + 2],
                    "Original production mask scores disagree with frozen target/control role")
            original_score = float(signed[old_index])
            original_shift = -original_score / (spec["original_complete_bag_count"] - 1)
            old = p["original_historical_evidence"]
            require(original_score == old[f"{member}_centered_evidence"]
                    and original_shift == old[f"{member}_singleton_affine_shift"],
                    "Original pre-score signed selection provenance differs")
            got_cells, got_weights = intersection_links(left, spec["l0_xyxy"])
            a, b = pos[old_index:old_index + 2]
            require(np.array_equal(got_cells, cells[a:b]) and np.array_equal(got_weights, weights[a:b]),
                    "Archived E421 CSR area disagrees with both exact source computations")
            saved[member] = {
                "alias_private": alias, "original_field_row_private": old_index,
                "native_xyxy_private": bounds, "native_50px_flat_indices": got_cells.tolist(),
                "native_overlap_px2": got_weights.tolist(),
                "original_cm5_epithelial": epi, "original_cm5_cancer": cancer,
                "original_centered_evidence": original_score, "original_singleton_affine_shift": original_shift,
                "reader_gradability": tile["gradability"],
            }
        a, b = (saved[member]["native_xyxy_private"] for member in ("target", "comparator"))
        require(any(max(a[i], b[i]) >= min(a[i + 2], b[i + 2]) for i in range(2)),
                "The frozen exact pair footprints overlap")
        for feature, observed in p["features"].items():
            target, comparator = [ordinals[p[f"{member}_tile"]] for member in ("target", "comparator")]
            ranks = [t["ordinals"][feature] for t in (target, comparator)]
            expected = "unknown" if any(t["gradability"] == "ungradable" for t in (target, comparator)) else dir_code(*ranks)
            require(observed["direction"] == expected
                    and ranks == [observed["target_ordinal"], observed["comparator_ordinal"]],
                    "Sealed ordinal directions or unknowns changed")
        out.append({
            "source_case_private": case, "source_field_private": role,
            "anonymous_case": p["anonymous_case"], "field_role": p["field_role"],
            "score_grid_wh": list(size(spec["l0_xyxy"])),
            "future_e421_score_file": name.replace(".private.npz", ".scores.private.npz"),
            "members": saved,
            "frozen_reader_directions": {name: p["features"][name]["direction"] for name in APPEARANCE_CHANNELS},
        })
    require(set(ordinals) == chosen and len(chosen) == 24, "Closure did not join all exact unique tiles")
    return out


def preflight(args, pins):
    sources = frozen_metadata(args, pins)
    docs, scope = sources[:2]
    pairs = chosen_members(args, sources)
    worker = custody.digest(Path(__file__).read_bytes())
    metadata = {
        "experiment": "E434", "protocol_sha256": LOCK_SHA,
        "preflight_worker_sha256": worker,
        "e421_scope_sha256": pins["e421_pre_score_scope_and_repeat"],
        "e421_lock_sha256": pins["e421_lock"], "e421_worker_sha256": scope["worker_sha256"],
        "e420_handoff_sha256": docs["e420_complete"]["hashes"]["handoff"],
        "e420_remaining_receipt_sha256": docs["e420_complete"]["hashes"]["remaining"],
        "pairs": pairs, "learned_input_or_RGB_opened": False,
    }
    sha = custody.write(args.private_plan, custody.encode(metadata))
    all_cells = [len(member["native_50px_flat_indices"]) for p in pairs for member in p["members"].values()]
    custody.write(args.output, custody.encode({
        "experiment": "E434", "stage": "frozen_pre_score_exact_geometry_requires_separate_learned_approval",
        "protocol_sha256": LOCK_SHA, "owner_only_readiness_plan_sha256": sha,
        "worker_sha256": worker,
        "exact_original_pairs": len(pairs), "unique_original_footprints": len(all_cells),
        "pre_score_nominal_area_per_original_footprint_native_px2": AREA,
        "pre_score_native_area_instances_px2": AREA * len(all_cells),
        "minimum_maximum_50px_cells_touched_per_footprint": [min(all_cells), max(all_cells)],
        "all_24_archived_and_independently_recomputed_integer_area_vectors_match": True,
        "exact_original_role_sign_and_sealed_reader_ordinal_join_verified": True,
        "synthetic_partial_and_all_blank_support_checks_passed": True,
        "raw_e421_access_performed": False, "native_rgb_access_performed": False,
    }))


def score_field(raw, row, shape):
    require = custody.require
    with np.load(io.BytesIO(raw), allow_pickle=False) as dat:
        require(set(dat.files) == {"status", "probability"}, "Exact E421 score archive schema differs")
        status, prob = dat["status"], dat["probability"]
    scored, blank = status == SCORED, status == BLANK
    require(
        status.dtype == np.uint8 and prob.dtype == np.float32
        and status.shape == tuple(shape) and prob.shape == (*shape, 3)
        and np.all(scored | blank) and np.all(np.isnan(prob[blank])) and np.all(np.isfinite(prob[scored]))
        and np.all((prob[scored] >= 0) & (prob[scored] <= 1))
        and np.max(np.abs(prob[scored].sum(axis=1) - 1), initial=0) <= 2e-6
        and int(scored.sum()) == row["scored_native_cells"] and int(blank.sum()) == row["blank_native_cells"],
        "Exact complete field statuses, probabilities or counts disagree with E421 receipt",
    )
    return status, prob


def reduce_pair(pair, status, prob):
    members = {}
    for label, item in pair["members"].items():
        result = summarize_tile(item, status, prob)
        result["original_selection_provenance"] = {
            key: value for key, value in item.items() if key.startswith("original_") and not key.endswith("_private")
        }
        result["reader_gradability"] = item["reader_gradability"]
        members[label] = result
    p = [members[name]["raw_channel_means_over_classified_area"] for name in ("target", "comparator")]
    diff = {k: p[0][k] - p[1][k] if all(x is not None for x in p) else None for k in CHANNELS}
    comparisons = {}
    for feature, channel in APPEARANCE_CHANNELS.items():
        learned = dir_code(diff[channel], 0)
        comparisons[feature] = {
            "reader_ordinal_direction": pair["frozen_reader_directions"][feature],
            "tilseg_prob_delta_direction": learned,
        }
    return {
        "anonymous_case": pair["anonymous_case"], "field_role": pair["field_role"],
        "registered_pair_index": pair["future_e421_score_file"].split(".")[0],
        "members": members, "raw_paired_target_minus_comparator": diff,
        "frozen_appearance_comparisons": comparisons,
    }


def paired_summary(pairs):
    eligible = [row for row in pairs if row["raw_paired_target_minus_comparator"]["broad_epithelium"] is not None]
    report = {}
    for feature in APPEARANCE_CHANNELS:
        counts = Counter(
            (row["frozen_appearance_comparisons"][feature]["reader_ordinal_direction"],
             row["frozen_appearance_comparisons"][feature]["tilseg_prob_delta_direction"])
            for row in pairs
        )
        report[feature] = {a: {b: counts[a, b] for b in DIRECTIONS} for a in DIRECTIONS}
    return {
        "fixed_pairs": len(pairs), "paired_score_eligible": len(eligible),
        "equal_pair_channel_mean_deltas": {
            c: float(np.mean([row["raw_paired_target_minus_comparator"][c] for row in eligible])) for c in CHANNELS
        } if eligible else None,
        "appearance_reader_by_model_direction": report,
        "native_area_instances_px2": {
            role: {k: sum(row["members"][role][k] for row in pairs)
                   for k in ("nominal_native_area_px2", "classified_native_area_px2", "blank_native_area_px2")}
            for role in ("target", "comparator")
        },
    }


def authorized_readout(args):
    require = custody.require
    require(re.fullmatch(r"[a-f0-9]{64}", args.verified_e421_receipt_sha256),
            "An externally verified exact E421 two-pass receipt SHA is required")
    # No raw access until a separately supplied, externally verified receipt digest is available.
    plan = load(args.private_plan, args.plan_sha256)
    require(plan["experiment"] == "E434" and plan["protocol_sha256"] == LOCK_SHA
            and plan["preflight_worker_sha256"] == custody.digest(Path(__file__).read_bytes())
            and len(plan["pairs"]) == 12 and not plan["learned_input_or_RGB_opened"],
            "Need the exact completed, still-blind E434 metadata preflight")
    custody.owner(args.first_learned, directory=True)
    custody.owner(args.repeat_learned, directory=True)
    first = load(args.first_learned / "raw-receipt.private.json", args.verified_e421_receipt_sha256)
    repeat = load(args.repeat_learned / "raw-receipt.private.json", args.verified_e421_receipt_sha256)
    require(
        args.first_learned.resolve() != args.repeat_learned.resolve() and first == repeat
        and len(first["fields"]) == 12 and first["experiment"] == "E421" and first["actual_release_has_no_cleanup"]
        and all(first[k] == plan[f"e421_{k}"] for k in ("scope_sha256", "lock_sha256", "worker_sha256"))
        and all(first[k] == plan[k] for k in ("e420_handoff_sha256", "e420_remaining_receipt_sha256")),
        "Two identical final E421 learned receipts with exact pre-score and E420 lineage are required",
    )
    by_field = {key(row): row for row in first["fields"]}
    require(len(by_field) == 12 and set(by_field) == {original_key(pair) for pair in plan["pairs"]},
            "Exact final score receipt has a different or duplicated field set")
    result = []
    for pair in plan["pairs"]:
        row = by_field[original_key(pair)]
        require(row["file"] == pair["future_e421_score_file"], "Final score archive field ordering changed")
        raw = custody.pinned(args.first_learned / row["file"], row["sha256"])
        require(raw == custody.pinned(args.repeat_learned / row["file"], row["sha256"]),
                "The two separately verified raw score files differ")
        result.append(reduce_pair(pair, *score_field(raw, row, pair["score_grid_wh"])))
    args.destination.mkdir(mode=0o700)
    receipt = custody.write(args.destination / "exact-joined-probabilities.private.json", custody.encode(result))
    by_case = {k: paired_summary([row for row in result if row["anonymous_case"] == k])
               for k in sorted({row["anonymous_case"] for row in result})}
    custody.write(args.output, custody.encode({
        "experiment": "E434", "stage": "separately_authorized_fixed_pair_comparison",
        "frozen_pre_score_plan_sha256": args.plan_sha256,
        "externally_verified_two_pass_e421_receipt_sha256": args.verified_e421_receipt_sha256,
        "owner_only_pair_readout_sha256": receipt, "probability_channel_order": list(CHANNELS),
        "overall": paired_summary(result), "by_anonymous_case": by_case, "fixed_pair_members": result,
        "new_threshold_or_model_fitted": False, "raw_RGB_or_test_opened": False,
    }))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    modes = parser.add_subparsers(dest="action", required=True)
    first = modes.add_parser("preflight")
    second = modes.add_parser("authorized-readout")
    for name in ("public", "pre_score", "pre_score_repeat", "e430_closure", "e430_pairs", "e430_pairs_repeat",
                 "e430_route", "e429_route", "private_plan", "output"):
        first.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    for name in ("first_learned", "repeat_learned", "private_plan", "destination", "output"):
        second.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    second.add_argument("--plan-sha256", required=True)
    second.add_argument("--verified-e421-receipt-sha256", required=True)
    args = parser.parse_args()
    lock = load(args.lock, LOCK_SHA, private=False)
    synthetic()
    if args.action == "preflight":
        preflight(args, lock["input_sha256"])
    else:
        authorized_readout(args)


if __name__ == "__main__":
    main()
