"""Prepare and reproduce the frozen 24-footprint E441 local BEETLE comparison."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from scripts.ml import audit_e435_distilled_beetle_native_readout as e435
from scripts.ml import restore_e440_project_beetle_context as e440


REPORT = Path("outputs/mask-error-driven-loop-20261205")
AUTH = "exact-E441-24-original-project-beetle-footprints"
E434_SHA = "207c75647e3c1af4ac17f4e698a42579e0b3dc5e499910ebea7310071375b233"
E430_SHA = "2ff68e823d70f77051bad8e4e527e9fbef6bcbb5f39ea0fdeb9263cc6d6d57ce"
E440_WORKER_SHA = "92b616d425b8cb2bf24110b93a4055403ed95d33e3a41d4b3336b9774553ae43"
E440_RESULT_SHA = "65d77b5359be13b3b0cd506e5508250b7f5f8593f0ac82bcb0e0eb2396a9596c"
E440_RECEIPT_SHA = "033ab7266be197d69c379f8610e451c4497821b521dac4c715fdda2483040bb7"
E435_WORKER_SHA = "e2ee0a3dc7d9f3b02315c095c0bfd35ea6ab22d8f48a63068374be3a15e921fb"
E435_LOCK_SHA = "5b76623508b762381f263b9273ab28b1a039c867374050889a8fe9a78024c922"
E432_LOCK_SHA = "51840ba1aaeedfbe5b02cf2bbb3c02a3353fee3080c868c38a496415e7e6a87f"
E432_SHA = "a6d8933f7c97d4a448c768f0ce4eacba08ac7d583918c36b08e8123d2891c41b"
PITCH = e440.PITCH
ROLES = ("target", "comparator")
FEATURE = "cohesive_epithelial_appearing_groups"
require = e440.require


def private(path, digest, *, limit=500_000):
    return e440.private_json(path, digest, limit)


def key(row):
    return row["source_case_private"], row["source_field_private"]


def exact_geometry(member):
    box = member["footprint_l0_xyxy"]
    center = tuple(Fraction(box[i] + box[i + 2], 2) for i in range(2))
    lower = tuple(map(Fraction, member["input_lower_xy_um_fraction"]))
    roi = [
        *(math.floor(v / PITCH) for v in lower),
        *(math.ceil((v + 448) / PITCH) for v in lower),
    ]
    require(
        all(c.denominator == 1 for c in center)
        and lower == tuple(c * PITCH - 224 for c in center)
        and roi == member["input_outward_l0_xyxy"]
        and e440.image_shape(box) == (896, 896)
        and e440.image_shape(roi) == (1846, 1846),
        "Original fixed footprint, exact center or source support changed",
    )
    bounds = [
        (PITCH * box[i] - lower[i], PITCH * box[i + 2] - lower[i]) for i in range(2)
    ]
    require(
        bounds[0] == bounds[1], "Original centered footprint axes no longer coincide"
    )
    lo, hi = bounds[0]
    weights = [max(Fraction(), min(j + 1, hi) - max(j, lo)) for j in range(e435.PATCH)]
    require(
        sum(weights) == 896 * PITCH
        and [i for i, area in enumerate(weights) if area] == list(range(115, 333))
        and weights[115] == weights[332] == Fraction(12081784386619, 15625000000000)
        and all(value == 1 for value in weights[116:332]),
        "Nominal authored lattice does not conserve the 896-pixel comparison area",
    )
    return lower, weights


def metadata(args):
    require(
        e440.sha_file(e435.__file__) == E435_WORKER_SHA
        and e440.sha_file(e440.__file__) == E440_WORKER_SHA,
        "Pinned native source or author inference adapter changed",
    )
    recovery_plan = e440.verify_metadata(args)
    geometry = private(args.e439_plan, e440.E439_SHA)
    joined = private(args.e434_plan, E434_SHA)
    exact_e430 = private(args.e430_pair_readout, E430_SHA)
    archive = private(args.e420_handoff, e440.E420_HANDOFF_SHA)
    sources = {row["field_id"]: row for row in archive["fields"]}
    row_by_key = {
        (row["case_private"], row["field_private"]): row for row in geometry["rows"]
    }
    prior = {key(row): row for row in exact_e430}
    require(
        geometry["pins"]["e434_plan"] == E434_SHA
        and geometry["pins"]["e430_paired_readout"] == E430_SHA
        and joined["e420_handoff_sha256"] == e440.E420_HANDOFF_SHA
        and len(sources) == len(row_by_key) == len(prior) == len(joined["pairs"]) == 12
        and set(row_by_key) == set(prior) == {key(row) for row in joined["pairs"]},
        "The original E439, E434 and sealed E430 pair roster differs",
    )
    expected_weights = geometry["positive_axis_weights_um_exact_fraction"]
    required_recovery = {
        row["exact_existing_alias_private"]: row
        for row in recovery_plan["exact_members_owner_only"]
    }
    bindings = []
    for index, pair in enumerate(joined["pairs"], 1):
        field = row_by_key[key(pair)]
        readout = prior[key(pair)]
        source = sources[field["source_field_id"]]
        cached = source["canonical_l0_xyxy"]
        require(
            source["canonical_rgb_sha256"] == field["source_rgb_npy_sha256"]
            and source["original_mask_geometry_sha256"]
            == field["original_mask_geometry_sha256"]
            and cached == field["source_native_l0_xyxy"]
            and source["registration"]["max_abs_shift_l2_pixels"] == 0
            and pair["anonymous_case"] == readout["anonymous_case"]
            and pair["field_role"] == readout["field_role"]
            and pair["frozen_reader_directions"][FEATURE]
            == readout["features"][FEATURE]["direction"],
            "Archived same-field controls or sealed appearance directions changed",
        )
        expected = {}
        for role in ROLES:
            member = field["members"][role]
            original = pair["members"][role]
            lower, weights = exact_geometry(member)
            need = member["input_outward_l0_xyxy"]
            old_shift = readout["original_historical_evidence"]
            require(
                member["alias_private"]
                == original["alias_private"]
                == readout[f"{role}_tile"]
                and member["footprint_l0_xyxy"] == original["native_xyxy_private"]
                and [str(fraction) for fraction in weights] == expected_weights
                and member["full_context_eligible"]
                == (e440.intersection(need, cached) == tuple(need))
                and original["original_centered_evidence"]
                == old_shift[f"{role}_centered_evidence"]
                and original["original_singleton_affine_shift"]
                == old_shift[f"{role}_singleton_affine_shift"]
                and original["original_cm5_cancer"] > 0.90
                and (original["original_cm5_epithelial"] <= 0.50) == (role == "target"),
                "Original coordinate, archived mask or selected affine evidence differs",
            )
            expected[role] = {
                "member": member,
                "lower": lower,
                "original_selection_only": {
                    name: original[name]
                    for name in (
                        "original_cm5_cancer",
                        "original_cm5_epithelial",
                        "original_centered_evidence",
                        "original_singleton_affine_shift",
                    )
                },
            }
        bindings.append(
            {
                "pair_id": f"P{index:02d}",
                "anonymous_case": pair["anonymous_case"],
                "field_role": pair["field_role"],
                "source": source,
                "original_members": expected,
                "reader_direction": pair["frozen_reader_directions"][FEATURE],
            }
        )
    slots = [
        slot["member"] for row in bindings for slot in row["original_members"].values()
    ]
    require(
        len({slot["alias_private"] for slot in slots}) == 24
        and sum(slot["full_context_eligible"] for slot in slots) == 18
        and {
            slot["alias_private"] for slot in slots if not slot["full_context_eligible"]
        }
        == set(required_recovery),
        "Original 18 archived and six recovered score slots changed",
    )
    e435_lock = e435.read(
        REPORT / "e435-distilled-beetle-native-readout-lock.json", E435_LOCK_SHA
    )
    compatibility = e435.read(
        REPORT / "e432-distilled-beetle-learned-compatibility.json", E432_SHA
    )
    model_lock = e435.read(
        REPORT / "e432-distilled-beetle-learned-compatibility-lock.json", E432_LOCK_SHA
    )
    require(
        compatibility[
            "independent_exact_repeated_loaded_tensor_and_probability_digests"
        ]
        and [
            row["private_receipt_sha256"]
            for row in compatibility["independent_learned_processes"]
        ]
        == [e435_lock["pins"][f"e432_owner_{tag}"] for tag in ("first", "repeat")],
        "E432 source and two learned runtime proofs changed",
    )
    return bindings, required_recovery, weights, e435_lock["pins"], model_lock


def recovery(args, needed):
    e435.owner(args.e440_root, directory=True)
    completion = e435.read(
        REPORT / "e440-project-beetle-context-margin-result.json", E440_RESULT_SHA
    )
    receipt = private(args.e440_root / "receipt.private.json", E440_RECEIPT_SHA)
    accounts = receipt["counts"]
    members = {row["original_member_alias_private"]: row for row in receipt["members"]}
    require(
        receipt["experiment"] == "E440"
        and receipt["exact_scope_sha256"] == e440.PLAN_SHA
        and completion["owner_receipt_sha256"] == E440_RECEIPT_SHA
        and completion["fixed_pair_support_after_restoration"]
        == {"complete_members": 24, "complete_pairs": 12}
        and receipt["worker_sha256"] == E440_WORKER_SHA
        and receipt["source_e420_handoff_sha256"] == e440.E420_HANDOFF_SHA
        and accounts["attempted_requests"] == accounts["verified_responses"] == 13
        and accounts["reserved_body_cap_bytes"] == e440.COMPRESSED_CAP
        and 0 < accounts["verified_body_bytes"] <= e440.COMPRESSED_CAP
        and accounts["registered_cached_overlap_pixels"] == e440.OVERLAP_PIXELS
        and accounts == completion["transport_counts"]
        and set(members) == set(needed)
        and len(receipt["members"]) == 6,
        "The E440 receipt does not verify all original recovered context",
    )
    result = {}
    response_bytes = 0
    for alias, recovered in members.items():
        plan = needed[alias]
        entries = recovered["verified_regions"]
        require(
            recovered["complete_rgb_filename"] == f"{plan['member_id']}.rgb.npy"
            and recovered["member_id"] == plan["member_id"]
            and recovered["source_field_id"] == plan["source_field_id"]
            and recovered["source_l0_xyxy"]
            == plan["verified_source_request_coverage_xyxy"]
            and recovered["original_cm5_native_xyxy"]
            == plan["original_896_footprint_native_xyxy"]
            and recovered["exact_1um_patch_lower_xy_um_fraction"]
            == plan["unchanged_448_input_lower_um_fraction"]
            and recovered["source_rgb_shape_yx3"] == [1846, 1846, 3]
            and recovered["verified_cached_context_pixel_parity"]
            and len(entries) == len(plan["chunks"]),
            "A restored array does not bind to its original footprint and context",
        )
        for checked, planned in zip(entries, plan["chunks"], strict=True):
            require(
                checked["chunk_id"] == planned["chunk_id"]
                and checked["compared_exact_cached_pixels"]
                == planned["independent_exact_overlap_px2"]
                and checked["nominal_placement_unique_in_native_radius_2"]
                and 0 < checked["body_bytes"] <= planned["compressed_png_body_byte_cap"]
                and len(bytes.fromhex(checked["response_sha256"])) == 32,
                "Exact response, receipt cap or native registration changed",
            )
            response_bytes += checked["body_bytes"]
        e435.owner(args.e440_root / recovered["complete_rgb_filename"])
        result[alias] = recovered
    require(
        response_bytes == accounts["verified_body_bytes"]
        and {p.name for p in args.e440_root.iterdir()}
        == {
            "receipt.private.json",
            *(item["complete_rgb_filename"] for item in members.values()),
        },
        "Unexpected restored data or response byte inventory",
    )
    return result


def footprint_stats(raw, weights):
    require(
        e435.valid_probability(raw),
        "The author probability output changed shape or contract",
    )
    indices = slice(115, 333)
    sub = raw[indices, indices]
    wins = sub.argmax(axis=-1)
    edge = weights[115]
    interior = np.bincount(wins[1:-1, 1:-1].ravel(), minlength=5)
    side = np.bincount(
        np.concatenate((wins[[0, -1], 1:-1].ravel(), wins[1:-1, [0, -1]].ravel())),
        minlength=5,
    )
    corners = np.bincount(wins[np.ix_([0, -1], [0, -1])].ravel(), minlength=5)
    areas = [
        int(a) + edge * int(b) + edge**2 * int(c)
        for a, b, c in zip(interior, side, corners, strict=True)
    ]
    total = sum(weights) ** 2
    require(
        sum(areas) == total == (896 * PITCH) ** 2,
        "Unchanged footprint exact raw area did not close",
    )
    axis = np.asarray(list(map(float, weights[115:333])), dtype=np.float64)
    means = np.einsum("i,ijc,j->c", axis, sub, axis, dtype=np.float64) / float(total)
    require(abs(sum(means) - 1) < 1e-6, "Area-weighted soft channel mass did not close")
    top = (areas[2] + areas[3]) / total
    return {
        "footprint_nominal_area_um2_fraction": str(total),
        "area_weighted_mean_by_channel": dict(
            zip(e435.CHANNELS, means.tolist(), strict=True)
        ),
        "area_weighted_mean_p_nie_plus_ie": float(means[2] + means[3]),
        "raw_top_class_area_um2_fractions": dict(
            zip(e435.CHANNELS, map(str, areas), strict=True)
        ),
        "raw_top_epithelial_share_exact_fraction": str(top),
        "raw_top_epithelial_share": float(top),
    }


def direction(value):
    return "higher" if value > 0 else "lower" if value < 0 else "tie"


def reduce_pair(pair, by_role):
    target, comparator = [by_role[role] for role in ROLES]
    change = (
        target["area_weighted_mean_p_nie_plus_ie"]
        - comparator["area_weighted_mean_p_nie_plus_ie"]
    )
    top = Fraction(target["raw_top_epithelial_share_exact_fraction"]) - Fraction(
        comparator["raw_top_epithelial_share_exact_fraction"]
    )
    return {
        key: pair[key]
        for key in ("pair_id", "anonymous_case", "field_role", "reader_direction")
    } | {
        "members": by_role,
        "p_nie_plus_ie_target_minus_comparator": change,
        "raw_top_epithelial_target_minus_comparator_exact_fraction": str(top),
        "raw_top_epithelial_target_minus_comparator": float(top),
        "soft_target_minus_comparator_direction": direction(change),
        "raw_top_target_minus_comparator_direction": direction(top),
    }


def input_context(args, pair, member, restored, opened):
    source = pair["source"]
    if member["full_context_eligible"]:
        field = source["field_id"]
        if field not in opened:
            archived = {
                "cached_rgb_owner_only_path": source["canonical_rgb_npy_path"],
                "cached_rgb_sha256": source["canonical_rgb_sha256"],
                "cached_field_l0_xyxy": source["canonical_l0_xyxy"],
            }
            raster, identity = e440.read_source(archived)
            opened[field] = (Path(archived["cached_rgb_owner_only_path"]), identity)
        else:
            path, identity = opened[field]
            require(
                e440.source_identity(path) == identity, "An E420 source array changed"
            )
            raster = np.load(path, mmap_mode="r", allow_pickle=False)
        exact = member["input_outward_l0_xyxy"]
        source_pixels = raster[e440.relative_slice(exact, source["canonical_l0_xyxy"])]
        digest = source["canonical_rgb_sha256"]
    else:
        recovered = restored[member["alias_private"]]
        require(
            recovered["cached_e420_rgb_sha256"] == source["canonical_rgb_sha256"],
            "Restored margin does not come from the original E420 image",
        )
        exact = recovered["source_l0_xyxy"]
        digest = recovered["complete_rgb_sha256"]
        path = args.e440_root / recovered["complete_rgb_filename"]
        source_pixels, _ = e440.read_source(
            {
                "cached_rgb_owner_only_path": str(path),
                "cached_rgb_sha256": digest,
                "cached_field_l0_xyxy": exact,
            }
        )
    require(
        source_pixels.shape == (1846, 1846, 3)
        and source_pixels.dtype == np.uint8
        and not source_pixels.flags.writeable,
        "Exact original centered uint8 source context could not be reconstituted",
    )
    return source_pixels, exact, digest


def score(args, checked, restored):
    bindings, _, weights, pins, model_lock = checked
    out = args.out
    e435.owner(out.parent, directory=True)
    require(
        not out.exists() and not out.is_symlink(),
        "Use a fresh private E441 score directory",
    )
    model, torch = e435.load_model(args, pins, model_lock)
    out.mkdir(mode=0o700)
    (out / "raw").mkdir(mode=0o700)
    run = {"out": out, "model": model, "torch": torch, "slots": {}}
    opened = {}
    pairs = []
    for pair in bindings:
        by_role = {}
        for role in ROLES:
            row = pair["original_members"][role]
            member = row["member"]
            rgb, exact, source_digest = input_context(
                args, pair, member, restored, opened
            )
            slot = f"{pair['pair_id']}-{role}"
            raw = e435.score(
                run,
                slot,
                rgb,
                PITCH,
                row["lower"],
                tuple(exact[:2]),
                {
                    "source_context_sha256": source_digest,
                    "source_outward_l0_xyxy": exact,
                    "original_896_footprint_l0_xyxy": member["footprint_l0_xyxy"],
                    "original_private_alias": member["alias_private"],
                    "cached_or_restored": "E420"
                    if member["full_context_eligible"]
                    else "E440",
                    "selection_evidence_only": row["original_selection_only"],
                },
            )
            require(
                raw is not None,
                "A frozen exact authored forward did not produce usable raw probabilities",
            )
            by_role[role] = footprint_stats(raw, weights)
        pairs.append(reduce_pair(pair, by_role))
    for path, identity in opened.values():
        require(
            e440.source_identity(path) == identity,
            "An archived E420 source changed during inference",
        )
    require(
        len(pairs) == 12 and len(run["slots"]) == 24,
        "Original all-pair analysis is incomplete",
    )
    reduced = {
        "experiment": "E441",
        "original_member_count": 24,
        "original_pair_count": 12,
        "no_threshold_fit_or_assay_claim": True,
        "pairs": pairs,
        "appearance_direction_counts": {},
    }
    directions = ("higher", "lower", "tie", "unknown")
    for score_key in (
        "soft_target_minus_comparator_direction",
        "raw_top_target_minus_comparator_direction",
    ):
        table = Counter((row["reader_direction"], row[score_key]) for row in pairs)
        reduced["appearance_direction_counts"][score_key] = {
            label: {call: table[label, call] for call in directions}
            for label in directions
        }
    reduced_sha = e435.write(out / "reduction.private.json", reduced)
    e435.write(
        out / "score-receipt.private.json",
        {
            "experiment": "E441",
            "worker_sha256": e440.sha_file(__file__),
            "original_e439_plan_sha256": e440.E439_SHA,
            "original_e430_paired_readout_sha256": E430_SHA,
            "original_e434_plan_sha256": E434_SHA,
            "original_e420_handoff_sha256": e440.E420_HANDOFF_SHA,
            "verified_e440_recovery_receipt_sha256": E440_RECEIPT_SHA,
            "strict_e432_assigned_tensor_digest": pins[
                "e432_strict_assigned_tensor_digest"
            ],
            "raw_probability_axis_order": "y,x,channel",
            "channel_order": list(e435.CHANNELS),
            "threads": [4, 1],
            "slots": run["slots"],
            "reduction_sha256": reduced_sha,
        },
    )


def parity(args):
    require(
        args.first.resolve() != args.repeat.resolve(),
        "Use two independent run directories",
    )
    replays = []
    slot_names = {f"P{i:02d}-{role}" for i in range(1, 13) for role in ROLES}
    for path in (args.first, args.repeat):
        e435.owner(path, directory=True)
        e435.owner(path / "raw", directory=True)
        receipt_path = path / "score-receipt.private.json"
        e435.owner(receipt_path)
        receipt_bytes = receipt_path.read_bytes()
        recorded = json.loads(receipt_bytes)
        require(
            recorded["worker_sha256"] == e440.sha_file(__file__)
            and recorded["verified_e440_recovery_receipt_sha256"] == E440_RECEIPT_SHA
            and set(recorded["slots"]) == slot_names
            and {p.name for p in (path / "raw").iterdir()}
            == {f"{s}.npy" for s in slot_names},
            "Run provenance differs or exact raw score inventory is incomplete",
        )
        reduced = e435.read(
            path / "reduction.private.json", recorded["reduction_sha256"], private=True
        )
        for slot, row in recorded["slots"].items():
            name = f"raw/{slot}.npy"
            require(
                row["state"] == "scored" and row["raw_file"] == name,
                "Original raw slot unavailable",
            )
            raw = np.load(
                e435.exact(path / name, row["raw_file_sha256"], private=True),
                allow_pickle=False,
            )
            require(
                e435.valid_probability(raw)
                and e435.tensor_sha(raw) == row["raw_probability_sha256"],
                "Owner-only raw array byte provenance changed",
            )
        replays.append((receipt_bytes, reduced))
    require(
        replays[0] == replays[1],
        "Author runs did not reproduce raw probabilities or reduced results exactly",
    )
    receipt_bytes, reduced = replays[0]
    e435.write(
        args.out,
        {
            **reduced,
            "independent_exact_equal_raw_and_reduced_replays": True,
            "verified_e440_recovery_receipt_sha256": E440_RECEIPT_SHA,
            "identical_raw_receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
        },
    )


def synthetic():
    center = (925, 926)
    lower = tuple(value * PITCH - 224 for value in center)
    roi = [2, 3, 1848, 1849]
    footprint = [477, 478, 1373, 1374]
    nominal = {
        "footprint_l0_xyxy": footprint,
        "input_lower_xy_um_fraction": list(map(str, lower)),
        "input_outward_l0_xyxy": roi,
    }
    _, weights = exact_geometry(nominal)
    e440.expect_failure(
        lambda: exact_geometry(
            {**nominal, "input_outward_l0_xyxy": [1, 3, 1847, 1849]}
        ),
        "synthetic single native-pixel context shift",
    )
    yy, xx = np.indices((1846, 1846), dtype=np.int32)
    raster = np.stack(
        ((7 * xx + 17 * yy) % 251, (11 * xx + 13 * yy) % 253, (13 * xx + 7 * yy) % 255),
        -1,
    ).astype(np.uint8)
    resampled = e435.exact_rgb(raster, PITCH, lower, source_native_xy=tuple(roi[:2]))
    require(
        resampled.shape == (448, 448, 3), "Exact source-to-author output shape changed"
    )
    for x, y in ((0, 0), (447, 447), (0, 447), (447, 0), (222, 113), (119, 318)):
        left, upper = lower[0] + x, lower[1] + y
        total = [Fraction() for _ in range(3)]
        for sy in range(math.floor(upper / PITCH), math.ceil((upper + 1) / PITCH)):
            wy = max(
                Fraction(), min((sy + 1) * PITCH, upper + 1) - max(sy * PITCH, upper)
            )
            for sx in range(math.floor(left / PITCH), math.ceil((left + 1) / PITCH)):
                wx = max(
                    Fraction(), min((sx + 1) * PITCH, left + 1) - max(sx * PITCH, left)
                )
                for i, value in enumerate(raster[sy - roi[1], sx - roi[0]]):
                    total[i] += wx * wy * int(value)
        require(
            resampled[y, x].tolist() == [math.floor(m + Fraction(1, 2)) for m in total],
            "Independent exact physical source averaging differs",
        )
    raw = np.zeros((448, 448, 5), np.float32)
    raw[..., 0] = 1
    raw[115:333, 115:333] = [0, 0, 0.5, 0.5, 0]
    raw[115, 115] = [0, 1, 0, 0, 0]
    stat = footprint_stats(raw, weights)
    corner = weights[115] ** 2
    total = (896 * PITCH) ** 2
    require(
        stat["raw_top_class_area_um2_fractions"]["Other"] == str(corner)
        and stat["raw_top_class_area_um2_fractions"]["NIE"] == str(total - corner)
        and stat["raw_top_class_area_um2_fractions"]["IE"] == "0"
        and stat["raw_top_epithelial_share_exact_fraction"]
        == str((total - corner) / total)
        and math.isclose(
            stat["area_weighted_mean_p_nie_plus_ie"], float((total - corner) / total)
        ),
        "Exact fractional corner support or raw argmax tie convention differs",
    )
    raw[115, 115] = [0, 0, 1, 0, 0]
    paired = reduce_pair(
        {
            "pair_id": "P00",
            "anonymous_case": "synthetic",
            "field_role": "fixture",
            "reader_direction": "unknown",
        },
        {"target": stat, "comparator": footprint_stats(raw, weights)},
    )
    require(
        paired["reader_direction"] == "unknown"
        and paired["raw_top_target_minus_comparator_direction"] == "lower"
        and paired["raw_top_epithelial_target_minus_comparator_exact_fraction"]
        == str(-corner / total),
        "Target minus comparator or sealed unknown ordinal handling changed",
    )
    return {
        "synthetic_genuine_1846_native_to_authored_448_nominal_grid": True,
        "independent_six_output_rgb_integrals_exact_with_half_up_rounding": True,
        "synthetic_offset_by_one_native_pixel_rejected": True,
        "exact_original_fractional_footprint_area_and_raw_argmax_ties": True,
        "paired_signed_area_delta_and_unknown_ordinal_preserved": True,
        "real_rgb_weights_and_raw_scores_opened": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare = modes.add_parser("prepare")
    run = modes.add_parser("authorized-local")
    compare = modes.add_parser("compare")
    for mode in (prepare, run):
        mode.add_argument("--e440-plan", type=Path, dest="plan", required=True)
        for name in (
            "e439-plan",
            "e420-handoff",
            "e420-request-plan",
            "e434-plan",
            "e430-pair-readout",
            "e440-root",
        ):
            mode.add_argument(f"--{name}", type=Path, required=True)
    for name in ("e432-stage", "e431-runtime"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--authorization", choices=[AUTH], required=True)
    for mode in (run, compare):
        mode.add_argument("--out", type=Path, required=True)
    compare.add_argument("--first", type=Path, required=True)
    compare.add_argument("--repeat", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "compare":
        parity(args)
        return
    checked = metadata(args)
    restored = recovery(args, checked[1])
    if args.mode == "authorized-local":
        score(args, checked, restored)
    else:
        print(
            json.dumps(
                {
                    "experiment": "E441",
                    "worker_sha256": e440.sha_file(__file__),
                    "verified_original_pairs": len(checked[0]),
                    "verified_24_fixed_slots": True,
                    "planned_archived_members": 18,
                    "exact_mandatory_recovered_members": len(checked[1]),
                    "verified_e440_recovery_receipt_sha256": E440_RECEIPT_SHA,
                    "registered_case_rgb_resampling_and_checkpoint_bodies_not_opened": True,
                    "synthetic_fixtures": synthetic(),
                },
                sort_keys=True,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
