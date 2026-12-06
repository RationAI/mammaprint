"""Freeze provisional E499 fields from verified ranks before local tissue review."""

import argparse
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocessing.slide_statistics import file_digest
from scripts.ml import select_e499_blinded_he_pairs as pairing
from scripts.ml.replay_e499_l1_fold_heads import TRANCHE_SHA, owner_stat
from scripts.ml.replay_e499_pair1_tile_bags import (
    GEOMETRY_SHA,
    LAYOUT_SHA,
    SUPPORT_SHA,
    read_proof,
    sealed_stream,
)


RANK_SHA = "4cdf647c7e072e6baa2b6051cede1a2c5283ce1d508911fea77c42cc4cdcd5f6"
REPLAY_SHA = "9d1f4076ed5396142e2b9ef9248973c35c80afe147729e5ae6471e77da8fae15"
CORE = 224
CONTEXT = 448
WITNESS = 120
ROLES = ("low", "high")
SLOTS = (1, 2)


def best_disjoint_pair(xy, low_to_high, eligible):
    """Use full-bag ordinal ranks. A tie favors the lower first endpoint."""
    kept = np.flatnonzero(eligible[low_to_high])
    best = None
    best_gap = 0
    for i, low in enumerate(kept[:-1]):
        if kept[-1] - low <= best_gap:
            break
        upper = kept[i + 1 :]
        differences = np.abs(xy[low_to_high[upper]] - xy[low_to_high[low]])
        disjoint = np.flatnonzero((differences >= CONTEXT).any(axis=1))
        if len(disjoint):
            high = upper[disjoint[-1]]
            if high - low > best_gap:
                best = (int(low), int(high))
                best_gap = high - low
    return best


def request_box(level, xyxy, side):
    x0, y0, x1, y1 = map(int, xyxy)
    if not (x0 >= 0 and y0 >= 0 and x1 - x0 == side and y1 - y0 == side):
        raise ValueError("A fixed crop falls outside its declared rectangle")
    return {
        "level": level,
        "xyxy_in_level_coordinates": [x0, y0, x1, y1],
        "expected_png_xy": [side, side],
        "maximum_body_bytes": 3 * side**2 + 65_536,
    }


def field(role, rank, xy, limit_l0):
    x, y = map(int, xy)
    center_x, center_y = x + CORE // 2, y + CORE // 2
    halo = CONTEXT // 2
    half_witness = WITNESS // 2
    l0 = request_box(
        0,
        [
            2 * (center_x - halo),
            2 * (center_y - halo),
            2 * (center_x + halo),
            2 * (center_y + halo),
        ],
        2 * CONTEXT,
    )
    if np.any(np.asarray(l0["xyxy_in_level_coordinates"][2:]) > limit_l0):
        raise ValueError(
            "The nominal native context exceeds the verified native extent"
        )
    return {
        "rank_endpoint": role,
        "ordinal_rank_zero_based": rank,
        "original_L1_tile_xyxy": [x, y, x + CORE, y + CORE],
        "native_context": l0,
        "L1_centered_registration_witness": request_box(
            1,
            [
                center_x - half_witness,
                center_y - half_witness,
                center_x + half_witness,
                center_y + half_witness,
            ],
            WITNESS,
        ),
        "archived_center_tissue_projection": {
            "exact_original_L1_row_xy": [x, y],
            "required_encoders": ["h_optimus_1", "virchow2"],
            "prior_range_layout_sha256": LAYOUT_SHA,
            "prior_projection_receipt_sha256": SUPPORT_SHA,
            "center_box_side_L1_px": 112,
            "nominated_row_values_verified": False,
        },
        "native_registration_verified": False,
        "local_tissue_support_verified": False,
        "eligible_to_view": None,
    }


def slot_nomination(slot, arrays, member, proof):
    xy = arrays[f"slot_{slot}_xy"]
    order = arrays[f"slot_{slot}_low_to_high"]
    eligible = arrays[f"slot_{slot}_context_448_in_bounds"]
    geo = proof["geometry"]
    expected_n = member["owner_candidate"]["fcos_manifest_tile_count"]
    l0 = np.asarray(geo["native_l0_extent_px"], dtype=np.int64)
    l1 = np.minimum(np.asarray(geo["native_l1_extent_px"], dtype=np.int64), l0 // 2)
    if (
        not 0 < expected_n <= 3000
        or xy.shape != (expected_n, 2)
        or xy.dtype != np.int64
        or (xy < 0).any()
        or len(np.unique(xy, axis=0)) != expected_n
        or order.shape != (expected_n,)
        or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order), np.arange(expected_n))
        or eligible.shape != (expected_n,)
        or eligible.dtype != np.bool_
        or not np.array_equal(eligible, ((xy >= 112) & (xy + 336 <= l1)).all(axis=1))
        or proof["provisional_slot"] != slot
        or not geo["original_grid_extent_pitch_verified"]
        or geo["original_origin_orientation_and_field_registration_verified"]
        or geo["native_l1_downsample"] != 2
        or member["status"] != "provisional_probe_only"
    ):
        raise ValueError("The original rank, tile or native geometry contract differs")
    selected = best_disjoint_pair(xy, order, eligible)
    return {
        "slot": slot,
        "source_locator": member["wsi_source_locator"],
        "native_source_metadata_sha256": geo["source_metadata_sha256"],
        "nomination_status": "frozen_pending_support"
        if selected
        else "abstain_no_disjoint_in_bounds_pair",
        "fields": [
            field(role, rank, xy[order[rank]], l0)
            for role, rank in zip(ROLES, selected, strict=True)
        ]
        if selected
        else [],
    }


def run(sources, output):
    owner_stat(output.parent, 0o700, stat.S_ISDIR)
    if output.exists() or output.is_symlink():
        raise ValueError("Supply an unused owner-only output")
    tranche = read_proof(sources["tranche"], TRANCHE_SHA)
    geometry = read_proof(sources["native_geometry"], GEOMETRY_SHA)
    replay = read_proof(sources["bag_receipt"], REPLAY_SHA)
    pair = tranche["records"][0]
    if (
        tranche["experiment"] != "E499"
        or geometry["scope_sha256"] != TRANCHE_SHA
        or pair["provisional_pair"] != 1
        or [member["role"] for member in pair["files"]] != list(pairing.ROLES)
        or replay["owner_ranks_sha256"] != RANK_SHA
        or replay["complete_bags_replayed_and_means_bitwise_verified"] != 4
        or replay["origin_orientation_registration_verified"]
        or replay["full_core_or_context_tissue_support_verified"]
        or replay["candidate_fields_selected_for_viewing"] != 0
    ):
        raise ValueError("The frozen numerical replay or provisional pair differs")
    with (
        sealed_stream(sources["ranks"], RANK_SHA, 151_634) as stream,
        np.load(stream, allow_pickle=False) as arrays,
    ):
        expected = {
            f"slot_{slot}_{name}"
            for slot in SLOTS
            for name in ("xy", "low_to_high", "context_448_in_bounds")
        }
        if set(arrays.files) != expected or len(arrays.files) != len(expected):
            raise ValueError("Unexpected tile rank array layout")
        slots = [
            slot_nomination(
                slot, arrays, pair["files"][i], geometry["provisional_slots"][i]
            )
            for i, slot in enumerate(SLOTS)
        ]
    fields = [row for slot in slots for row in slot["fields"]]
    body_cap = sum(
        row[key]["maximum_body_bytes"]
        for row in fields
        for key in ("native_context", "L1_centered_registration_witness")
    )
    proof_hashes = {
        "rank_bundle": RANK_SHA,
        "bag_replay_receipt": REPLAY_SHA,
        "provisional_tranche": TRANCHE_SHA,
        "native_geometry": GEOMETRY_SHA,
        "parquet_layout": LAYOUT_SHA,
        "prior_center_tissue_projection": SUPPORT_SHA,
        "nomination_worker": file_digest(Path(__file__)),
    }
    owner = {
        "experiment": "E499",
        "provisional_pair": 1,
        "slots": slots,
        "source_sha256": proof_hashes,
        "selection_rule": "maximum full-bag ordinal-rank separation for disjoint in-bounds centered original L1 448 contexts; smaller low rank then higher high rank",
        "support_failure": "abstain on the frozen field or pair; do not select a replacement or rerank",
        "separately_reviewed_maximum_responses": 2 * len(fields),
        "separately_reviewed_maximum_body_bytes": body_cap,
    }
    public = {
        "experiment": "E499",
        "status": "provisional_pair1_nominations_frozen_before_support",
        "slides_considered": len(slots),
        "frozen_field_nominations": len(fields),
        "slides_without_disjoint_contexts": sum(not slot["fields"] for slot in slots),
        "separately_reviewed_maximum_responses": 2 * len(fields),
        "separately_reviewed_maximum_body_bytes": body_cap,
        "responses_attempted": 0,
        "fields_eligible_for_viewing": 0,
        "source_sha256": proof_hashes,
        "owner_nominations_sha256": pairing.sha(pairing.encode(owner)),
    }
    with TemporaryDirectory(prefix=".e499-nominations-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        pairing.write_owner(stage / "nominations.private.json", owner)
        pairing.write_owner(stage / "receipt.json", public)
        if output.exists() or output.is_symlink():
            raise FileExistsError("Output appeared during owner-only staging")
        stage.rename(output)
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("tranche", "native_geometry", "bag_receipt", "ranks")
    for name in (*names, "output"):
        parser.add_argument(f"--{name.replace('_', '-')}", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        receipt = run({key: getattr(args, key) for key in names}, args.output)
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        parser.exit(
            2, "E499 nomination stopped at an input, geometry or output gate.\n"
        )
    print(pairing.encode(receipt).decode(), end="")


if __name__ == "__main__":
    main()
