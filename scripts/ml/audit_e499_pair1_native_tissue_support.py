#!/usr/bin/env python3
"""Verify fixed E499 pair-1 support using only sealed local tissue rasters."""

import argparse
import hashlib
import io
import json
import math
import os
import re
import stat
import sys
from contextlib import ExitStack
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import tifffile
import zarr

from scripts.ml import audit_e496_tiff_production_masks as e496
from scripts.ml import audit_e502_dual_lossless_native_area as e502
from scripts.ml.audit_e479_production_qc_report import AuditError


ROOT = Path(__file__).resolve().parents[2] / "outputs/mask-error-driven-loop-20261205"
PROTOCOL_PATH = ROOT / "e499-pair1-native-tissue-support-protocol.json"
PROTOCOL_SHA = "77e07d3f7fe86ede77cff824e3c0e7155f39cf70246b763f3d28627417ed6184"
OWNED = Path("/private/tmp/e499-provisional-eligibility.P4i1ttAH")
NOMINATIONS = Path(
    "/private/tmp/e499-pair1-nominations.551la5fu/first/nominations.private.json"
)
SLOTS = (1, 2)
SHIFTS = tuple(product((-1, 0, 1), repeat=2))
ROWS = 3000
DTYPE = np.dtype([("x", "<i8"), ("y", "<i8"), ("tissue_overlap", "<f8")])
LAYOUT_SHA = "c350c0716e5c89f3b33aadf67eb9f548cae912f3927092e52f5745a4937d8549"
SUPPORT_SHA = "244849d7f821e97b5d6acf2c0a8eb87819838926332306d78a1fc10b04f52c40"


def owner(path, kind, mode):
    value = path.lstat()
    if (
        not kind(value.st_mode)
        or value.st_uid != os.getuid()
        or stat.S_IMODE(value.st_mode) != mode
    ):
        raise AuditError("owner_only_input_type_permission_or_ownership_changed")
    return value.st_size


def read_owner(path, sha, limit):
    owner(path.parent, stat.S_ISDIR, 0o700)
    if not re.fullmatch(r"[a-f0-9]{64}", sha):
        raise AuditError("expected_exact_source_sha256")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        length = owner(path, stat.S_ISREG, 0o600)
        if not 0 < length <= limit:
            raise AuditError("owner_source_length_outside_declared_read")
        raw = stream.read(length + 1)
    if len(raw) != length or hashlib.sha256(raw).hexdigest() != sha:
        raise AuditError("owner_source_changed_from_verified_receipt")
    return raw


def fixed_scope():
    frozen = e502.pinned_document(PROTOCOL_PATH, PROTOCOL_SHA)["frozen_inputs"]
    nominations = json.loads(
        read_owner(NOMINATIONS, frozen["nominations_sha256"], 10_000)
    )
    scope = json.loads(
        read_owner(OWNED / "scope.private.json", frozen["scope_sha256"], 16_000)
    )
    metadata = json.loads(
        read_owner(
            OWNED / "pair1-tissue-metadata/tissue-geometry.private.json",
            frozen["native_tissue_geometry_and_HEAD_sha256"],
            4096,
        )
    )
    wsi = json.loads(
        read_owner(
            OWNED / "native-metadata/geometry.private.json",
            frozen["native_wsi_geometry_sha256"],
            20_000,
        )
    )
    original_config = e502.pinned_document(
        ROOT / "e499-original-l1-tissue-config-receipt.json",
        frozen["original_l1_tissue_config_receipt_sha256"],
    )
    if (
        any(
            document["experiment"] != "E499"
            for document in (nominations, scope, metadata, wsi, original_config)
        )
        or nominations["provisional_pair"] != 1
        or metadata["provisional_pair"] != 1
        or metadata["scope_sha256"] != frozen["scope_sha256"]
        or metadata["previous_geometry_sha256"] != frozen["native_wsi_geometry_sha256"]
        or wsi["scope_sha256"] != frozen["scope_sha256"]
        or original_config["tissue_artifact_run"]
        != frozen["original_tissue_output_run"]
        or original_config["status"] != "exact_raw_l1_tissue_artifact_bound"
        or [original_config[key] for key in ("resolved_stride_px", "resolved_tile_px")]
        != [112, 224]
    ):
        raise AuditError("frozen_l1_namespace_or_tissue_provenance_mismatch")
    pair = scope["records"][0]
    metas = metadata["provisional_slots"]
    if (
        pair["provisional_pair"] != 1
        or len(pair["files"]) != 2
        or tuple(row["slot"] for row in nominations["slots"]) != SLOTS
        or tuple(row["provisional_slot"] for row in metas) != SLOTS
    ):
        raise AuditError("scope_contains_unexpected_pair_or_field_slots")
    records = {}
    for slot, member, nomination, native, meta in zip(
        SLOTS,
        pair["files"],
        nominations["slots"],
        wsi["provisional_slots"][:2],
        metas,
        strict=True,
    ):
        geom = native["geometry"]
        l3 = meta["source_native_L3"]
        l1 = member["fcos_original_L1_geometry"]
        head = meta["tissue_HEAD"]
        l1_pitch = tuple(Fraction(str(l1[key])) for key in ("mpp_x", "mpp_y"))
        author_pitch = tuple(Fraction(x) for x in l3["native_l3_pitch_um_xy"])
        if (
            member["status"] != "provisional_probe_only"
            or nomination["nomination_status"] != "frozen_pending_support"
            or member["wsi_source_locator"] != nomination["source_locator"]
            or not geom["original_grid_extent_pitch_verified"]
            or geom["source_metadata_sha256"]
            != nomination["native_source_metadata_sha256"]
            or l3["fresh_native_WSI_metadata_sha256"] != geom["source_metadata_sha256"]
            or not l3["native_l0_l1_identity_geometry_reproduced"]
            or not l3["same_metadata_body_sha256_as_prior"]
            or geom["native_l1_downsample"] != 2
            or l3["native_l3_downsample"] != 8
            or [
                l1[k]
                for k in (
                    "level",
                    "downsample",
                    "grid_origin_x",
                    "grid_origin_y",
                    "stride_x",
                    "stride_y",
                    "tile_extent_x",
                    "tile_extent_y",
                )
            ]
            != [1, 2, 0, 0, 112, 112, 224, 224]
            or [l1["extent_x"], l1["extent_y"]] != geom["native_l1_extent_px"]
            or not all(a * 4 == b for a, b in zip(l1_pitch, author_pitch, strict=True))
            or [v // 8 for v in geom["native_l0_extent_px"]]
            != l3["native_l3_extent_px"]
            or head["status"] != 200
            or head["body_bytes_read"] != 0
            or head["declared_tiff_bytes"]
            != frozen["expected_original_tissue_tiff_bytes_by_slot"][str(slot)]
            or head["mime"] != "image/tiff"
            or len(nomination["fields"]) != 2
        ):
            raise AuditError("source_or_archived_actual_l1_physical_geometry_changed")
        records[slot] = {
            "fields": nomination["fields"],
            "l1_pitch": l1_pitch,
            "author_pitch": author_pitch,
            "l1_extent": geom["native_l1_extent_px"],
            "l0_extent": geom["native_l0_extent_px"],
            "l3_extent": l3["native_l3_extent_px"],
            "head": head,
        }
    return frozen, records


def read_masks(directory, receipt_sha, frozen, records):
    receipt = json.loads(
        read_owner(directory / "staged.private.json", receipt_sha, 2048)
    )
    if (
        receipt["experiment"] != "E499"
        or receipt["provisional_pair"] != 1
        or receipt["metadata_sha256"]
        != frozen["native_tissue_geometry_and_HEAD_sha256"]
        or tuple(row["slot"] for row in receipt["objects"]) != SLOTS
    ):
        raise AuditError("staged_original_tissue_scope_mismatch")
    inputs = {}
    for row in receipt["objects"]:
        slot = row["slot"]
        name = f"slot-{slot}.tiff"
        head = records[slot]["head"]
        if (
            row["filename"] != name
            or row["bytes"] != head["declared_tiff_bytes"]
            or row["revision"] != head["revision_for_ifd"]
            or owner(directory / name, stat.S_ISREG, 0o600) != row["bytes"]
        ):
            raise AuditError("staged_original_tissue_slot_length_or_revision_mismatch")
        read_owner(directory / name, row["sha256"], row["bytes"])
        inputs[slot] = directory / name
    return inputs


def read_vectors(directory, receipt_sha, frozen):
    receipt = json.loads(
        read_owner(directory / "vectors.private.json", receipt_sha, 8192)
    )
    if (
        receipt["experiment"] != "E499"
        or receipt["provisional_pair"] != 1
        or receipt["scope_sha256"] != frozen["scope_sha256"]
        or receipt["nominations_sha256"] != frozen["nominations_sha256"]
        or receipt["tissue_metadata_sha256"]
        != frozen["native_tissue_geometry_and_HEAD_sha256"]
        or receipt["prior_exact_layouts_sha256"] != LAYOUT_SHA
        or receipt["prior_exact_support_sha256"] != SUPPORT_SHA
        or receipt["order"] != "x_then_y"
        or receipt["coordinate_origin"] != "original L1 upper-left tile pixels"
        or receipt["stored_tissue_window"] != "L1 [x+56,x+168) by [y+56,y+168)"
        or [tuple(field) for field in receipt["vectors_dtype"]] != DTYPE.descr
        or tuple(row["slot"] for row in receipt["slots"]) != SLOTS
    ):
        raise AuditError("frozen_archived_two_encoder_projection_receipt_mismatch")
    check = json.loads(
        read_owner(
            directory / "receipt.deidentified.json", receipt["aggregate_sha256"], 4096
        )
    )
    if (
        check["status"] != "exact_pair1_vectors_verified"
        or check["exact_equal_center_tissue_rows"] != 2 * ROWS
        or check["nominated_centers_in_both_encoders"] != 4
    ):
        raise AuditError("original_encoder_score_and_nomination_parity_receipt_missing")
    vectors = {}
    for row in receipt["slots"]:
        slot = row["slot"]
        name = f"slot-{slot:02d}.npy"
        if row["filename"] != name or row["rows"] != ROWS or row["shape"] != [ROWS]:
            raise AuditError("archived_projection_row_inventory_mismatch")
        raw = read_owner(directory / name, row["npy_sha256"], 80_000)
        if len(raw) != row["local_bytes"]:
            raise AuditError("archived_vector_local_size_mismatch")
        vector = np.load(io.BytesIO(raw), allow_pickle=False)
        if vector.dtype != DTYPE or vector.shape != (ROWS,):
            raise AuditError("archived_projection_dtype_or_shape_mismatch")
        vectors[slot] = vector
    return vectors


def checked_fields(record, xy):
    by_xy = {tuple(map(int, row)): i for i, row in enumerate(xy)}
    if (
        len(by_xy) != ROWS
        or not np.array_equal(np.lexsort((xy[:, 1], xy[:, 0])), np.arange(ROWS))
        or np.any(xy < 0)
        or np.any(xy % 112)
        or np.any(xy + 224 > np.asarray(record["l1_extent"]))
    ):
        raise AuditError("archived_coordinates_do_not_match_l1_grid")
    results = []
    for item in record["fields"]:
        x, y, x1, y1 = item["original_L1_tile_xyxy"]
        expected_native = [2 * (x - 112), 2 * (y - 112), 2 * (x + 336), 2 * (y + 336)]
        native = item["native_context"]
        if (
            (x, y) not in by_xy
            or (x1, y1) != (x + 224, y + 224)
            or native["level"] != 0
            or native["expected_png_xy"] != [896, 896]
            or native["xyxy_in_level_coordinates"] != expected_native
            or min(expected_native) < 0
            or any(
                value > n
                for value, n in zip(
                    expected_native[2:], record["l0_extent"], strict=True
                )
            )
            or item["archived_center_tissue_projection"]["exact_original_L1_row_xy"]
            != [x, y]
        ):
            raise AuditError("nominated_tile_or_l0_witness_is_outside_exact_archive")
        results.append((x, y, by_xy[(x, y)]))
    if len(results) != 2 or (
        abs(results[0][0] - results[1][0]) < 448
        and abs(results[0][1] - results[1][1]) < 448
    ):
        raise AuditError("original_nominated_contexts_are_not_disjoint")
    return results


def checked_dual_window(decoders, x, y, width, height):
    a, b = [decoder.window(x, y, width, height) for decoder in decoders]
    if not np.array_equal(a, b):
        raise AuditError("independent_lossless_decoders_disagree_in_supported_window")
    return a


def shifts(decoders, grid, starts, scores):
    mixed = (scores > 0) & (scores < 1)
    result = []
    for dx, dy in SHIFTS:
        matched = np.zeros(len(starts), dtype=bool)
        for i, (x, y) in enumerate(starts):
            x_end, y_end = int(x) + dx, int(y) + dy
            # A negative start is a fixed sensitivity crop, not a second fit.
            if (
                x_end < 0
                or y_end < 0
                or x_end + 28 > grid.width
                or y_end + 28 > grid.height
            ):
                continue
            tile = checked_dual_window(decoders, x_end, y_end, 28, 28)
            nzero = int(np.count_nonzero(tile == 0))
            matched[i] = 1.0 - nzero / tile.size == scores[i]
        # Report which nominally supported witnesses also had complete shifted support.
        eligible = (
            (starts[:, 0] + dx >= 0)
            & (starts[:, 1] + dy >= 0)
            & (starts[:, 0] + dx + 28 <= grid.width)
            & (starts[:, 1] + dy + 28 <= grid.height)
        )
        result.append(
            {
                "offset_xy_native": [dx, dy],
                "complete_archived_centers": int(np.count_nonzero(eligible)),
                "complete_mixed_archived_centers": int(
                    np.count_nonzero(eligible & mixed)
                ),
                "exact_complete_archived_centers": int(np.count_nonzero(matched)),
                "nonexact_complete_mixed_centers": int(
                    np.count_nonzero(eligible & mixed & ~matched)
                ),
            }
        )
    return result


def axis_intersection(lo, hi, l1_pitch, mask_pitch, limit, offset):
    left, right = lo * l1_pitch, hi * l1_pitch
    start = max(0, math.floor(left / mask_pitch) + offset)
    stop = min(limit, math.ceil(right / mask_pitch) + offset)
    weights = [
        min(right, (index - offset + 1) * mask_pitch)
        - max(left, (index - offset) * mask_pitch)
        for index in range(start, stop)
    ]
    if any(w <= 0 for w in weights):
        raise AuditError("nonpositive_rational_mask_overlap_weight")
    return start, weights


def footprint(decoders, grid, x, y, side, l1_pitch, mask_pitch, offset=(0, 0)):
    left, top = x + 112 - side // 2, y + 112 - side // 2
    xs, xweights = axis_intersection(
        left, left + side, l1_pitch[0], mask_pitch[0], grid.width, offset[0]
    )
    ys, yweights = axis_intersection(
        top, top + side, l1_pitch[1], mask_pitch[1], grid.height, offset[1]
    )
    total = side**2 * math.prod(l1_pitch)
    supported = sum(xweights) * sum(yweights)
    if supported > total:
        raise AuditError("rational_mask_support_overdraws_original_footprint")
    tissue = Fraction(0)
    if supported:
        native = checked_dual_window(decoders, xs, ys, len(xweights), len(yweights))
        xvalues, yvalues = (
            np.asarray(xweights, dtype=object),
            np.asarray(yweights, dtype=object),
        )
        tissue = sum(
            (
                wx
                * wy
                * int(np.count_nonzero(native[np.ix_(yvalues == wy, xvalues == wx)]))
            )
            for wx, wy in product(set(xweights), set(yweights))
        )
    if not 0 <= tissue <= supported:
        raise AuditError("rational_tissue_area_exceeds_supported_original_footprint")
    return total, supported, tissue


def summarize_footprint(total, supported, tissue):
    return {
        "footprint_um2": float(total),
        "supported_um2": float(supported),
        "tissue_um2": float(tissue),
        "complete": total == supported,
        "tissue_share_of_full_footprint": float(tissue / total)
        if supported == total
        else None,
        "tissue_share_of_supported_region": float(tissue / supported)
        if supported
        else None,
        "exact_tissue_um2_fraction": [tissue.numerator, tissue.denominator],
    }


def controls(x, y, index, xy, scores, pitch):
    dx, dy = xy[:, 0] - x, xy[:, 1] - y
    distance_sq = dx**2 + dy**2
    order = np.lexsort((xy[:, 1], xy[:, 0], distance_sq))
    fixed = {
        "mixed": order[(order != index) & (scores[order] > 0) & (scores[order] < 1)][
            :12
        ],
        "full": order[(order != index) & (scores[order] == 1)][:4],
    }
    return {
        kind: {
            "count": len(positions),
            "furthest_distance_l1_pixels": (
                math.sqrt(int(distance_sq[positions[-1]])) if len(positions) else None
            ),
            "furthest_distance_um": (
                math.sqrt(int(distance_sq[positions[-1]])) * float(pitch[0])
                if len(positions)
                else None
            ),
        }
        for kind, positions in fixed.items()
    }


def verify_slot(path, record, vector, result):
    xy = np.column_stack((vector["x"], vector["y"]))
    scores = vector["tissue_overlap"]
    if not np.all(np.isfinite(scores) & (scores > 0) & (scores <= 1)):
        raise AuditError("stored_center_scores_outside_expected_tissue_domain")
    fields = checked_fields(record, xy)
    l1_mpp = tuple(map(float, record["l1_pitch"]))
    with ExitStack() as stack:
        image = stack.enter_context(tifffile.TiffFile(path))
        page = image.pages[0]
        pitch = e496.first_ifd_pitch(page)
        if any(
            not math.isclose(float(tiff), float(author), rel_tol=1e-6)
            for tiff, author in zip(pitch, record["author_pitch"], strict=True)
        ):
            raise AuditError("first_ifd_tissue_scale_not_registered_to_author_l3")
        levels = len(image.series[0].levels)
        if not 1 <= levels <= 12:
            raise AuditError("unexpected_native_tissue_mask_pyramid")
        grid = e502.base_grid(
            image, record["l3_extent"], list(map(float, pitch)), levels
        )
        physical_gap_l1 = [
            l1 - 4 * l3
            for l1, l3 in zip(record["l1_extent"], record["l3_extent"], strict=True)
        ]
        if any(not 0 <= gap < 4 for gap in physical_gap_l1):
            raise AuditError("original_mask_extent_exceeds_author_native_source_canvas")
        decoders = (
            e502.EncodedRaster(path, stack, page, grid),
            e502.LibraryRaster(stack, page, grid),
        )
        starts, _ = e502.projected(xy, l1_mpp, grid, "tissue", [28, 28])
        author_starts, _ = e502.projected(
            xy, l1_mpp, replace(grid, pitch=record["author_pitch"]), "tissue", [28, 28]
        )
        if not np.array_equal(starts, author_starts):
            raise AuditError("author_and_ifd_projected_rounded_center_positions_differ")
        result["archived_center_replay"] = e502.overlap_proof(
            decoders, grid, "tissue", xy, l1_mpp, scores, [28, 28]
        )
        if not result["archived_center_replay"]["pass"]:
            raise AuditError(
                "nominal_lossless_tissue_center_replay_does_not_equal_original"
            )
        shift_report = shifts(decoders, grid, starts, scores)
        result["fixed_score_shifts"] = shift_report
        if not all(
            row["complete_mixed_archived_centers"] > 0
            and row["nonexact_complete_mixed_centers"] > 0
            for row in shift_report
            if row["offset_xy_native"] != [0, 0]
        ):
            raise AuditError(
                "archived_centers_do_not_distinguish_all_fixed_nonzero_shifts"
            )
        result["nominal_mask_registration_supported"] = True
        result["tiff_rational_pixel_size_um"] = [
            [v.numerator, v.denominator] for v in grid.pitch
        ]
        result["fields"] = []
        for ordinal, (x, y, index) in enumerate(fields, 1):
            row = {
                "field_ordinal": ordinal,
                "archived_center_tissue_share": float(scores[index]),
                "informative_controls": controls(
                    x, y, index, xy, scores, record["l1_pitch"]
                ),
                "native_h_and_e_registration_verified": False,
                "eligible_to_view": None,
            }
            for side in (224, 448):
                author = footprint(
                    decoders,
                    grid,
                    x,
                    y,
                    side,
                    record["l1_pitch"],
                    record["author_pitch"],
                )
                measured = footprint(
                    decoders, grid, x, y, side, record["l1_pitch"], grid.pitch
                )
                if author[0] != author[1] or measured[0] != measured[1]:
                    raise AuditError(
                        "fixed_field_outside_complete_native_tissue_physical_support"
                    )
                shifted = [
                    footprint(
                        decoders,
                        grid,
                        x,
                        y,
                        side,
                        record["l1_pitch"],
                        record["author_pitch"],
                        offset,
                    )
                    for offset in SHIFTS
                ]
                row[f"L1_{side}"] = {
                    "author_nominal": summarize_footprint(*author),
                    "tiff_rational_nominal": summarize_footprint(*measured),
                    "author_fixed_shift_sensitivity": [
                        {"offset_xy_native": list(offset), **summarize_footprint(*area)}
                        for offset, area in zip(SHIFTS, shifted, strict=True)
                    ],
                }
            result["fields"].append(row)


def make_summary(report):
    passed = [slot for slot in report["slots"] if slot["status"] == "passed"]
    fields = [field for slot in passed for field in slot["fields"]]
    result = {
        "experiment": "E499",
        "protocol_sha256": PROTOCOL_SHA,
        "provisional_pair": 1,
        "nominal_tissue_mask_registration_slots": sum(
            slot.get("nominal_mask_registration_supported", False)
            for slot in report["slots"]
        ),
        "fixed_nominations": 4,
        "full_224_and_448_tissue_support_verified": len(fields),
        "native_h_and_e_registration_verified": 0,
        "fields_eligible_for_viewing": 0,
        "status": "tissue_support_verified_viewing_unresolved"
        if len(fields) == 4
        else "frozen_support_abstained",
        "slot_abstention_reasons": [
            slot["reason"] for slot in report["slots"] if "reason" in slot
        ],
    }
    for side in (224, 448):
        label = f"L1_{side}"
        values = [
            field[label]["author_nominal"]["tissue_share_of_full_footprint"]
            for field in fields
        ]
        if values:
            result[label] = {
                "nominal_tissue_share_range": [min(values), max(values)],
                "maximum_within_slot_gap": max(
                    abs(
                        slot["fields"][0][label]["author_nominal"][
                            "tissue_share_of_full_footprint"
                        ]
                        - slot["fields"][1][label]["author_nominal"][
                            "tissue_share_of_full_footprint"
                        ]
                    )
                    for slot in passed
                ),
                "max_author_vs_tiff_rational_absolute_sensitivity": max(
                    abs(
                        field[label]["author_nominal"]["tissue_share_of_full_footprint"]
                        - field[label]["tiff_rational_nominal"][
                            "tissue_share_of_full_footprint"
                        ]
                    )
                    for field in fields
                ),
            }
    return result


def publish(output, report, public):
    owner(output.parent, stat.S_ISDIR, 0o700)
    if output.exists() or output.is_symlink():
        raise AuditError("support_output_must_be_new_owner_directory")
    with TemporaryDirectory(prefix=".e499-native-support-", dir=output.parent) as temp:
        stage = Path(temp) / "ready"
        stage.mkdir(mode=0o700)
        for name, value in (
            ("tissue-support.private.json", report),
            ("receipt.deidentified.json", public),
        ):
            (stage / name).write_text(
                json.dumps(value, indent=2, allow_nan=False) + "\n"
            )
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-only", action="store_true")
    for name in ("masks", "vectors", "output"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--masks-receipt-sha256")
    parser.add_argument("--vectors-receipt-sha256")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        frozen, records = fixed_scope()
        if args.scope_only:
            print(
                json.dumps(
                    {
                        "experiment": "E499",
                        "protocol_sha256": PROTOCOL_SHA,
                        "fixed_slots": 2,
                        "frozen_fields": 4,
                        "tiff_bytes_opened": 0,
                    },
                    indent=2,
                )
            )
            return 0
        required = (
            args.masks,
            args.vectors,
            args.output,
            args.masks_receipt_sha256,
            args.vectors_receipt_sha256,
        )
        if any(value is None for value in required):
            raise AuditError(
                "exact_staged_mask_and_archived_vector_custody_receipts_required"
            )
        masks = read_masks(args.masks, args.masks_receipt_sha256, frozen, records)
        vectors = read_vectors(args.vectors, args.vectors_receipt_sha256, frozen)
        e496.checked_ratiopath()
        report = {
            "experiment": "E499",
            "protocol_sha256": PROTOCOL_SHA,
            "provisional_pair": 1,
            "mask_receipt_sha256": args.masks_receipt_sha256,
            "vector_receipt_sha256": args.vectors_receipt_sha256,
            "slots": [],
        }
        with zarr.config.set({"async.concurrency": 2, "threading.max_workers": 2}):
            for slot in SLOTS:
                row = {"slot": slot}
                try:
                    verify_slot(masks[slot], records[slot], vectors[slot], row)
                    row["status"] = "passed"
                except AuditError as error:
                    row.update(status="abstained", reason=str(error))
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    ArithmeticError,
                    pa.ArrowException,
                ):
                    row.update(
                        status="abstained",
                        reason="original_mask_encoding_or_local_geometry_unavailable",
                    )
                report["slots"].append(row)
        public = make_summary(report)
        publish(args.output, report, public)
    except AuditError as error:
        print(
            json.dumps({"status": "abstained", "reason": str(error)}), file=sys.stderr
        )
        return 2
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
        print(
            json.dumps(
                {
                    "status": "abstained",
                    "reason": "unavailable_or_invalid_sealed_local_input",
                }
            ),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(public, indent=2))
    return 0 if public["full_224_and_448_tissue_support_verified"] == 4 else 2


if __name__ == "__main__":
    raise SystemExit(main())
