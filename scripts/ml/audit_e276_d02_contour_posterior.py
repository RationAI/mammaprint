"""Join independently sealed E167 contour returns to the fixed D02 E168 posterior."""

import argparse
import hashlib
import os
from itertools import product
from pathlib import Path

import numpy as np
from shapely import intersects_xy

from scripts.ml import prepare_e167_specialist_contours as e167
from scripts.ml.audit_e158_tiger_regional_compartments import load_frozen_probabilities
from scripts.ml.audit_e161_tiger_held_regions import context_stable


LOCK_SHA = "d6f50a8f557da3bb8a1369ddb93648fefab23761ae4056b3093d1b225f78a5ae"
UNCERTAIN_CODE = 1 + e167.CLASSES.index("uncertain")
BOUNDARY_CODE = 1 + len(e167.CLASSES)
PIXEL_AREA = e167.MPP**2


def verify_mode(args):
    tokens = args.reader_tokens
    attested = args.confirm_actual_independent_returns
    if args.mode == "fabricated":
        if tokens or attested:
            raise ValueError("Fabricated checks cannot attest specialist returns")
    elif (
        not attested
        or not tokens
        or any(not token.strip() for token in tokens)
        or (tokens[0].strip().casefold() == tokens[1].strip().casefold())
    ):
        raise ValueError(
            "Real output requires confirmation of two distinct actual independent readers"
        )


def load_readers(args, lock):
    pins = lock["pins"]
    e167.private_directory(args.geometry.parent)
    geometry = e167.verified_json(
        args.geometry, pins["e167_existing_private_geometry_sha256"]
    )
    region_lock = e167.verified_json(
        args.e162_lock, pins["e162_original_box_lock_sha256"], parse_float=e167.Decimal
    )
    expected_boxes, expected_crops, size = e167.geometry(region_lock)
    if (
        geometry["schema_version"] != 1
        or geometry["native_size_xy"] != size
        or geometry["nominal_mpp_xy"] != [lock["nominal_micrometers_per_pixel"]] * 2
        or len(geometry["packets"]) != 2
        or len(set(args.receipt_sha256)) != 2
    ):
        raise ValueError(
            "Two distinct sealed readers on the exact native geometry are required"
        )
    readers = []
    for route, packet, returned, receipt, digest in zip(
        geometry["packets"],
        args.packet,
        args.returned,
        args.receipt,
        args.receipt_sha256,
        strict=True,
    ):
        e167.private_directory(receipt.parent)
        if len(route["fields"]) != 2 or {
            row["role"] for row in route["fields"].values()
        } != set(e167.ROLES):
            raise ValueError(
                "Each sealed reader must route to the two unchanged assessment rectangles"
            )
        for field in route["fields"].values():
            role = field["role"]
            if tuple(field["source_assessment_xyxy"]) != expected_boxes[role] or (
                tuple(field["source_crop_xyxy"]) != expected_crops[role]
            ):
                raise ValueError(
                    "E167 routing differs from the original E162 rectangle"
                )
        original = e167.verified_json(receipt, digest)
        parsed, observed = e167.verify_return(
            packet, route["manifest_sha256"], returned
        )
        if original != observed:
            raise ValueError(
                "The sealed E167 return changed or was routed to the wrong packet"
            )
        readers.append(parsed)
    return e167.route_assessment_fields(geometry, readers)


def label_centers(shapes, xs, ys):
    claims = np.stack([intersects_xy(shapes[name], xs, ys) for name in e167.CLASSES])
    total = claims.sum(axis=0)
    return np.where(
        total == 0, 0, np.where(total > 1, BOUNDARY_CODE, claims.argmax(axis=0) + 1)
    ).astype(np.uint8)


def raster_assessment(rows, inset_pixels):
    left, top, right, bottom = map(int, rows[0][1].bounds)
    if tuple(rows[0][1].bounds) != (left, top, right, bottom):
        raise ValueError("Expected original integer native assessment bounds")
    xs = np.arange(left, right, dtype=np.float64)[None, :] + 0.5
    ys = np.arange(top, bottom, dtype=np.float64)[:, None] + 0.5
    labels = [
        label_centers(shapes, xs, ys) if status == "reviewed" else None
        for status, _, shapes in rows
    ]
    if any(label is None for label in labels):
        return (left, top, right, bottom), labels, None, None
    first, second = labels
    clear = {
        name: (first == i) & (second == i)
        for i, name in enumerate(e167.CLASSES, start=1)
        if name != "uncertain"
    }
    border = (first == BOUNDARY_CODE) | (second == BOUNDARY_CODE)
    uncertain = ~border & ((first == UNCERTAIN_CODE) | (second == UNCERTAIN_CODE))
    needs_label = ~(border | uncertain)
    both_blank = needs_label & (first == 0) & (second == 0)
    one_blank = needs_label & ((first == 0) ^ (second == 0))
    disagree = needs_label & (first != 0) & (second != 0) & (first != second)
    states = clear | {
        "unresolved_shared_label_boundary": border,
        "unresolved_explicit_uncertain": uncertain,
        "unresolved_both_unmarked": both_blank,
        "unresolved_one_unmarked": one_blank,
        "unresolved_substantive_disagreement": disagree,
    }
    if not np.all(np.stack(list(states.values())).sum(axis=0) == 1):
        raise ValueError(
            "Paired clear and unresolved center labels do not partition the rectangle"
        )
    inset = {
        name: mask
        & intersects_xy(
            rows[0][2][name].intersection(rows[1][2][name]).buffer(-inset_pixels),
            xs,
            ys,
        )
        for name, mask in clear.items()
    }
    return (left, top, right, bottom), labels, states, inset


def pixel_counts(masks):
    return {name: int(np.count_nonzero(mask)) for name, mask in masks.items()}


def freeze_geometry(routes, args, lock):
    agreement = e167.compare_routed_fields(routes)
    raster = {}
    summary = {}
    for name in e167.ROLES:
        rows = routes[name]
        geometry = raster_assessment(rows, lock["inset_micrometers"] / e167.MPP)
        raster[name] = geometry
        bounds, labels, states, inset = geometry
        count = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
        hashes = None
        if states is not None:
            hashes = {
                name: hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
                for name, mask in (
                    states | {f"inset_{key}": val for key, val in inset.items()}
                ).items()
            }
        shape_types = (*e167.CLASSES, "ambiguous_boundary")
        summary[name] = {
            "native_assessment_pixels": count,
            "nominal_assessment_area_um2": count * PIXEL_AREA,
            "E167_exact_vector_agreement": agreement[name],
            "reader_raster_counts": [
                None
                if label is None
                else {"unmarked": int(np.count_nonzero(label == 0))}
                | {
                    name: int(np.count_nonzero(label == i))
                    for i, name in enumerate(shape_types, start=1)
                }
                for label in labels
            ],
            "paired_partition_pixels": None if states is None else pixel_counts(states),
            "inset_same_label_pixels": None if inset is None else pixel_counts(inset),
            "membership_sha256": hashes,
        }
    frozen = {
        "experiment": "E276",
        "mode": args.mode,
        "analysis_lock_sha256": LOCK_SHA,
        "sealed_E167_return_receipts_sha256": args.receipt_sha256,
        "rectangles": summary,
    }
    return raster, e167.write_json(args.consensus_receipt, frozen)


def load_posterior(args, lock):
    pins = lock["pins"]
    forward = e167.verified_json(
        args.forward / "manifest.json", pins["e168_forward_manifest_sha256"]
    )
    e168 = e167.verified_json(args.e168_lock, pins["e168_analysis_lock_sha256"])
    labels = e168["replay"]["channel_labels_in_checkpoint_index_order"]
    if (
        forward["analysis_lock_sha256"] != pins["e168_analysis_lock_sha256"]
        or forward["channels"] != labels
        or lock["offsets_px_by_axis"] != e168["supports"]["offsets_px_by_axis"]
        or lock["threshold"] != e168["endpoint"]["inclusive_gate"]
    ):
        raise ValueError("E168 channel or offset contract changed")
    record = forward["fields"]["D02"]
    q, channels = load_frozen_probabilities(
        args.forward / "D02/posteriors.npz", record["new_nine_channel_sha256"]
    )
    valid = np.isfinite(q).all(axis=0)
    if (
        q.shape != (9, 1178, 1214)
        or q.dtype != np.float32
        or channels != labels
        or not record["three_channels_bitwise_equal_including_missing_border"]
        or not np.isnan(q[:, ~valid]).all()
        or np.count_nonzero(valid) != record["valid_native_pixels"]
    ):
        raise ValueError(
            "The pinned original native posterior is unavailable or changed"
        )
    return (
        q,
        context_stable(valid),
        dict(zip(channels, range(len(channels)), strict=True)),
    )


def posterior_states(q, gate, channels):
    both_low = (q[channels["tumor"]] < gate) & (q[channels["stroma"]] < gate)
    necrosis = q[channels["necrosis"]] >= gate
    none_at_gate = ~np.any(q >= gate, axis=0)
    return {
        "both_low": both_low,
        "necrosis_at_gate": necrosis,
        "background_at_gate": q[channels["background"]] >= gate,
        "no_channel_at_gate": none_at_gate,
        "necrosis_winner_both_low": both_low
        & necrosis
        & (q.argmax(axis=0) == channels["necrosis"]),
    }


def tally(states, mask, rates_allowed=True):
    n = int(np.count_nonzero(mask))
    low = mask & states["both_low"]
    both_low = int(np.count_nonzero(low))
    channels = ("necrosis_at_gate", "background_at_gate", "no_channel_at_gate")
    counts = {name: int(np.count_nonzero(mask & states[name])) for name in channels}
    within_low = {name: int(np.count_nonzero(low & states[name])) for name in channels}
    return {
        "scored_pixels": n,
        "both_low_pixels": both_low,
        "unconditional_counts": counts,
        "within_both_low_counts": within_low,
        "necrosis_winner_both_low_pixels": int(
            np.count_nonzero(mask & states["necrosis_winner_both_low"])
        ),
        "rates_of_scored": (
            {"both_low": both_low / n}
            | {name: count / n for name, count in counts.items()}
            if n and rates_allowed
            else None
        ),
        "rates_within_both_low": (
            {name: count / both_low for name, count in within_low.items()}
            if both_low and rates_allowed
            else None
        ),
    }


def primary_contrast(rows, common_counts, lock):
    gap, pale = lock["primary_morphology_classes"]
    if rows is None:
        return {"status": "paired_review_unavailable"}
    if (
        min(common_counts[gap], common_counts[pale])
        < lock["primary_minimum_common_native_pixels_per_class"]
    ):
        return {"status": "insufficient_common_consensus_area"}
    differences = {}
    for offset, row in rows.items():
        rates = [
            row["morphology_and_unresolved"][name]["rates_within_both_low"]
            for name in (gap, pale)
        ]
        differences[offset] = (
            rates[0]["necrosis_at_gate"] - rates[1]["necrosis_at_gate"]
            if all(value is not None for value in rates)
            else None
        )
    finite = [value for value in differences.values() if value is not None]
    if len(finite) != len(rows):
        status = "insufficient_both_low_denominator_at_one_or_more_offsets"
    elif min(finite) > 0:
        status = "gap_higher_at_all_offsets"
    elif max(finite) < 0:
        status = "pale_intact_higher_at_all_offsets"
    else:
        status = "direction_ties_or_varies"
    return {
        "status": status,
        "gap_minus_pale_necrosis_rate_within_both_low_by_xy_offset": differences,
        "observed_difference_range": [min(finite), max(finite)] if finite else None,
    }


def analyze_rectangle(role, raster, q, common, channels, reference, lock):
    (left, top, right, bottom), labels, paired, inset = raster
    allowed = common[top:bottom, left:right]
    yy, xx = np.where(allowed)
    whole = np.ones(len(yy), dtype=bool)
    masks = (
        None
        if paired is None
        else {name: mask[allowed] for name, mask in paired.items()}
    )
    shared = None if masks is None else pixel_counts(masks)
    rows = {}
    last = lock["original_rectangles"][role]
    for dy, dx in product(lock["offsets_px_by_axis"], repeat=2):
        offset = f"{dx},{dy}"
        values = q[:, yy + top + dy, xx + left + dx]
        if not np.isfinite(values).all():
            raise ValueError(
                "The unchanged native pixels lost a frozen posterior offset"
            )
        stats = posterior_states(values, lock["threshold"], channels)
        baseline = tally(stats, whole)
        orig = reference["fixed_offset_sensitivity"]["by_xy_offset"][offset]
        if (
            baseline["scored_pixels"] != orig["scored_pixels"]
            or baseline["both_low_pixels"] != orig["both_low_pixels"]
            or baseline["within_both_low_counts"]["no_channel_at_gate"]
            != orig["no_class_at_gate_pixels"]
            or baseline["both_low_pixels"]
            - baseline["within_both_low_counts"]["no_channel_at_gate"]
            != orig["alternate_at_gate_pixels"]
        ):
            raise ValueError("The original D02 E168 offset baseline did not reproduce")
        if offset == "0,0" and any(
            baseline[key] != last[key] for key in last if key != "role"
        ):
            raise ValueError(
                "The original D02 nominal support or necrosis count did not reproduce"
            )
        row = {
            "whole_rectangle_common_context": baseline,
            "morphology_and_unresolved": None,
        }
        if masks is not None:
            tallies = {}
            for name, mask in masks.items():
                supported = not (
                    last["role"] == "primary"
                    and name in lock["primary_morphology_classes"]
                    and shared[name]
                    < lock["primary_minimum_common_native_pixels_per_class"]
                )
                tallies[name] = tally(stats, mask, rates_allowed=supported)
                total_nec = baseline["necrosis_winner_both_low_pixels"]
                tallies[name]["share_of_rectangle_both_low_necrosis_winners"] = (
                    tallies[name]["necrosis_winner_both_low_pixels"] / total_nec
                    if total_nec and supported
                    else None
                )
            for key in (
                "scored_pixels",
                "both_low_pixels",
                "necrosis_winner_both_low_pixels",
            ):
                if sum(t[key] for t in tallies.values()) != baseline[key]:
                    raise ValueError(
                        "Morphology and unresolved scores failed whole-rectangle closure"
                    )
            row["morphology_and_unresolved"] = tallies
        rows[offset] = row
    return {
        "available_common_native_pixels": len(yy),
        "reader_grading_and_raster_support": [
            "ungradable" if label is None else "reviewed" for label in labels
        ],
        "paired_common_support": None
        if masks is None
        else {
            "partition_pixels": shared,
            "partition_um2": {name: n * PIXEL_AREA for name, n in shared.items()},
            "same_label_inset_pixels": pixel_counts(
                {name: mask[allowed] for name, mask in inset.items()}
            ),
            "same_label_inset_um2": {
                name: int(np.count_nonzero(mask[allowed])) * PIXEL_AREA
                for name, mask in inset.items()
            },
        },
        "by_fixed_xy_offset": rows,
        "primary_gap_vs_pale_contrast": (
            primary_contrast(rows if masks is not None else None, shared, lock)
            if last["role"] == "primary"
            else None
        ),
    }


def run(args):
    verify_mode(args)
    for destination in (args.output, args.consensus_receipt):
        e167.private_directory(destination.parent)
        if destination.exists():
            raise ValueError("Use a new owner-only output file")
    if args.output == args.consensus_receipt:
        raise ValueError(
            "Write score output and the prior geometry freeze to separate files"
        )
    lock = e167.verified_json(args.lock, LOCK_SHA)
    routes = load_readers(args, lock)
    raster, digest = freeze_geometry(routes, args, lock)
    q, context, channels = load_posterior(args, lock)
    old = e167.verified_json(args.e168_result, lock["pins"]["e168_result_sha256"])
    rectangles = {
        role: analyze_rectangle(
            role,
            raster[role],
            q,
            context,
            channels,
            old["frozen_E162_D02_same_patient_boxes"][role][
                "all_common_posterior_context"
            ],
            lock,
        )
        for role in e167.ROLES
    }
    result = {
        "experiment": "E276",
        "mode": args.mode,
        "analysis_lock_sha256": LOCK_SHA,
        "geometry_freeze_sha256": digest,
        "existing_E168_both_rectangles_and_all_nine_offset_baselines_reproduced": True,
        "original_primary_nominal_both_low_necrosis_winner_pixels": 9713,
        "new_inference_or_transfer": False,
    }
    if args.mode == "real":
        result["operator_attested_actual_independent_readers"] = True
        result["rectangles"] = rectangles
    else:
        # This verifies the actual join against the cached posterior without
        # presenting arbitrary fabricated contours as experimental effects.
        result["fabricated_verification_only"] = True
        result["endpoint_rates_or_morphology_effects_emitted"] = False
        result["logic_paths_exercised"] = {
            "both_rectangles_with_nine_offsets": all(
                len(x["by_fixed_xy_offset"]) == 9 for x in rectangles.values()
            ),
            "paired_and_ungradable_rectangle_paths": {
                name: row["paired_common_support"] is not None
                for name, row in rectangles.items()
            },
            "primary_area_gate_passed": rectangles[e167.ROLES[1]][
                "primary_gap_vs_pale_contrast"
            ]["status"]
            not in {"paired_review_unavailable", "insufficient_common_consensus_area"},
        }
    print(e167.write_json(args.output, result))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "geometry",
        "e162-lock",
        "e168-lock",
        "e168-result",
        "forward",
        "consensus-receipt",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("packet", "returned", "receipt"):
        parser.add_argument(f"--{name}", type=Path, nargs=2, required=True)
    parser.add_argument("--receipt-sha256", nargs=2, required=True)
    parser.add_argument("--mode", choices=("fabricated", "real"), required=True)
    parser.add_argument("--reader-tokens", nargs=2)
    parser.add_argument("--confirm-actual-independent-returns", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
