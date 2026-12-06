"""Freeze private native mitosis-review requests from cached E81/E97 metadata."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from audit_l2_spatial_evidence_locality import (
    BAGS_SHA,
    FIELD_UM,
    REGISTRATION_SHA,
    STRIDE,
    TILE_EXTENT,
    field_geometry,
    verified_bytes,
)

from preprocessing.slide_statistics import file_digest


PROTOCOL_SHA = "55ef8e9ac5d4eea31f76f1794edb5887a2e3f9bc1d99e2c9101fa286ddb7ab8d"
SOURCE_SHA = "ceb0aba4b58a9653e31e8ce36e7d7ef41b9a0b8a810445019d83e805fdcf8f79"
REQUEST_SHA = "129dc636adc26e96d2cfb982d669c5f0eeab053c415d46c44e973a94e238ffdd"
CONTEXT_KEY_SHA = "c082e331c3799594e2c927b74f33d826e4af47e298eb90b7df791a34e548cc32"
NATIVE_SIDE = 1344
MAX_BODY = 6_000_000
SERVICE = "https://xopat.rationai.cloud.trusted.e-infra.cz/wsi-service/v3"


@dataclass(frozen=True)
class Candidate:
    field: str
    origin_l2: tuple[int, int]
    box_l0: tuple[int, int, int, int]
    weights_xy: tuple[tuple[int, int], ...]
    score: float
    edge_offset_px: float

    @property
    def order(self):
        return (*self.origin_l2, self.field)


def load_json(path, expected):
    return json.loads(verified_bytes(path, expected))


def records_by_id(records, key, expected):
    lookup = {row[key]: row for row in records}
    if len(lookup) != len(records) or set(lookup) != expected:
        raise ValueError(f"Pinned records differ for {key}")
    return lookup


def source_axes(payload, level):
    return np.array([payload[level][axis] for axis in ("x", "y")])


def verify_context(context, registration, prior, sources):
    if context["e81_registration_sha256"] != REGISTRATION_SHA:
        raise ValueError("E97 source registration changed")
    if len(context["packets"]) != 2:
        raise ValueError("Expected two E97 blind packets")
    for packet in context["packets"].values():
        by_field = records_by_id(
            list(packet.values()), "source_field", set(registration)
        )
        for field, row in by_field.items():
            native = prior[field]
            if (
                row["source_slot"] != native["alias"]
                or row["source_l1_sha256"] != registration[field]["source_sha256"]
                or row["source_l2_sha256"] != native["old_l2_sha256"]
                or row["detail_mpp_xy"] != native["l1_mpp"]
                or native["alias"] not in sources
            ):
                raise ValueError("E97 field source differs from E81")


def verified_case(entry, geometry, prior, source):
    mpp0 = source_axes(source, "pixel_size_nm") / 1000
    extent0 = source_axes(source["levels"][0], "extent")
    factor = source["levels"][2]["downsample_factor"]
    if (
        len(source["channels"]) != 3
        or source["channel_depth"] != 8
        or source["levels"][0]["downsample_factor"] != 1
        or source["levels"][1]["downsample_factor"] != 2
        or not 4 <= factor <= 4.001
        or not np.isfinite(mpp0).all()
        or not (mpp0 > 0).all()
        or not np.array_equal(extent0, source_axes(source, "extent"))
    ):
        raise ValueError("Unexpected source calibration or non-RGB metadata")
    source_ids = {prior[field]["source_id"] for field in entry["field_ids"]}
    if len(source_ids) != 1 or source_ids != {source["id"]}:
        raise ValueError("E81 requests and cached native IDs differ")
    for field in entry["field_ids"]:
        old, reg = prior[field], geometry[field]
        if (
            old["alias"] != entry["alias"]
            or reg["alias"] != entry["alias"]
            or old["center_um"] != reg["center_um"]
            or not np.array_equal(
                np.array(old["center_um"]) - FIELD_UM / 2, reg["core_origin_um"]
            )
            or not np.array_equal(mpp0 * 2, old["l1_mpp"])
            or not np.array_equal(mpp0 * factor, old["l2_mpp"])
            or old["l2_mpp"] != reg["l2_mpp"]
        ):
            raise ValueError("E81 physical transforms differ")
    return mpp0, extent0, factor


def candidates_and_counts(entry, geometry, mpp0, extent0, factor):
    bag = Path(entry["bag_path"])
    verified_bytes(bag, entry["bag_sha256"])
    with np.load(bag, allow_pickle=False) as data:
        xy, score = data["tile_xy"], data["centered_evidence"]
    if (
        score.ndim != 1
        or xy.shape != (len(score), 2)
        or not np.issubdtype(xy.dtype, np.integer)
        or not np.isfinite(score).all()
        or abs(float(score.mean())) > 1e-10
    ):
        raise ValueError("Invalid E81 coordinates or signed score data")
    origin = xy.min(axis=0)
    if ((xy - origin) % STRIDE).any() or len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError("E81 bag coordinates are off-grid or duplicate")
    bag_windows = field_geometry(entry, geometry, xy, origin)
    by_box = {}
    edge_exclusions = 0
    for field, _, _, in_box in bag_windows:
        field_start = np.array(geometry[field]["core_origin_um"])
        scores_by_key = {
            (int(x), int(y)): float(s)
            for (x, y), s in zip(xy[in_box], score[in_box], strict=True)
        }
        for x, y in sorted(scores_by_key):
            support = (
                (x, y),
                (x + STRIDE, y),
                (x, y + STRIDE),
                (x + STRIDE, y + STRIDE),
            )
            if any(tile not in scores_by_key for tile in support):
                continue
            start_l2 = np.array([x, y])
            exact = np.array([start_l2, start_l2 + STRIDE + TILE_EXTENT]) * factor
            middle = np.floor(exact.mean(axis=0) + 0.5).astype(int)
            lower, upper = middle - NATIVE_SIDE // 2, middle + NATIVE_SIDE // 2
            native = np.array([lower, upper])
            if (
                (native[0] < 0).any()
                or (native[1] > extent0).any()
                or (native[0] * mpp0 < field_start).any()
                or (native[1] * mpp0 > field_start + FIELD_UM).any()
            ):
                edge_exclusions += 1
                continue
            box = tuple(int(axis) for axis in native.ravel())
            candidate = Candidate(
                field,
                (x, y),
                box,
                support,
                sum(scores_by_key[tile] for tile in support) / len(support),
                float(np.max(np.abs(native - exact))),
            )
            existing = by_box.get(box)
            if existing is not None and existing.weights_xy != support:
                raise ValueError("Identical L0 bounds have different score support")
            if existing is None or candidate.order < existing.order:
                by_box[box] = candidate
    return (
        list(by_box.values()),
        len(xy),
        sum(int(i[3].sum()) for i in bag_windows),
        edge_exclusions,
    )


def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def choose_pair(candidates):
    best = None
    valid_pairs = 0
    for high in candidates:
        for low in candidates:
            contrast = high.score - low.score
            if contrast <= 0 or intersects(high.box_l0, low.box_l0):
                continue
            valid_pairs += 1
            rank = (-contrast, high.order, low.order)
            if best is None or rank < best[0]:
                best = (rank, high, low)
    return (None if best is None else best[1:]), valid_pairs


def route_request(candidate, source_id):
    x, y, x1, y1 = candidate.box_l0
    part = f"/slides/region/level/0/start/{x}/{y}/size/{x1 - x}/{y1 - y}"
    query = urlencode({"slide_id": source_id, "image_format": "png"})
    return f"{SERVICE}{part}?{query}"


def roi(member, arm, mpp0, source_id):
    return {
        "direction": arm,
        "existing_context_field": member.field,
        "l2_tile_starts_xy": member.weights_xy,
        "native_l0_box_xyxy": member.box_l0,
        "native_mpp_xy": mpp0.tolist(),
        "mean_centered_evidence": member.score,
        "source_native_projection_max_edge_offset_px": member.edge_offset_px,
        "exact_future_url": route_request(member, source_id),
        "body_limit_bytes": MAX_BODY,
    }


def range_and_total(values):
    if not values:
        return {"min": None, "max": None, "sum": 0}
    return {"min": min(values), "max": max(values), "sum": sum(values)}


def write_exclusive(path, payload):
    with os.fdopen(
        os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
    ) as stream:
        stream.write(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


def run(args):
    if args.private_dir.stat().st_mode & 0o077:
        raise ValueError("Private workspace must be owner-only")
    protocol = args.private_dir / "protocol.json"
    verified_bytes(protocol, PROTOCOL_SHA)
    replay = load_json(args.e81 / "joined/replay-manifest.private.json", BAGS_SHA)
    ready = load_json(args.e81 / "registered/ready-manifest.json", REGISTRATION_SHA)
    acquisition = load_json(args.e37 / "acquisition.private.json", SOURCE_SHA)
    prior = load_json(args.e81 / "request-plan.private.json", REQUEST_SHA)
    context = load_json(args.e97_key, CONTEXT_KEY_SHA)
    field_ids = {item for slide in replay["slides"] for item in slide["field_ids"]}
    slots = {f"S{index:02}" for index in range(1, 7)}
    cases = records_by_id(replay["slides"], "alias", slots)
    if (
        len(field_ids) != 12
        or any(len(slide["field_ids"]) != 2 for slide in cases.values())
        or set(acquisition["native_metadata_sha256"]) != slots
        or ready["request_plan_sha256"] != REQUEST_SHA
    ):
        raise ValueError("Expected the exact six cases and their twelve E81/E97 fields")
    geometry = records_by_id(ready["fields"], "field", field_ids)
    prior = records_by_id(prior["fields"], "field", field_ids)
    sources = {}
    for slot, digest in acquisition["native_metadata_sha256"].items():
        (sources[slot],) = load_json(args.e37 / f"{slot}-wsi.private.json", digest)
    verify_context(context, geometry, prior, sources)

    private_cases, mpps, candidate_counts, pair_counts, counts = [], [], [], [], []
    rounded_offsets, contrasts = [], []
    total_tiles = total_e81_tiles = edge_excluded = opposite_sign_pairs = 0
    for slot, entry in sorted(cases.items()):
        mpp0, extent0, factor = verified_case(entry, geometry, prior, sources[slot])
        candidates, tiles, e81_tiles, exclusions = candidates_and_counts(
            entry, geometry, mpp0, extent0, factor
        )
        pair, valid_pairs = choose_pair(candidates)
        total_tiles += tiles
        total_e81_tiles += e81_tiles
        edge_excluded += exclusions
        mpps.extend(mpp0.tolist())
        candidate_counts.append(len(candidates))
        pair_counts.append(valid_pairs)
        case = {
            "source_slot": slot,
            "candidate_count": len(candidates),
            "positive_pairs": valid_pairs,
        }
        if pair is not None:
            high, low = pair
            source_id = sources[slot]["id"]
            case["rois"] = [
                roi(high, "high", mpp0, source_id),
                roi(low, "low", mpp0, source_id),
            ]
            counts.append(high.field != low.field)
            opposite_sign_pairs += high.score > 0 > low.score
            contrasts.append(high.score - low.score)
            rounded_offsets.extend([high.edge_offset_px, low.edge_offset_px])
        private_cases.append(case)

    historical_body = [item["source_bytes"] for item in geometry.values()]
    old_raw_rgb = [
        int(np.prod(np.subtract(item["l1_end_xy"], item["l1_origin_xy"])) * 3)
        for item in prior.values()
    ]
    decoded_per_roi = NATIVE_SIDE * NATIVE_SIDE * 3
    if sum(historical_body) != ready["native_image_bytes"]:
        raise ValueError("Prior source bytes mismatch")
    ratios = [
        geometry[name]["source_bytes"] / decoded
        for name, decoded in zip(prior, old_raw_rgb, strict=True)
    ]
    complete = len(counts) == len(slots)
    request_count = len(counts) * 2 if complete else 0
    private_path = args.private_dir / "native-request-plan.private.json"
    write_exclusive(
        private_path,
        {
            "schema_version": 1,
            "experiment": "E110",
            "status": "frozen_metadata_only"
            if complete
            else "incomplete_no_request_proposal",
            "protocol_sha256": PROTOCOL_SHA,
            "case_packets": private_cases,
            "exact_request_count_proposed": request_count,
            "future_scope_body_limit_bytes": request_count * MAX_BODY,
        },
    )
    write_exclusive(
        args.aggregate,
        {
            "schema_version": 1,
            "experiment": "E110",
            "status": "frozen_metadata_only"
            if complete
            else "incomplete_no_request_proposal",
            "input_sha256": {
                "preanalysis_plan": PROTOCOL_SHA,
                "e81_score_manifest": BAGS_SHA,
                "e81_request": REQUEST_SHA,
                "e81_registration": REGISTRATION_SHA,
                "e37_acquisition": SOURCE_SHA,
                "e97_context_key": CONTEXT_KEY_SHA,
            },
            "cases": len(slots),
            "source_adapter_counts": dict(
                Counter(source["format"] for source in sources.values())
            ),
            "native_mpp_min_max": [min(mpps), max(mpps)],
            "l2_downsample_factor_min_max": [
                min(s["levels"][2]["downsample_factor"] for s in sources.values()),
                max(s["levels"][2]["downsample_factor"] for s in sources.values()),
            ],
            "maximum_projection_edge_offset_px": max(rounded_offsets, default=None),
            "e81_parent_regions_reverified": len(field_ids),
            "e97_packet_membership_matches": 2 * len(field_ids),
            "full_bag_tiles_verified": total_tiles,
            "e81_parent_tile_memberships_verified": total_e81_tiles,
            "native_edge_candidate_exclusions": edge_excluded,
            "candidate_squares_per_case": range_and_total(candidate_counts),
            "eligible_contrast_pairs_per_case": range_and_total(pair_counts),
            "matched_pairs": len(counts),
            "matched_pairs_from_distinct_parent_fields": sum(counts),
            "matched_pairs_straddling_zero_centered_evidence": int(opposite_sign_pairs),
            "observed_selected_contrast_range": [min(contrasts), max(contrasts)]
            if contrasts
            else None,
            "selected_native_size_xy": [NATIVE_SIDE, NATIVE_SIDE],
            "selected_native_side_um_min_max": [
                NATIVE_SIDE * min(mpps),
                NATIVE_SIDE * max(mpps),
            ],
            "total_proposed_area_mm2_bounds": [
                request_count * (NATIVE_SIDE * min(mpps)) ** 2 / 1e6,
                request_count * (NATIVE_SIDE * max(mpps)) ** 2 / 1e6,
            ],
            "proposed_native_l0_png_requests": request_count,
            "source_png_responses_observed_e110": 0,
            "new_network_bytes_e110": 0,
            "current_project_pixels_opened_e110": 0,
            "decoded_rgb_bytes_total": request_count * decoded_per_roi,
            "historical_l1_png_bytes": sum(historical_body),
            "historical_l1_png_encoded_to_rgb_byte_ratio_min_max": [
                min(ratios),
                max(ratios),
            ],
            "projected_png_body_bytes_using_l1_byte_ratio": round(
                request_count
                * decoded_per_roi
                * sum(historical_body)
                / sum(old_raw_rgb)
            ),
            "proposed_per_response_body_limit_bytes": MAX_BODY,
            "proposed_response_body_limit_bytes": MAX_BODY * request_count,
            "private_request_plan_sha256": file_digest(private_path),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("e37", "e81", "e97-key", "private-dir", "aggregate"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
