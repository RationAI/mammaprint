"""Plan or, under a separately reviewed managed command, restore the E445 native contexts."""

import argparse
import json
import math
import os
import re
import shutil
import tempfile
from fractions import Fraction
from io import BytesIO
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml import acquire_e420_project_native_he as e420
from scripts.ml import restore_e440_project_beetle_context as e440


ROOT = Path(__file__).resolve().parents[2] / "outputs/mask-error-driven-loop-20261205"
E445_SHA = "d20ea7a2b75a03fa4d8f0d62dbbf68a79559d4001c14e063d86af52331c81bf3"
E420_WORKER = "c8645ccab38b7115eedf472b762a479b9d79e3089ae098bd64c373797bed9787"
E440_WORKER = "92b616d425b8cb2bf24110b93a4055403ed95d33e3a41d4b3336b9774553ae43"
PLAN_SHA = "75341a496e1a53f5deea00dc3496cefa08ece6241b86e98b76aaae956214cb80"
MANAGED_SCOPE = "exact-E448-ten-sealed-E445-native-contexts"
REGISTRATIONS = {
    "E339": (
        "e339-negative-pair-registered-blind-results.json",
        "91f000e4c810a3ca8b12451e4f6fa1dba64399c98c89ef10ed3fa8ec728520df",
    ),
    "E344": (
        "e344-negative-reserve-blinded-results.json",
        "77a174a30e332f0ba53f798cc153599562414babd6731df83995d7f0e420f7cc",
    ),
}
PITCH = Fraction("0.242797397769517")
SIDE, FOOTPRINT, ANCHOR, FACTOR = 1846, 896, 512, 4
SEAM, RADIUS, STRIDE = 32, 8, 2
MIN_L2_NCC, MIN_UNIQUE_GAP = 0.90, 1e-6
MEMBER_ROLES = ("target", "comparator")
require = e420.require
area, intersect, shape, sl = (
    e440.box_area,
    e440.intersection,
    e440.image_shape,
    e440.relative_slice,
)


def private_json(path, sha=None):
    return json.loads(e420.read_private(path, sha, limit=200_000))


def box_from(origin, size):
    return (*origin, *(x + side for x, side in zip(origin, size, strict=True)))


def union_box(boxes):
    return tuple(fn(b[i] for b in boxes) for i, fn in enumerate((min, min, max, max)))


def align_l2(inner, radius=0):
    return tuple((inner[i] + radius + 3) // 4 for i in (0, 1)) + tuple(
        (inner[i] - radius) // 4 for i in (2, 3)
    )


def load_series(root, name):
    evidence_name, evidence_sha = REGISTRATIONS[name]
    path = ROOT / evidence_name
    require(
        e440.sha_file(path) == evidence_sha,
        "Pinned public registration receipt changed",
    )
    binding = json.loads(path.read_bytes())
    metadata = private_json(
        root / "metadata/receipt.json", binding["metadata_receipt_sha256"]
    )
    pixels = private_json(root / "pixels/receipt.json", binding["pixel_receipt_sha256"])
    plan_sha = pixels["metadata_plan_sha256"]
    plan = private_json(root / "metadata/crop-plan.private.json", plan_sha)
    roles = private_json(
        root / "pixels/role-join.private.json", pixels["role_join_sha256"]
    )
    recorded = private_json(root / "pixels/registration.private.json")
    require(
        metadata["source_identity_l2_pitch_both_extents_and_exact_routes_verified"]
        and metadata["metadata_plan_sha256"]
        == roles["metadata_plan_sha256"]
        == plan_sha
        and all(
            doc["request_sha256"] == plan["request_sha256"]
            for doc in (metadata, pixels, roles)
        )
        and pixels["registered_fields"]
        == pixels["registered_anchors"]
        == len(recorded)
        == 4
        and min(row["correlation"] for row in recorded)
        == pixels["minimum_anchor_correlation"]
        and max(row["max_abs_shift_level2_px"] for row in recorded)
        == pixels["maximum_anchor_shift_level2_px"]
        == 0,
        "Historical native registration lineage changed",
    )
    fields = {}
    for ordinal, slide in enumerate(plan["slides"], 1):
        raw_path = root / f"metadata/metadata-{ordinal}.private.json"
        (raw,) = private_json(raw_path, slide["verified_source_metadata_sha256"])
        require(
            slide["factor"] == raw["levels"][2]["downsample_factor"] == FACTOR
            and [raw["extent"][axis] for axis in "xy"] == slide["native_l0_extent_xy"]
            and [raw["levels"][2]["extent"][axis] for axis in "xy"]
            == slide["native_l2_extent_xy"]
            and all(
                Fraction(str(raw["pixel_size_nm"][axis])) / 1000 == PITCH
                for axis in "xy"
            ),
            "Historical source scale or extent changed",
        )
        locator = raw["id"].removeprefix("/mnt/")
        for field in slide["fixed_fields"]:
            role = field["role"]
            crop, anchor = [
                r
                for r in slide["pixel_operations"]
                if r["role_for_operator_only"] == role
            ]
            require(
                [r["kind"] for r in (crop, anchor)] == ["L2_crop", "L0_anchor"]
                and all(
                    r["query"] == {"slide_id": locator, "image_format": "png"}
                    for r in (crop, anchor)
                ),
                "Historical xOpat source routing changed",
            )
            fields[(locator, role)] = (slide, field)
    return roles, recorded, fields


def original_field(root, member, lineage):
    roles, old, fields = lineage
    locator = member["private_original_wsi_locator"].removeprefix("/mnt/")
    role, alias = member["field_role"], member["registered_field_alias"]
    slide, field = fields[locator, role]
    (joined,) = [row for row in roles["fields"] if row["alias"] == alias]
    (record,) = [row for row in old if row["alias"] == alias]
    crop = box_from(field["crop_start_xy"], field["crop_size_xy"])
    anchor = box_from(field["anchor_l0_start_xy"], (ANCHOR, ANCHOR))
    require(
        re.fullmatch(r"field-[a-f0-9]{16}", alias)
        and joined["frozen_ordinal"] == field["ordinal"]
        and joined["panel_role"] == member["outcome_role"]
        and joined["role"] == role
        and joined["reader_rgb_copy_sha256"] == record["reader_rgb_copy_sha256"]
        and record["l2_dims_px"] == field["crop_size_xy"] == [2060, 2060]
        and list(anchor) == member["registered_native_anchor_xyxy"]
        and [v * FACTOR for v in crop]
        == member["registered_field_l2_projected_native_xyxy"]
        and slide["native_l0_extent_xy"] == member["source_native_extent_xy"],
        "E445 source/role does not match the registered field geometry",
    )
    cache = root / "pixels/registered-cache.private"
    e420.private_directory(cache)
    files = {}
    for kind, expected, size in (
        ("crop", record["native_crop_sha256"], record["crop_bytes"]),
        ("anchor", record["anchor_sha256"], record["anchor_bytes"]),
    ):
        path = cache / f"{alias}-{kind}.png"
        e440.source_identity(path)
        require(path.stat().st_size == size, "Historical registered PNG size changed")
        files[kind] = {"owner_only_path": str(path), "sha256": expected, "bytes": size}
    return {
        "source_locator_owner_only": locator,
        "native_extent_xy": slide["native_l0_extent_xy"],
        "historical_l2_xyxy": crop,
        "historical_anchor_l0_xyxy": anchor,
        "files": files,
    }


def split(low, high):
    length = high - low
    n = math.ceil(length / (e420.MAX_NATIVE_AXIS - 2 * SEAM))
    return [low + i * length // n for i in range(n + 1)]


def strips(boxes):
    """Horizontal strips of the exact union, merging adjacent equal ranges."""
    rows = []
    ys = sorted({box[i] for box in boxes for i in (1, 3)})
    for y0, y1 in pairwise(ys):
        active = [box for box in boxes if box[1] <= y0 < box[3]]
        require(
            active and (len(active) == 1 or area(intersect(*active)) > 0),
            "Sealed contexts no longer share connected support",
        )
        x0, x1 = min(b[0] for b in active), max(b[2] for b in active)
        if rows and (rows[-1][0], rows[-1][2]) == (x0, x1):
            previous = rows.pop()
            y0 = previous[1]
        rows.append((x0, y0, x1, y1))
    return rows


def requests(boxes, historical):
    base_strips = strips(boxes)
    projected = tuple(v * FACTOR for v in historical)
    pieces = []
    for idx, (left, top, right, bottom) in enumerate(base_strips):
        xcuts, ycuts = split(left, right), split(top, bottom)
        for y0, y1 in pairwise(ycuts):
            # Extend inside the current strip or into a wider adjoining strip.
            up = (
                idx > 0
                and base_strips[idx - 1][0] <= left
                and right <= base_strips[idx - 1][2]
            )
            down = (
                idx + 1 < len(base_strips)
                and base_strips[idx + 1][0] <= left
                and right <= base_strips[idx + 1][2]
            )
            low_y = y0 - SEAM if y0 > top or up else y0
            high_y = y1 + SEAM if y1 < bottom or down else y1
            for x0, x1 in pairwise(xcuts):
                box = (max(left, x0 - SEAM), low_y, min(right, x1 + SEAM), high_y)
                height, width = shape(box)
                l2 = align_l2(intersect(box, projected), RADIUS)
                require(
                    max(height, width) <= e420.MAX_NATIVE_AXIS
                    and min(height, width) > 0
                    and min(shape(l2)) >= 120,
                    "A restoration chunk exceeds the service envelope or lacks an archival registration witness",
                )
                rgb = 3 * area(box)
                pieces.append(
                    {
                        "native_xyxy": box,
                        "start_xy": box[:2],
                        "size_xy": (width, height),
                        "body_cap_bytes": rgb + e420.PNG_ALLOWANCE,
                        "l2_witness_xyxy": l2,
                    }
                )
    return pieces


def verify_cover(boxes, pieces):
    joined = union_box(boxes)
    needed = np.zeros(shape(joined), dtype=bool)
    for box in boxes:
        needed[sl(box, joined)] = True
    covered = np.zeros(shape(joined), dtype=np.uint8)
    neighbors = set()
    overlap = 0
    for idx, piece in enumerate(pieces):
        box = piece["native_xyxy"]
        require(
            area(intersect(box, joined)) == area(box),
            "Requested box leaves its sealed context union",
        )
        covered[sl(box, joined)] += 1
        for other in pieces[:idx]:
            common = intersect(box, other["native_xyxy"])
            if area(common):
                require(
                    min(shape(common)) >= 5,
                    "A transfer seam has insufficient exact volume",
                )
                neighbors.add((pieces.index(other), idx))
                overlap += area(common)
    reached = {0}
    while True:
        widened = (
            reached
            | {j for i, j in neighbors if i in reached}
            | {i for i, j in neighbors if j in reached}
        )
        if widened == reached:
            break
        reached = widened
    unique = area(boxes[0]) + area(boxes[1]) - area(intersect(*boxes))
    require(
        np.array_equal(covered > 0, needed)
        and int(needed.sum()) == unique
        and reached == set(range(len(pieces))),
        "Requests do not cover the sealed member union exactly or lose independent seam connectivity",
    )
    return unique, overlap


def build_plan(args):
    require(
        e440.sha_file(e420.__file__) == E420_WORKER
        and e440.sha_file(e440.__file__) == E440_WORKER,
        "Inherited exact transport or seam gates changed",
    )
    original = private_json(args.e445_plan, E445_SHA)
    require(
        original["experiment"] == "E445" and len(original["primary_pairs"]) == 5,
        "Expected the original five E445 phase-zero pairs",
    )
    roots = {"E339": args.e339_root, "E344": args.e344_root}
    lineage = {name: load_series(root, name) for name, root in roots.items()}
    plan = []
    for idx, pair in enumerate(original["primary_pairs"], 1):
        source = original_field(
            roots[pair["case_pair"]], pair, lineage[pair["case_pair"]]
        )
        native_extent = (0, 0, *source["native_extent_xy"])
        projected = tuple(v * FACTOR for v in source["historical_l2_xyxy"])
        member_rows = {}
        for role in MEMBER_ROLES:
            member = pair[role]
            box = tuple(member["author_448_um_native_outward_xyxy"])
            central = tuple(member["original_footprint_native_xyxy"])
            x, y = member["native_center_xy"]
            lower_um = tuple(Fraction(value) * PITCH - 224 for value in (x, y))
            exact = tuple(math.floor(value / PITCH) for value in lower_um) + tuple(
                math.ceil((value + 448) / PITCH) for value in lower_um
            )
            require(
                shape(box) == (SIDE, SIDE)
                and box == exact
                and shape(central) == (FOOTPRINT, FOOTPRINT)
                and central == (x - 448, y - 448, x + 448, y + 448)
                and all(
                    Fraction(value) == PITCH
                    for value in member["nominal_native_pitch_um_xy"]
                )
                and area(intersect(box, native_extent)) == area(box)
                and area(intersect(central, projected)) == area(central),
                "Exact 448 µm frame or original central footprint changed",
            )
            member_rows[role] = {
                "id": f"p{idx:02d}-{role}",
                "native_xyxy": box,
                "central_native_xyxy": central,
                "native_center_xy": (x, y),
                "author_lattice_lower_um_fraction": tuple(map(str, lower_um)),
                "l2_witness_xyxy": align_l2(intersect(box, projected), RADIUS),
                "historical_l0_anchor_overlap_px": area(
                    intersect(box, source["historical_anchor_l0_xyxy"])
                ),
                "context_inside_historical_l2_projection": area(
                    intersect(box, projected)
                )
                == area(box),
            }
        boxes = tuple(row["native_xyxy"] for row in member_rows.values())
        pieces = requests(boxes, source["historical_l2_xyxy"])
        unique, overlap = verify_cover(boxes, pieces)
        require(
            area(
                intersect(*(row["central_native_xyxy"] for row in member_rows.values()))
            )
            == 0,
            "The original comparison footprints overlap",
        )
        plan.append(
            {
                "pair_id": f"p{idx:02d}",
                "case_pair": pair["case_pair"],
                "outcome_role": pair["outcome_role"],
                "field_role": pair["field_role"],
                "primary": pair["field_role"] == "low_epithelial_target",
                "source": source,
                "members": member_rows,
                "chunks": pieces,
                "unique_area": unique,
                "seam_pair_area": overlap,
            }
        )
    require(
        sum(row["primary"] for row in plan) == 4
        and len({row["source"]["source_locator_owner_only"] for row in plan}) == 4,
        "The four balanced primary and one auxiliary fields changed",
    )
    chunks = [piece for row in plan for piece in row["chunks"]]
    rgb = sum(3 * area(piece["native_xyxy"]) for piece in chunks)
    cap = sum(piece["body_cap_bytes"] for piece in chunks)
    require(
        cap == rgb + len(chunks) * e420.PNG_ALLOWANCE
        and rgb == sum(3 * math.prod(piece["size_xy"]) for piece in chunks),
        "Independent body-cap recomputation disagrees",
    )
    members = [member for row in plan for member in row["members"].values()]
    return {
        "experiment": "E448",
        "e445_owner_plan_sha256": E445_SHA,
        "e420_worker_sha256": E420_WORKER,
        "pairs_owner_only": plan,
        "budget": {
            "source_slides": 4,
            "registered_fields": 5,
            "primary_pairs": 4,
            "auxiliary_pairs": 1,
            "output_native_frames": 10,
            "native_requests": len(chunks),
            "cumulative_decoded_rgb_bytes": rgb,
            "compressed_png_body_cap_bytes": cap,
            "largest_response_cap_bytes": max(p["body_cap_bytes"] for p in chunks),
            "max_chunk_axes_xy": [
                max(p["size_xy"][axis] for p in chunks) for axis in (0, 1)
            ],
            "unique_context_native_pixels": sum(row["unique_area"] for row in plan),
            "pairwise_exact_chunk_seam_pixels": sum(
                row["seam_pair_area"] for row in plan
            ),
            "direct_members_with_exact_l0_anchor_overlap": sum(
                m["historical_l0_anchor_overlap_px"] > 0 for m in members
            ),
            "direct_member_anchor_overlap_pixels": sum(
                m["historical_l0_anchor_overlap_px"] for m in members
            ),
            "members_partly_beyond_historical_l2": sum(
                not m["context_inside_historical_l2_projection"] for m in members
            ),
            "min_chunk_l2_witness_axes_xy": [
                min(
                    p["l2_witness_xyxy"][axis + 2] - p["l2_witness_xyxy"][axis]
                    for p in chunks
                )
                for axis in (0, 1)
            ],
            "historical_png_bytes_to_read_only_during_approved_execution": sum(
                f["bytes"] for row in plan for f in row["source"]["files"].values()
            ),
        },
    }


def register_native(rgb, native_box, known_l2, historical_box, witness):
    """Place by exact native coordinates, scoring candidate native phases on archived L2."""
    require(
        rgb.dtype == known_l2.dtype == np.uint8
        and rgb.shape == (*shape(native_box), 3)
        and known_l2.shape == (*shape(historical_box), 3)
        and min(shape(witness)) >= 120
        and area(intersect(witness, historical_box)) == area(witness),
        "Native registration witness has inconsistent bounds or scale",
    )
    ys = np.arange(witness[1], witness[3], STRIDE)
    xs = np.arange(witness[0], witness[2], STRIDE)
    reference = known_l2[np.ix_(ys - historical_box[1], xs - historical_box[0])].mean(
        axis=-1
    )
    require(
        reference.std() >= 5,
        "Historical L2 registration witness has insufficient texture",
    )
    reference -= reference.mean()
    norm = np.sqrt(np.square(reference).sum())
    gray = rgb.sum(axis=2, dtype=np.uint16)
    integral = (
        np.pad(gray, ((1, 0), (1, 0))).cumsum(axis=0, dtype=np.int64).cumsum(axis=1)
    )
    native_y = FACTOR * ys - native_box[1]
    native_x = FACTOR * xs - native_box[0]
    require(
        native_y[0] >= RADIUS
        and native_x[0] >= RADIUS
        and native_y[-1] + FACTOR + RADIUS <= gray.shape[0]
        and native_x[-1] + FACTOR + RADIUS <= gray.shape[1],
        "Native witness search would leave the exact delivered support",
    )
    scores = []
    for dy in range(-RADIUS, RADIUS + 1):
        y = native_y + dy
        vertical = integral[y + FACTOR, :] - integral[y, :]
        for dx in range(-RADIUS, RADIUS + 1):
            x = native_x + dx
            projected = (vertical[:, x + FACTOR] - vertical[:, x]).astype(np.float64)
            if projected.std() < 5 * FACTOR**2 * 3:
                continue
            projected -= projected.mean()
            corr = np.sum(projected * reference) / (
                norm * np.sqrt(np.square(projected).sum())
            )
            scores.append((float(corr), dx, dy))
    top = sorted(scores, reverse=True)[:2]
    require(
        len(top) == 2
        and top[0][0] >= MIN_L2_NCC
        and top[0][0] - top[1][0] >= MIN_UNIQUE_GAP,
        "Native placement is weak, blank, periodic or ambiguous against the archived L2 field",
    )
    return {
        "archived_l2_correlation": top[0][0],
        "unique_phase_gap": top[0][0] - top[1][0],
        "native_phase_xy": [top[0][1], top[0][2]],
        "evaluated_l2_samples": len(xs) * len(ys),
    }


def calibrate(source, historic, anchor):
    anchor_box, old_l2 = (
        source["historical_anchor_l0_xyxy"],
        source["historical_l2_xyxy"],
    )
    result = register_native(
        anchor, anchor_box, historic, old_l2, align_l2(anchor_box, RADIUS)
    )
    require(
        max(map(abs, result["native_phase_xy"])) <= 2,
        "Archived L0 anchor did not independently verify nominal native placement",
    )
    return result


def verify_placement(rgb, box, source, historic, anchor, calibrated, witness):
    result = register_native(rgb, box, historic, source["historical_l2_xyxy"], witness)
    require(
        result["native_phase_xy"] == calibrated["native_phase_xy"],
        "Restored region disagrees with the historical native-anchor placement witness",
    )
    native_anchor = source["historical_anchor_l0_xyxy"]
    common = intersect(box, native_anchor)
    if area(common):
        e440.verify_overlap(rgb, box, native_anchor, anchor, common)
    return result | {"exact_historical_l0_overlap_pixels": area(common)}


def read_references(source):
    arrays = []
    for kind, box in (
        ("crop", source["historical_l2_xyxy"]),
        ("anchor", source["historical_anchor_l0_xyxy"]),
    ):
        record = source["files"][kind]
        path = Path(record["owner_only_path"])
        payload = e420.read_private(path, record["sha256"], limit=record["bytes"])
        require(
            len(payload) == record["bytes"],
            "Historical PNG bytes changed before registration",
        )
        arrays.append(e420.decode_png(payload, shape(box)[::-1]))
    return arrays


def save_rgb(path, raster):
    with path.open("xb") as stream:
        np.save(stream, raster, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    return e420.read_private(path, digest_only=True)


def restore(plan, out, *, actual_fetch=e420.fetch, reference_loader=read_references):
    """Restore only the sealed union and publish all ten contexts atomically."""
    e420.private_directory(out.parent)
    require(
        not out.exists() and not out.is_symlink(),
        "Use a fresh private E448 destination",
    )
    budget = plan["budget"]
    require(
        shutil.disk_usage(out.parent).free >= 10 * SIDE * SIDE * 3 + 256_000_000,
        "Scoped owner-private staging has insufficient free space",
    )
    counts = {
        "attempted_requests": 0,
        "verified_responses": 0,
        "compressed_bytes": 0,
        "reserved_compressed_bytes": 0,
        "compared_exact_chunk_seam_pixels": 0,
        "compared_exact_member_anchor_pixels": 0,
        "restored_complete_members": 0,
    }
    staging = Path(tempfile.mkdtemp(prefix=".e448-partial-", dir=out.parent))
    receipts = []
    try:
        # Rehash and calibrate all original sources before using the managed read allowance.
        references = {}
        for pair in plan["pairs_owner_only"]:
            source = pair["source"]
            historic, anchor = reference_loader(source)
            references[pair["pair_id"]] = (
                historic,
                anchor,
                calibrate(source, historic, anchor),
            )
        for pair in plan["pairs_owner_only"]:
            source = pair["source"]
            historic, anchor, phase = references[pair["pair_id"]]
            members = pair["members"]
            bounds = union_box([row["native_xyxy"] for row in members.values()])
            restored = np.empty((*shape(bounds), 3), dtype=np.uint8)
            filled = np.zeros(shape(bounds), dtype=bool)
            prior_chunks, chunk_receipts = [], []
            for piece in pair["chunks"]:
                counts["attempted_requests"] += 1
                counts["reserved_compressed_bytes"] += piece["body_cap_bytes"]
                require(
                    counts["attempted_requests"] <= budget["native_requests"]
                    and counts["reserved_compressed_bytes"]
                    <= budget["compressed_png_body_cap_bytes"],
                    "Exact response count or compressed budget exceeded",
                )
                raw = actual_fetch(piece, source["source_locator_owner_only"])
                require(
                    0 < len(raw) <= piece["body_cap_bytes"],
                    "Exact bounded PNG body exceeds its reservation",
                )
                counts["compressed_bytes"] += len(raw)
                require(
                    counts["compressed_bytes"]
                    <= budget["compressed_png_body_cap_bytes"],
                    "Cumulative compressed PNG budget exceeded",
                )
                rgb = e420.decode_png(raw, piece["size_xy"])
                box = piece["native_xyxy"]
                registration = verify_placement(
                    rgb, box, source, historic, anchor, phase, piece["l2_witness_xyxy"]
                )
                for prior_box, prior_rgb in prior_chunks:
                    common = intersect(box, prior_box)
                    if area(common):
                        e440.verify_overlap(rgb, box, prior_box, prior_rgb, common)
                        counts["compared_exact_chunk_seam_pixels"] += area(common)
                restored[sl(box, bounds)] = rgb
                filled[sl(box, bounds)] = True
                counts["verified_responses"] += 1
                prior_chunks.append((box, rgb))
                chunk_receipts.append(
                    registration
                    | {"body_sha256": e420.digest(raw), "compressed_bytes": len(raw)}
                )
            member_receipts = []
            for member in members.values():
                box = member["native_xyxy"]
                require(
                    bool(filled[sl(box, bounds)].all())
                    and int(filled.sum()) == pair["unique_area"],
                    "Recovered context omitted pixels or added outside support",
                )
                rgb = restored[sl(box, bounds)]
                witness = verify_placement(
                    rgb, box, source, historic, anchor, phase, member["l2_witness_xyxy"]
                )
                require(
                    witness["exact_historical_l0_overlap_pixels"]
                    == member["historical_l0_anchor_overlap_px"],
                    "Exact archived anchor intersection arithmetic changed",
                )
                name = f"{member['id']}.rgb.npy"
                digest = save_rgb(staging / name, rgb)
                counts["restored_complete_members"] += 1
                counts["compared_exact_member_anchor_pixels"] += witness[
                    "exact_historical_l0_overlap_pixels"
                ]
                member_receipts.append(
                    member | witness | {"rgb_filename": name, "rgb_sha256": digest}
                )
            receipts.append(
                {
                    "pair_id": pair["pair_id"],
                    "primary": pair["primary"],
                    "source_evidence": source,
                    "anchor_calibration": phase,
                    "chunks": chunk_receipts,
                    "members": member_receipts,
                }
            )
        require(
            counts["attempted_requests"]
            == counts["verified_responses"]
            == budget["native_requests"]
            and counts["reserved_compressed_bytes"]
            == budget["compressed_png_body_cap_bytes"]
            and counts["compared_exact_chunk_seam_pixels"]
            == budget["pairwise_exact_chunk_seam_pixels"]
            and counts["compared_exact_member_anchor_pixels"]
            == budget["direct_member_anchor_overlap_pixels"]
            and counts["restored_complete_members"] == budget["output_native_frames"],
            "Exact response, seam, and ten-member restoration ledgers did not close",
        )
        receipt = {
            "experiment": "E448",
            "plan_sha256": e420.digest(e420.encoded(plan)),
            "counts": counts,
            "pairs_owner_only": receipts,
        }
        e420.write_private(staging / "restoration.private.json", e420.encoded(receipt))
        os.rename(staging, out)
    except (OSError, ValueError, SyntaxError, KeyboardInterrupt):
        shutil.rmtree(staging)
        raise e420.GateError(
            "E448 stopped at the first failed transport, provenance, or placement gate"
        ) from None
    return {
        "experiment": "E448",
        "status": "verified_ten_complete_private_contexts",
        "counts": counts,
        "restoration_receipt_sha256": e420.digest(e420.encoded(receipt)),
    }


def expect_failure(action):
    try:
        action()
    except e420.GateError:
        return
    raise e420.GateError("A negative synthetic test was accepted")


def synthetic_texture(box):
    x = np.arange(box[0], box[2], dtype=np.uint64)[None, :]
    y = np.arange(box[1], box[3], dtype=np.uint64)[:, None]
    raw = (x + 1) * 5843 + (y + 3) * 3439 + (x * y) * 5695
    raw = ((raw ^ (raw >> 12)) * 1545749) >> 12
    base = (raw & 255).astype(np.uint8)
    return np.stack((base, base, base), axis=-1)


def synthetic_l2(box, texture=synthetic_texture):
    projected = texture(tuple(edge * FACTOR for edge in box))
    return (
        projected.reshape(shape(box)[0], FACTOR, shape(box)[1], FACTOR, 3)
        .mean(axis=(1, 3))
        .round()
        .astype(np.uint8)
    )


def png(rgb):
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def test_transport():
    body = png(synthetic_texture((0, 0, 8, 8)))
    piece = {"start_xy": (16, 20), "size_xy": (8, 8), "body_cap_bytes": len(body)}

    class Response:
        def __init__(self, status=200, headers=None, raw=body):
            self.status = status
            self.headers = (
                headers
                if headers is not None
                else [("Content-Type", "image/png"), ("Content-Length", str(len(raw)))]
            )
            self.raw = raw

        def getheaders(self):
            return self.headers

        def read(self, n):
            require(n <= len(body), "Synthetic HTTP client exceeded the reservation")
            return self.raw[:n]

    def fetch(response):
        class Connection:
            def __init__(self, host, port, timeout):
                require(
                    host == e420.HOST and port == 443 and timeout == 24,
                    "Transport destination changed",
                )

            def request(self, method, route, headers):
                require(
                    method == "GET"
                    and route
                    == f"{e420.PREFIX}/slides/region/level/0/start/16/20/size/8/8?slide_id=synthetic.svs&image_format=png"
                    and headers["Accept-Encoding"] == "identity",
                    "Transport request framing changed",
                )

            def getresponse(self):
                return response

            def close(self):
                pass

        return e420.fetch(piece, "synthetic.svs", connect=Connection)

    require(fetch(Response()) == body, "Exact synthetic declared PNG failed")
    expect_failure(lambda: fetch(Response(status=302)))
    expect_failure(
        lambda: fetch(
            Response(
                headers=[
                    ("Content-Type", "image/png"),
                    ("Content-Length", str(len(body) + 1)),
                ]
            )
        )
    )
    expect_failure(
        lambda: fetch(
            Response(
                headers=[
                    ("Content-Type", "image/png"),
                    ("Content-Length", str(len(body))),
                    ("Content-Length", str(len(body))),
                ]
            )
        )
    )
    expect_failure(
        lambda: fetch(
            Response(
                headers=[
                    ("Content-Type", "image/png"),
                    ("Content-Length", str(len(body))),
                ],
                raw=body[:-1],
            )
        )
    )
    expect_failure(lambda: e420.decode_png(body, (8, 7)))


def test_registration():
    historic_box = (18, 19, 170, 172)
    native_box = (73, 78, 678, 683)
    source = {
        "historical_l2_xyxy": historic_box,
        "historical_anchor_l0_xyxy": (100, 100, 612, 612),
    }
    anchor = synthetic_texture(source["historical_anchor_l0_xyxy"])
    historic = synthetic_l2(historic_box)
    calibrated = calibrate(source, historic, anchor)
    require(
        calibrated["native_phase_xy"] == [0, 0],
        "Synthetic known anchor did not recover exact zero phase",
    )
    witness = align_l2(native_box, RADIUS)
    rgb = synthetic_texture(native_box)
    registration = verify_placement(
        rgb, native_box, source, historic, anchor, calibrated, witness
    )
    require(
        registration["exact_historical_l0_overlap_pixels"] == ANCHOR**2,
        "Exact synthetic anchor pixel count changed",
    )
    displaced = synthetic_texture(
        (native_box[0] + 1, native_box[1], native_box[2] + 1, native_box[3])
    )
    displacement = register_native(
        displaced, native_box, historic, historic_box, witness
    )
    require(
        displacement["native_phase_xy"] == [-1, 0],
        "Independent native search missed the known one-pixel shift",
    )
    expect_failure(
        lambda: verify_placement(
            displaced, native_box, source, historic, anchor, calibrated, witness
        )
    )
    expect_failure(
        lambda: register_native(
            np.zeros_like(rgb), native_box, historic, historic_box, witness
        )
    )

    def periodic(box):
        pattern = np.array([4, 212, 25, 82, 241, 53, 166, 119], dtype=np.uint8)
        xs = np.arange(box[0], box[2])[None, :]
        ys = np.arange(box[1], box[3])[:, None]
        grid = ((pattern[ys % 8].astype(int) + pattern[xs % 8]) // 2).astype(np.uint8)
        return np.stack((grid, grid, grid), axis=-1)

    expect_failure(
        lambda: register_native(
            periodic(native_box),
            native_box,
            synthetic_l2(historic_box, periodic),
            historic_box,
            witness,
        )
    )
    overlap = (515, 544, 576, 619)
    shifted = (overlap[0] + 1, overlap[1], overlap[2] + 1, overlap[3])
    expect_failure(
        lambda: e440.verify_overlap(
            synthetic_texture(shifted), overlap, native_box, rgb, overlap
        )
    )


def verify_scope(args):
    rebuilt = build_plan(args)
    expected = e420.read_private(args.scope, PLAN_SHA, limit=200_000)
    require(
        PLAN_SHA is not None and e420.encoded(rebuilt) == expected,
        "Owner-only managed scope did not reproduce",
    )
    return rebuilt


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "approved-local"))
    for name in ("e445-plan", "e339-root", "e344-root", "scope"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--authorization", choices=(MANAGED_SCOPE,))
    args = parser.parse_args()
    try:
        plan = verify_scope(args)
        if args.stage == "prepare":
            test_transport()
            test_registration()
            output = {
                "experiment": "E448",
                "stage": "offline_prepared_managed_execution_pending",
                "scope_sha256": PLAN_SHA,
                "worker_sha256": e440.sha_file(Path(__file__)),
                "verified_budget": plan["budget"],
                "synthetic_exact_and_negative_registration_verified": True,
                "synthetic_transport_gates_verified": True,
                "real_rgb_bodies_opened": 0,
                "requests_sent": 0,
            }
        else:
            require(
                args.out is not None and args.authorization == MANAGED_SCOPE,
                "Separately reviewed exact E448 command required",
            )
            output = restore(plan, args.out)
        print(e420.encoded(output).decode(), end="")
    except (OSError, KeyError, TypeError, ValueError):
        raise SystemExit(
            "E448 stopped on an exact scope, registration, or transport gate."
        ) from None


if __name__ == "__main__":
    main()
