"""Verify exact compressed P13 scout tiles and apply the original E346 matcher."""

import argparse
import gzip
import hashlib
import importlib
import io
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage

from scripts.ml.audit_e341_lyon_m2_native_structure import hash_file, require, write
from scripts.ml.audit_e343_lyon_m2_registration import darkness, offsets
from scripts.ml.audit_e368_p13_preview_landmarks import get_json, scout_plan


LOCK_SHA = "b75aaa234797102dcae999f1395885937f61bada34e038f2aedfbe424eec46c8"


def load_matcher(expected):
    code = Path(__file__).with_name("audit_e346_lyon_m2_native_registration.py")
    require(hash_file(code) == expected, "Original E346 matcher changed")
    sys.path.insert(0, str(code.parent))
    try:
        return importlib.import_module(code.stem).score_landmark
    finally:
        sys.path.pop(0)


def decode(deflate, expected):
    handle = zlib.decompressobj()
    pixels = handle.decompress(deflate, expected + 1)
    require(
        handle.eof
        and len(pixels) == expected
        and not handle.unused_data
        and not handle.unconsumed_tail,
        "Deflate response is not exactly one complete expected RGB8 tile stream",
    )
    require(
        tifffile.TIFF.DECOMPRESSORS[8](deflate) == pixels,
        "Independent TIFF Deflate codec output differs",
    )
    return pixels


def pixels_in_rect(lock, raw, plan, native):
    x0, y0, x1, y1 = plan["rect_inclusive_xyxy"]
    image = np.empty((y1 - y0 + 1, x1 - x0 + 1, 3), dtype=np.uint8)
    occupancy = np.zeros(image.shape[:2], dtype=bool)
    root = native["levels"][0]
    tw, th = root["tile_size_xy"]
    require(
        root["compression_code"] == 8 and root["predictor_code"] == 1,
        "Expected fixed Deflate and no predictor",
    )
    receipts = []
    for row in plan["ranges"]:
        tile_id = row["tile_id"]
        start, stop, n = row["start"], row["end_inclusive"], row["bytes"]
        tx, ty = row["tile_xy"]
        columns, _ = root["tile_grid_xy"]
        require(
            tile_id == ty * columns + tx
            and n == stop - start + 1
            and root["tile_offsets"][tile_id] == start
            and root["tile_bytecounts"][tile_id] == n,
            "Scout range changed from structural tile index",
        )
        body = raw / f"tile-{tile_id}.deflate"
        headers = (raw / f"tile-{tile_id}.headers").read_text().splitlines()
        header_fields = dict(
            line.lower().split(": ", 1) for line in headers if ": " in line
        )
        expected = f"bytes {start}-{stop}/{lock['size']}"
        require(
            headers[0].split()[1] == "206"
            and header_fields.get("content-range") == expected
            and header_fields.get("content-length") == str(n)
            and header_fields.get("content-encoding", "identity") == "identity"
            and body.stat().st_size == n,
            "Native tile did not return the exact 206 fragment",
        )
        data = np.frombuffer(
            decode(body.read_bytes(), th * tw * 3), dtype=np.uint8
        ).reshape((th, tw, 3))
        top, left = ty * th, tx * tw
        xa, ya, xb, yb = (
            max(x0, left),
            max(y0, top),
            min(x1 + 1, left + tw),
            min(y1 + 1, top + th),
        )
        dst = np.s_[ya - y0 : yb - y0, xa - x0 : xb - x0]
        require(
            xa < xb and ya < yb and not np.any(occupancy[dst]),
            "Scout rectangle reconstruction overlaps or escapes exact bounds",
        )
        image[dst] = data[ya - top : yb - top, xa - left : xb - left]
        occupancy[dst] = True
        receipts.append(
            row
            | {
                "status": 206,
                "content_range": expected,
                "body_sha256": hash_file(body),
                "decoded_bytes": data.nbytes,
            }
        )
    require(np.all(occupancy), "A native scout RGB pixel is missing")
    return image, receipts


def confirmation_plan(native, receipt, selected, matrix, rounded, binding, search, cap):
    shape = receipt["author_preview_dimensions_xy"]
    scale = binding["source"]["geo_hires_scalef"]
    radius = (binding["landmarks"]["patch_side_preview_px"] // 2 + search + 3) / scale
    plans = {}
    for role, row in selected["landmarks"].items():
        if role != "scout_fit":
            projected = offsets(binding, shape, [row["xy"]], [matrix], rounded)
            plans[role] = scout_plan(native, projected, radius)
    fit, holdout = {}, {}
    for role, plan in plans.items():
        group = fit if role.startswith("fit_") else holdout
        group.update({row["tile_id"]: row for row in plan["ranges"]})
    scout = {row["tile_id"] for row in selected["candidate_scout"]["ranges"]}
    fit_new = [fit[k] for k in sorted(fit.keys() - scout)]
    holdout_new = [holdout[k] for k in sorted(holdout.keys() - scout - fit.keys())]
    n = len(scout) + len(fit_new) + len(holdout_new)
    size = selected["candidate_scout"]["bytes"] + sum(
        x["bytes"] for x in fit_new + holdout_new
    )
    return {
        "exact_landmark_plans": plans,
        "new_fit_ranges": fit_new,
        "new_holdout_only_ranges": holdout_new,
        "new_fit_bytes": sum(x["bytes"] for x in fit_new),
        "new_holdout_only_bytes": sum(x["bytes"] for x in holdout_new),
        "combined_ranges_including_scout": n,
        "combined_bytes_including_scout": size,
        "passes_original_cap": n <= cap["max_combined_native_ranges"]
        and size <= cap["max_combined_native_bytes"],
        "heldout_must_remain_excluded_from_fitting": True,
    }


def run(args):
    lock = get_json(args.lock, LOCK_SHA)
    pins = lock["pins"]
    e367 = get_json(args.e367, pins["e367_tile_index"])
    e368 = get_json(args.e368, pins["e368_scout_plan"])
    inherited = get_json(args.e343, pins["e343_predeclared_matcher"])
    selected = e368["landmark_plan"]
    plan = selected["candidate_scout"]
    source = e367["exact_publisher_head"]["native_canonical"]
    require(
        selected["status"] == "qualified_bounded_compressed_tile_scout"
        and source["url"] == lock["source"]
        and source["content_length"] == lock["size"]
        and plan["bytes"] == lock["approved_scout_bytes"]
        and [[r["start"], r["end_inclusive"]] for r in plan["ranges"]] == lock["ranges"]
        and hash_file(args.preview) == e368["accepted"]["preview"]["sha256"],
        "Exact E368 scout or E367 asset changed",
    )
    with gzip.open(args.preview, "rb") as stream:
        cap = inherited["source"]["preview_max_expanded_bytes"]
        png = stream.read(cap + 1)
    require(
        len(png) <= cap
        and hashlib.sha256(png).hexdigest() == e368["author_preview_png_sha256"],
        "Exact author preview changed",
    )
    with Image.open(io.BytesIO(png)) as image:
        preview = darkness(np.asarray(image))
    native = e367["native_structure"]
    scale = e368["loupe_geometry"]["geo_hires_scalef"]
    rgb, accepted = pixels_in_rect(lock, args.raw, plan, native)
    antialias = ndimage.gaussian_filter(
        darkness(rgb), sigma=0.45 / scale, truncate=3.0, mode="nearest"
    )
    opt = inherited["geometry"]
    thresholds = inherited["registration"]
    matcher = load_matcher(pins["e346_matcher_worker"])
    binding = {
        "source": {
            "native_shape_xy": native["ome_dimensions_xy"],
            "geo_hires_scalef": scale,
        },
        "landmarks": inherited["landmarks"],
    }
    matrices = np.asarray(opt["candidate_matrices_xy_order"])
    rect = np.asarray(plan["rect_inclusive_xyxy"])
    shape = e368["author_preview_dimensions_xy"]
    point = selected["landmarks"]["scout_fit"]["xy"]
    fits = [
        matcher(
            binding,
            preview,
            shape,
            point,
            matrix,
            np.zeros(2),
            opt["scout_max_translation_preview_equivalent_px_per_axis"],
            rect,
            antialias,
        )
        for matrix in matrices
    ]
    best, second = sorted(range(len(fits)), key=lambda i: (-fits[i]["correlation"], i))[
        :2
    ]
    top = fits[best]
    margin = top["correlation"] - fits[second]["correlation"]
    eligible = (
        top["interior_peak"]
        and top["correlation"] >= thresholds["minimum_scout_correlation"]
        and margin >= thresholds["minimum_scout_margin_over_next_orientation"]
        and top["within_orientation_margin"]
        >= thresholds["minimum_scout_margin_over_next_position_outside_3_px_chebyshev"]
    )
    result = {
        "experiment": "E370",
        "protocol_sha256": LOCK_SHA,
        "accepted_tiles": accepted,
        "accepted_native_body_bytes": sum(r["bytes"] for r in accepted),
        "independent_deflate_decode_and_full_pixel_coverage": True,
        "native_scout_pixels": rgb.shape[0] * rgb.shape[1],
        "native_scout_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "scores_by_matrix_index": fits,
        "best_matrix_index": best,
        "best_matrix": matrices[best].tolist(),
        "orientation_margin": margin,
        "passes_scout_gate": bool(eligible),
        "native_transform_verified": False,
        "holdout_image_bytes_read": 0,
        "status": "abstained_after_native_scout",
    }
    if eligible:
        rounded = np.rint(top["translation_xy_preview_equivalent"]).astype(int)
        result["confirmation_plan"] = confirmation_plan(
            native,
            e368,
            selected,
            matrices[best],
            rounded,
            binding,
            opt[
                "later_max_translation_from_rounded_scout_preview_equivalent_px_per_axis"
            ],
            inherited["transport"],
        )
        result["status"] = (
            "qualified_scout_planned_confirmation"
            if result["confirmation_plan"]["passes_original_cap"]
            else "qualified_scout_confirmation_abstained_under_original_combined_cap"
        )
        result["rounded_scout_translation_xy_preview_equivalent"] = rounded.tolist()
        result["scout_offset_xy_before_any_holdout"] = (
            (np.asarray(native["ome_dimensions_xy"]) - 1) / 2
            + (
                np.asarray(top["translation_xy_preview_equivalent"])
                - matrices[best] @ ((np.asarray(shape) - 1) / 2)
            )
            / scale
        ).tolist()
    return result


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "e367", "e368", "e343", "raw", "preview", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, run(args))


if __name__ == "__main__":
    main()
