"""Freeze a bounded Deflate-tile scout from the exact P13 author preview."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull

from scripts.ml.audit_e341_lyon_m2_native_structure import hash_file, require, write
from scripts.ml.audit_e343_lyon_m2_registration import darkness, landmark_score, offsets
from scripts.ml.audit_e356_lyon_m5_roi_scout import decode_preview


LOCK_SHA = "68766134cc53a715158f3915ea82d6a15049ae994a2c1b3e0820abfc6fdbe2e6"


def get_json(path, expected):
    require(hash_file(path) == expected, "Pinned preview or geometry source changed")
    return json.loads(path.read_bytes())


def verify_transport(path, item):
    headers = path.with_suffix(path.suffix + ".headers").read_text().splitlines()
    result = dict(line.lower().split(": ", 1) for line in headers if ": " in line)
    require(
        path.name == item["url"].rsplit("/", 1)[-1]
        and path.stat().st_size == item["compressed_bytes"]
        and headers[0].split()[1] == "200"
        and result.get("content-length") == str(item["compressed_bytes"])
        and result.get("content-encoding", "identity") == "identity"
        and "content-range" not in result,
        "Exact author body response failed",
    )
    return {
        "url": item["url"],
        "bytes": item["compressed_bytes"],
        "sha256": hash_file(path),
    }


def align_sidecars(path, positions, receipt, cap):
    location = receipt["selected"]["files"]["spatial_tissue_positions.csv.gz"]
    require(hash_file(positions) == location["sha256"], "Frozen GEO positions changed")
    with gzip.open(positions, "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    geo = {
        (int(r["array_row"]), int(r["array_col"])): [
            int(r["pxl_col_in_fullres"]),
            int(r["pxl_row_in_fullres"]),
            int(r["in_tissue"]),
        ]
        for r in rows
    }
    with gzip.open(path, "rb") as stream:
        raw = stream.read(cap + 1)
    require(len(raw) <= cap, "Loupe alignment JSON exceeds decode cap")
    authored = json.loads(raw)
    oligo = {(item["row"], item["col"]): item for item in authored["oligo"]}
    require(
        len(oligo) == len(authored["oligo"]) == len(rows) == len(geo) == 4992
        and set(oligo) == set(geo)
        and all(bool(geo[k][2]) == oligo[k].get("tissue", False) for k in geo)
        and all(type(o.get("tissue", False)) is bool for o in oligo.values()),
        "Author oligo and GEO coordinates differ in lattice or in-tissue labels",
    )
    x = np.asarray([[oligo[k]["imageX"], oligo[k]["imageY"]] for k in geo])
    y = np.asarray([geo[k][:2] for k in geo])
    fit, *_ = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)
    residual = np.linalg.norm(np.c_[x, np.ones(len(x))] @ fit - y, axis=1)
    scales = receipt["official_geo_scales"]
    hires = scales["tissue_hires_scalef"]
    direct = np.linalg.norm(x / hires - y, axis=1)
    raw_xy = np.asarray([[oligo[k]["x"], oligo[k]["y"]] for k in geo])
    layout_design = np.c_[raw_xy, np.ones(len(raw_xy))]
    layout_fit, *_ = np.linalg.lstsq(layout_design, y, rcond=None)
    fiducials = authored["fiducial"]
    require(
        len(fiducials) == 490
        and len({(f["row"], f["col"]) for f in fiducials}) == len(fiducials)
        and all(
            all(math.isfinite(f[z]) for z in ("x", "y", "imageX", "imageY"))
            for f in fiducials
        ),
        "Declared fiducial layout or image positions changed",
    )
    design_pitch = []
    for dr, dc in ((0, 2), (1, 1), (1, -1)):
        values = [
            math.dist(
                (a["x"], a["y"]),
                (oligo[(r + dr, c + dc)]["x"], oligo[(r + dr, c + dc)]["y"]),
            )
            for (r, c), a in oligo.items()
            if (r + dr, c + dc) in oligo
        ]
        design_pitch.append(float(np.median(values)))
    return {
        "loupe_oligos": len(oligo),
        "all_array_and_tissue_values_exact": True,
        "loupe_fiducials": len(authored.get("fiducial", [])),
        "loupe_area": authored.get("area"),
        "loupe_serial": authored.get("serialNumber"),
        "loupe_fiducials_with_shape_name": sum("fidName" in row for row in fiducials),
        "loupe_xy_to_geo_fullres_xy_affine": fit.T.tolist(),
        "loupe_affine_max_geo_fullres_pixel_residual": float(residual.max()),
        "median_direct_divide_hires_scale_error_geo_fullres_px": float(
            np.median(direct)
        ),
        "loupe_declares_cytassist_transform": bool(
            authored.get("cytAssistInfo", {}).get("transformImages")
        ),
        "oligo_layout_xy_to_geo_fullres_singular_values_px_per_declared_unit": np.linalg.svd(
            layout_fit[:2], compute_uv=False
        ).tolist(),
        "median_declared_layout_delta_by_three_oligo_pitch_directions": design_pitch,
        "physical_layout_units_explicitly_encoded_in_loupe": False,
        "geo_hires_scalef": hires,
        "serialized_loupe_transform_matches_native_tiff": False,
    }


def strata_centers(shape, analysis_centers, roi, policy):
    """Use E346 ROI strata in the author's preview pixel grid."""
    pairs = [sorted((tuple(p), tuple(q))) for p, q in combinations(analysis_centers, 2)]
    first, last = min(pairs, key=lambda a: (-math.dist(*a), *a))
    u = np.subtract(last, first) / math.dist(first, last)
    axes = np.stack((u, [-u[1], u[0]]))
    lo, hi = (
        np.min(analysis_centers @ axes.T, axis=0),
        np.max(analysis_centers @ axes.T, axis=0),
    )
    width, height = shape
    mx, my = (width - 1) / 2, (height - 1) / 2
    half = policy["scout_center_candidate_max_per_axis_preview_px"]
    step = policy["outer_grid_step_preview_px"]
    scout = [
        (x, y)
        for y in range(math.ceil(my - half), math.floor(my + half) + 1)
        for x in range(math.ceil(mx - half), math.floor(mx + half) + 1)
    ]
    grid = np.array(
        [(x, y) for y in range(0, height, step) for x in range(0, width, step)]
    )
    oriented = grid @ axes.T
    low, high = roi["outward_additional_interval_preview_px"]
    strata = {"scout_fit": scout}
    for role, u_sign, v_sign in roi["outer_role_and_sign_pairs"]:
        signs = np.array([u_sign, v_sign])
        distance = signs * (oriented - np.where(signs < 0, lo, hi))
        strata[role] = grid[
            np.all((low <= distance) & (distance <= high), axis=1)
        ].tolist()
    return strata


def scout_plan(native, candidate_centers, radius):
    row = native["levels"][0]
    x0, y0 = np.floor(np.min(candidate_centers, axis=0) - radius).astype(int).tolist()
    x1, y1 = np.ceil(np.max(candidate_centers, axis=0) + radius).astype(int).tolist()
    w, h = row["dimensions_xy"]
    tx, ty = row["tile_size_xy"]
    width, _ = row["tile_grid_xy"]
    require(
        0 <= x0 <= x1 < w and 0 <= y0 <= y1 < h, "Scout would reach outside exact TIFF"
    )
    records = []
    for yy in range(y0 // ty, y1 // ty + 1):
        for xx in range(x0 // tx, x1 // tx + 1):
            tile = yy * width + xx
            start, size = row["tile_offsets"][tile], row["tile_bytecounts"][tile]
            records.append(
                {
                    "tile_id": tile,
                    "tile_xy": [xx, yy],
                    "start": start,
                    "end_inclusive": start + size - 1,
                    "bytes": size,
                }
            )
    return {
        "rect_inclusive_xyxy": [x0, y0, x1, y1],
        "bytes": sum(slot["bytes"] for slot in records),
        "ranges": records,
    }


def landmark_plan(rgb, e363, e367, policy, roi):
    scale = e363["official_geo_scales"]["tissue_hires_scalef"]
    base = e367["native_structure"]
    dims = base["ome_dimensions_xy"]
    height, width = rgb.shape[:2]
    shape = width, height
    require(
        np.max(np.abs(np.asarray(dims) * scale - shape)) <= 1,
        "Unexpected author preview extent relative to the TIFF",
    )
    geo = e363["coordinate_only_eligibility"]
    p = geo["chosen_interface_geo_fullres_xy"]
    centers = (
        np.vstack((np.mean(p, axis=0), geo["chosen_controls_geo_fullres_xy"])) * scale
    )
    require(
        np.all((centers >= 0) & (centers <= np.array(shape) - 1)),
        "Frozen E363 center outside preview",
    )
    matrices = np.array(policy["geometry"]["candidate_matrices_xy_order"])
    texture = policy["landmarks"]
    grid = darkness(rgb)
    selected, support = {}, {}
    for role, points in strata_centers(shape, centers, roi["strata"], texture).items():
        checked = [landmark_score(grid, x, y, matrices, texture) for x, y in points]
        eligible = [row for reason, row in checked if reason == "eligible"]
        support[role] = {
            "total": len(points),
            "eligible": len(eligible),
            "first_gate_counts": dict(Counter(reason for reason, _ in checked)),
        }
        if eligible:
            selected[role] = min(
                eligible, key=lambda row: (-row["rank"], row["xy"][1], row["xy"][0])
            )
    result = {
        "exact_preview_centers_xy": centers.tolist(),
        "landmark_support": support,
        "landmarks": selected,
    }
    absent = [role for role in support if role not in selected]
    if absent:
        return result | {
            "status": "abstained_before_native_reads",
            "unsupported_roles": absent,
        }
    points = np.array([x["xy"] for x in selected.values()])
    distance = min(math.dist(a, b) for a, b in combinations(points, 2))
    p0, p1, p2 = (
        np.array(selected[key]["xy"]) for key in ("scout_fit", "fit_1", "fit_2")
    )
    d1, d2 = p1 - p0, p2 - p0
    twice_area = int(abs(d1[0] * d2[1] - d1[1] * d2[0]))
    equations = ConvexHull(points).equations
    margin = float(np.min(-(centers @ equations[:, :2].T + equations[:, 2])))
    result |= {
        "minimum_pairwise_landmark_separation": distance,
        "fit_doubled_area": twice_area,
        "minimum_center_hull_margin": margin,
    }
    if (
        distance < texture["minimum_pairwise_center_distance_preview_px"]
        or twice_area < texture["minimum_fit_triangle_doubled_area_preview_px_squared"]
        or margin
        < roi["coverage"][
            "min_analysis_center_distance_inside_five_landmark_convex_hull_preview_px"
        ]
    ):
        return result | {
            "status": "abstained_before_native_reads",
            "reason": "inherited separation, noncollinearity or coverage gate failed",
        }
    binding = {"source": {"native_shape_xy": dims, "geo_hires_scalef": scale}}
    candidates = offsets(binding, shape, [p0], matrices, np.zeros(2))
    radius = (
        texture["patch_side_preview_px"] // 2
        + policy["geometry"]["scout_max_translation_preview_equivalent_px_per_axis"]
        + 3
    ) / scale
    plan = scout_plan(base, candidates, radius)
    if plan["bytes"] > policy["transport"]["max_scout_bytes"]:
        return result | {
            "status": "abstained_before_native_reads",
            "reason": "exact required compressed tiles exceed the original scout cap",
            "candidate_scout": plan,
        }
    return result | {
        "status": "qualified_bounded_compressed_tile_scout",
        "candidate_scout": plan,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "lock",
        "e363",
        "e367",
        "e343",
        "e346",
        "preview",
        "alignment",
        "positions",
        "output",
    ):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    lock = get_json(args.lock, LOCK_SHA)
    p = lock["pins"]
    e363 = get_json(args.e363, p["e363_coordinate_receipt"])
    e367 = get_json(args.e367, p["e367_native_receipt"])
    e343 = get_json(args.e343, p["e343_template_policy"])
    e346 = get_json(args.e346, p["e346_roi_policy"])
    for source, slot in (
        ("preview", "spatial_tissue_hires_image.png.gz"),
        ("alignment", "alignment.json.gz"),
    ):
        item = e363["selected"]["files"][slot]
        require(
            item["url"] == lock[source]["url"]
            and item["bytes"] == lock[source]["compressed_bytes"],
            "Wrong selected P13 file",
        )
    receipt = {
        key: verify_transport(getattr(args, key), lock[key])
        for key in ("preview", "alignment")
    }
    png, size = decode_preview(
        args.preview.read_bytes(), lock["preview"]["compressed_bytes"], e343["source"]
    )
    with Image.open(io.BytesIO(png)) as image:
        plan = landmark_plan(np.asarray(image), e363, e367, e343, e346)
    alignment = align_sidecars(
        args.alignment, args.positions, e363, lock["alignment"]["maximum_decoded_bytes"]
    )
    write(
        args.output,
        {
            "experiment": "E368",
            "protocol_sha256": LOCK_SHA,
            "accepted": receipt,
            "author_preview_dimensions_xy": size,
            "author_preview_png_sha256": hashlib.sha256(png).hexdigest(),
            "loupe_geometry": alignment,
            "landmark_plan": plan,
            "native_image_body_bytes_read": 0,
            "native_transform_verified": False,
            "scope_total_body_bytes": sum(r["bytes"] for r in receipt.values()),
        },
    )


if __name__ == "__main__":
    main()
