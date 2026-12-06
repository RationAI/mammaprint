"""Test whether fixed Lyon M2 analysis centers are bracketed by preview landmarks."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from audit_e343_lyon_m2_registration import (
    darkness,
    landmark_score,
    offsets,
    row_plan,
    sha,
    write_json,
)
from PIL import Image
from scipy.spatial import ConvexHull


def project_centers(selection, geo_positions, projected_scale):
    spots = json.loads(selection.read_text())
    with gzip.open(geo_positions, "rt", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    geo = {row[0]: tuple(map(int, row[1:])) for row in rows}
    endpoints = spots["exact_near_interface_spots"]
    controls = spots["separated_named_controls"]
    barcodes = [spot["barcode"] for spot in [*endpoints, *controls]]
    if (
        len(rows) != len(geo)
        or len(geo) != 4992
        or len(set(barcodes)) != 4
        or len(endpoints) != 2
        or len(controls) != 2
    ):
        raise ValueError("Frozen endpoint positions or original lattice changed")
    px = []
    for spot in [*endpoints, *controls]:
        tissue, _, _, row_px, col_px = geo[spot["barcode"]]
        if tissue != 1:
            raise ValueError("Frozen spot does not have an original in-tissue position")
        px.append((col_px * projected_scale, row_px * projected_scale))
    return np.vstack(((np.array(px[0]) + px[1]) / 2, px[2], px[3]))


def strata_centers(shape, analysis_centers, lock, prior):
    roi_pairs = [
        sorted((tuple(p), tuple(q))) for p, q in combinations(analysis_centers, 2)
    ]
    start, stop = min(roi_pairs, key=lambda a: (-math.dist(*a), *a))
    u = np.subtract(stop, start) / math.dist(start, stop)
    axes = np.stack((u, [-u[1], u[0]]))
    lo = np.min(analysis_centers @ axes.T, axis=0)
    hi = np.max(analysis_centers @ axes.T, axis=0)
    width, height = shape
    midx, midy = (width - 1) / 2, (height - 1) / 2
    half = prior["landmarks"]["scout_center_candidate_max_per_axis_preview_px"]
    scout = [
        (x, y)
        for y in range(math.ceil(midy - half), math.floor(midy + half) + 1)
        for x in range(math.ceil(midx - half), math.floor(midx + half) + 1)
    ]
    step = prior["landmarks"]["outer_grid_step_preview_px"]
    grid = np.array(
        [(x, y) for y in range(0, height, step) for x in range(0, width, step)]
    )
    oriented_grid = grid @ axes.T
    low, high = lock["strata"]["outward_additional_interval_preview_px"]
    strata = {"scout_fit": scout}
    for role, u_sign, v_sign in lock["strata"]["outer_role_and_sign_pairs"]:
        signs = np.array([u_sign, v_sign])
        boundary = np.where(signs < 0, lo, hi)
        distance = signs * (oriented_grid - boundary)
        included = np.all((low <= distance) & (distance <= high), axis=1)
        strata[role] = grid[included].tolist()
    return strata


def seal(args):
    lock = json.loads(args.lock.read_text())
    prior = json.loads(args.prior_lock.read_text())
    positions_receipt = json.loads(args.positions_receipt.read_text())
    if (
        sha(args.prior_lock) != lock["registration_protocol_sha256"]
        or sha(args.selection)
        != lock["inputs"]["fixed_e341_private_spot_selection_sha256"]
        or sha(args.preview) != lock["inputs"]["e343_geo_preview_sha256"]
        or args.positions.name != positions_receipt["basename"]
        or args.positions.stat().st_size != positions_receipt["bytes"]
        or sha(args.positions) != positions_receipt["sha256"]
    ):
        raise ValueError(
            "Registration, E341 selection, preview or E336 position receipt pin failed"
        )
    scale = lock["inputs"]["e342_geo_hires_scalef"]
    if scale != prior["source"]["geo_hires_scalef"]:
        raise ValueError("GEO relative scale changed")
    centers = project_centers(args.selection, args.positions, scale)
    with Image.open(args.preview) as image:
        if image.format != "PNG" or image.mode != "RGB":
            raise ValueError("Expected the sealed RGB PNG")
        shape = image.size
        if min(shape) < 1 or max(shape) > prior["source"]["preview_max_dimension"]:
            raise ValueError("Preview shape exceeds source ceiling")
        preview = darkness(np.asarray(image))
    if not np.all((centers >= 0) & (centers <= np.array(shape) - 1)):
        raise ValueError("Frozen analysis center projects outside the author preview")
    policy = prior["landmarks"]
    matrices = np.array(prior["geometry"]["candidate_matrices_xy_order"])
    expected = np.array(shape) / scale
    extent = [
        np.max(np.abs(np.abs(a) @ expected - prior["source"]["native_shape_xy"]))
        for a in matrices
    ]
    if (
        max(extent)
        > prior["geometry"]["max_admissible_preview_to_native_extent_difference_px"]
    ):
        raise ValueError("Fixed-scale raster extent failure")
    strata = strata_centers(shape, centers, lock, prior)
    selected, support = {}, []
    for role, coords in strata.items():
        evaluated = [landmark_score(preview, x, y, matrices, policy) for x, y in coords]
        reasons = Counter(t for t, _ in evaluated)
        candidates = [m for _, m in evaluated if m is not None]
        support.append(
            {
                "role": role,
                "candidate_count": len(coords),
                "eligible": len(candidates),
                "first_gate_counts": dict(sorted(reasons.items())),
            }
        )
        if candidates:
            selected[role] = min(
                candidates, key=lambda a: (-a["rank"], a["xy"][1], a["xy"][0])
            )
    result = {
        "experiment": "E346",
        "lock_sha256": sha(args.lock),
        "preview_sha256": sha(args.preview),
        "positions_sha256": sha(args.positions),
        "frozen_analysis_centers_projected": len(centers),
        "landmark_support": support,
        "native_reads_completed": 0,
    }
    absent = [role for role in strata if role not in selected]
    if absent:
        write_json(
            args.output,
            result
            | {
                "phase": "abstained_before_native_reads",
                "unsupported_roles": absent,
                "planned_native_ranges": 0,
                "planned_native_bytes": 0,
                "analysis_center_hull_qualified": False,
            },
        )
        return
    points = np.array([item["xy"] for item in selected.values()])
    min_sep = min(float(np.linalg.norm(a - b)) for a, b in combinations(points, 2))
    p0, p1, p2 = (
        np.array(selected[role]["xy"]) for role in ("scout_fit", "fit_1", "fit_2")
    )
    d1, d2 = p1 - p0, p2 - p0
    area = int(abs(d1[0] * d2[1] - d1[1] * d2[0]))
    min_area = policy["minimum_fit_triangle_doubled_area_preview_px_squared"]
    if (
        min_sep < policy["minimum_pairwise_center_distance_preview_px"]
        or area < min_area
    ):
        write_json(
            args.output,
            result
            | {
                "phase": "abstained_before_native_reads",
                "failed_geometry": "fit separation or noncollinearity",
                "min_distance": min_sep,
                "fit_doubled_area": area,
                "planned_native_ranges": 0,
                "planned_native_bytes": 0,
                "analysis_center_hull_qualified": False,
            },
        )
        return
    edges = ConvexHull(points).equations
    signed_inside = -(centers @ edges[:, :2].T + edges[:, 2])
    min_hull_distance = float(np.min(signed_inside))
    qualified = (
        min_hull_distance
        >= lock["coverage"][
            "min_analysis_center_distance_inside_five_landmark_convex_hull_preview_px"
        ]
    )
    result |= {
        "analysis_center_hull_qualified": qualified,
        "min_center_distance_inside_landmark_hull_preview_px": min_hull_distance,
        "min_distance": min_sep,
        "fit_doubled_area": area,
    }
    if not qualified:
        write_json(
            args.output,
            result
            | {
                "phase": "abstained_before_native_reads",
                "failed_geometry": "analysis center hull coverage",
                "planned_native_ranges": 0,
                "planned_native_bytes": 0,
            },
        )
        return
    native_centers = offsets(prior, shape, [p0], matrices, np.zeros(2))
    radius = (
        policy["patch_side_preview_px"] // 2
        + prior["geometry"]["scout_max_translation_preview_equivalent_px_per_axis"]
        + 3
    )
    plan = row_plan(prior, native_centers, radius / scale, "scout")
    if plan["bytes"] > prior["transport"]["max_scout_bytes"]:
        raise ValueError("Scout exceeds frozen byte cap")
    write_json(
        args.output,
        result
        | {
            "phase": "planned_scout",
            "scout": plan,
            "planned_native_ranges": len(plan["ranges"]),
            "planned_native_bytes": plan["bytes"],
            "preview_shape_xy": shape,
            "landmarks": selected,
            "exact_analysis_center_preview_xy": centers.tolist(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "prior-lock",
        "selection",
        "preview",
        "positions",
        "positions-receipt",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    seal(parser.parse_args())


if __name__ == "__main__":
    main()
