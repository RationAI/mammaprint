"""Plan and verify bounded exact Lyon M2 TIFF landmark registration."""

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    path.chmod(0o600)


def darkness(rgb):
    return (255.0 - rgb[..., 1].astype(np.float32)) / 255.0


def rotated_template(patch, matrix):
    radius = patch.shape[0] // 2
    ys, xs = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    oriented = np.empty_like(patch)
    oriented[
        radius + matrix[1, 0] * xs + matrix[1, 1] * ys,
        radius + matrix[0, 0] * xs + matrix[0, 1] * ys,
    ] = patch
    return oriented


def landmark_score(preview, x, y, matrices, policy):
    radius = policy["patch_side_preview_px"] // 2
    patch = preview[y - radius : y + radius + 1, x - radius : x + radius + 1]
    if patch.shape != (2 * radius + 1, 2 * radius + 1):
        return "patch_out_of_bounds", None
    std = float(np.std(patch))
    if std < policy["minimum_patch_darkness_std"]:
        return "darkness_contrast_below_minimum", None
    if float(np.mean(patch)) < policy["minimum_mean_patch_darkness"]:
        return "mean_darkness_below_minimum", None
    if float(np.median(patch)) > policy["maximum_med_patch_darkness"]:
        return "median_darkness_above_maximum", None
    centered = patch - np.mean(patch)
    var = np.sum(centered**2)
    highest_corr = max(
        float(np.sum(centered * rotated_template(centered, a)) / var)
        for a in matrices[1:]
    )
    if highest_corr > policy["maximum_patch_self_correlation_any_nonidentity_dihedral"]:
        return "dihedral_self_correlation_above_maximum", None
    return "eligible", {
        "xy": [x, y],
        "self_corr": highest_corr,
        "std": std,
        "rank": (1 - highest_corr) * std,
    }


def offsets(lock, shape, points, matrices, translation_xy):
    src = lock["source"]
    native = np.array(src["native_shape_xy"])
    center = (native - 1) / 2
    preview_center = (np.array(shape) - 1) / 2
    return [
        center
        + (a @ (point - preview_center) + translation_xy) / src["geo_hires_scalef"]
        for point in points
        for a in matrices
    ]


def row_plan(lock, centers, radius, label):
    src = lock["source"]
    side = src["native_tile_side"]
    row_bytes = src["native_bytes_per_stored_row"]
    x0, y0 = np.floor(np.min(centers, axis=0) - radius).astype(int).tolist()
    x1, y1 = np.ceil(np.max(centers, axis=0) + radius).astype(int).tolist()
    width, height = src["native_shape_xy"]
    if min(x0, y0) < 0 or x1 >= width or y1 >= height:
        raise ValueError(f"{label} would reach outside the native image")
    records = []
    for ty in range(y0 // side, y1 // side + 1):
        for tx in range(x0 // side, x1 // side + 1):
            start_row = max(0, y0 - ty * side)
            end_row = min(side - 1, y1 - ty * side)
            tile_id = ty * src["native_tile_columns"] + tx
            tile_start = (
                src["native_first_payload_byte"]
                + tile_id * src["native_bytes_per_tile"]
            )
            start = tile_start + start_row * row_bytes
            end = tile_start + (end_row + 1) * row_bytes - 1
            if end > src["native_last_payload_byte_inclusive"]:
                raise ValueError("TIFF row range escapes verified pixel payload")
            records.append(
                {
                    "file": f"{label}-t{tile_id:03d}.rgb",
                    "start": start,
                    "end_inclusive": end,
                    "bytes": end - start + 1,
                    "tile_xy": [tx, ty],
                    "first_stored_row": start_row,
                    "last_stored_row": end_row,
                }
            )
    return {
        "rect_inclusive_xyxy": [x0, y0, x1, y1],
        "ranges": records,
        "bytes": sum(entry["bytes"] for entry in records),
    }


def select(args, lock):
    if sha(args.preview) != args.preview_sha:
        raise ValueError("Preview digest changed")
    with Image.open(args.preview) as image:
        if image.format != "PNG" or image.mode != "RGB":
            raise ValueError("Expected the sealed RGB PNG")
        width, height = shape = image.size
        if max(shape) > lock["source"]["preview_max_dimension"]:
            raise ValueError("Preview shape exceeds source ceiling")
        preview = darkness(np.asarray(image))
    policy = lock["landmarks"]
    geom = lock["geometry"]
    matrices = np.array(geom["candidate_matrices_xy_order"])
    expected = np.array(shape) / lock["source"]["geo_hires_scalef"]
    extent = [
        np.max(np.abs(np.abs(a) @ expected - lock["source"]["native_shape_xy"]))
        for a in matrices
    ]
    if max(extent) > geom["max_admissible_preview_to_native_extent_difference_px"]:
        raise ValueError("Fixed-scale raster extent failure")
    midx, midy = (width - 1) / 2, (height - 1) / 2
    half = policy["scout_center_candidate_max_per_axis_preview_px"]
    scout = [
        (x, y)
        for y in range(math.ceil(midy - half), math.floor(midy + half) + 1)
        for x in range(math.ceil(midx - half), math.floor(midx + half) + 1)
    ]
    step = policy["outer_grid_step_preview_px"]
    low, high = policy["outer_relative_center_offset_bounds_each_axis"]
    groups = [scout]
    for sx, sy in policy["outer_quadrant_order_xy_signs"]:
        groups.append(
            [
                (x, y)
                for y in range(0, height, step)
                for x in range(0, width, step)
                if low <= sy * (y - midy) / height <= high
                and low <= sx * (x - midx) / width <= high
            ]
        )
    selected, support = [], []
    for role, coords in zip(policy["roles"], groups, strict=True):
        evaluated = [landmark_score(preview, x, y, matrices, policy) for x, y in coords]
        counts = Counter(reason for reason, _ in evaluated)
        candidates = [candidate for _, candidate in evaluated if candidate is not None]
        support.append(
            {
                "role": role,
                "candidate_count": len(coords),
                "eligible": len(candidates),
                "first_gate_counts": dict(sorted(counts.items())),
            }
        )
        if not candidates:
            continue
        winner = min(candidates, key=lambda a: (-a["rank"], a["xy"][1], a["xy"][0]))
        selected.append(winner | {"role": role, "eligible_count": len(candidates)})
    result = {
        "lock_sha256": sha(args.lock),
        "preview_sha256": args.preview_sha,
        "preview_shape_xy": shape,
        "landmark_support": support,
    }
    absent = [row["role"] for row in support if not row["eligible"]]
    if absent:
        write_json(
            args.output,
            result
            | {
                "phase": "abstained_before_native_reads",
                "unsupported_roles": absent,
                "planned_native_ranges": 0,
                "planned_native_bytes": 0,
            },
        )
        return
    points = np.array([a["xy"] for a in selected])
    min_sep = min(
        float(np.linalg.norm(a - b)) for a, b in itertools.combinations(points, 2)
    )
    origin, point_1, point_2 = points[[0, 1, 4]]
    area = int(
        abs(np.linalg.det(np.column_stack((point_1 - origin, point_2 - origin))))
    )
    if (
        min_sep < policy["minimum_pairwise_center_distance_preview_px"]
        or area < policy["minimum_fit_triangle_doubled_area_preview_px_squared"]
    ):
        raise ValueError("Independent fit/holdout geometry failed")
    centers = offsets(lock, shape, [points[0]], matrices, np.zeros(2))
    radius = (
        policy["patch_side_preview_px"] // 2
        + geom["scout_max_translation_preview_equivalent_px_per_axis"]
        + 3
    )
    plan = row_plan(lock, centers, radius / lock["source"]["geo_hires_scalef"], "scout")
    if plan["bytes"] > lock["transport"]["max_scout_bytes"]:
        raise ValueError("Scout exceeds frozen byte cap")
    write_json(
        args.output,
        result
        | {
            "phase": "planned_scout",
            "landmarks": selected,
            "min_distance": min_sep,
            "fit_doubled_area": area,
            "scout": plan,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--preview-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    select(args, json.loads(args.lock.read_text()))


if __name__ == "__main__":
    main()
