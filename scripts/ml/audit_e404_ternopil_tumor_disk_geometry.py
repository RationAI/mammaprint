"""Certify author-mask disks on the exact native Ternopil lattice."""

import argparse
import hashlib
import json
import math
import os
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


LOCK_SHA = "2e1969e39c9be8c2ba932db63d649d45ebafa950a8d7522a6bf2ea832924372d"
HALF_DIAGONAL = math.sqrt(0.5)
EPS = 1e-8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, digest, *, private=False):
    require(
        not path.is_symlink()
        and (not private or path.stat().st_mode & 0o077 == 0)
        and sha(path) == digest,
        f"Input changed for {path.name}",
    )
    return path


def save(path, data):
    with path.open("x") as stream:
        stream.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def core_components(rect_xy, x, y, window, core):
    width, height = rect_xy
    b = (window - core) / 2
    return np.minimum(
        np.minimum(np.minimum(x, width - x) - b, np.minimum(y, height - y) - b),
        core / 2,
    )


def semicircle_primitive(x, radius):
    return (
        x * math.sqrt(max(0.0, radius**2 - x**2))
        + radius**2 * math.asin(max(-1.0, min(1.0, x / radius)))
    ) / 2


def analytic_rectangle(a, b, low, high, radius):
    """Integrate clipped vertical strips across all exact arc/edge breakpoints."""
    left, right = max(a, -radius), min(b, radius)
    if right <= left:
        return 0.0
    breaks = [left, right]
    for level in (low, high):
        if abs(level) < radius:
            reach = math.sqrt(radius**2 - level**2)
            breaks.extend(x for x in (-reach, reach) if left < x < right)
    breaks.sort()
    total = 0.0
    for x0, x1 in pairwise(breaks):
        if x1 <= x0:
            continue
        mid = (x0 + x1) / 2
        half = math.sqrt(max(0.0, radius**2 - mid**2))
        if min(high, half) <= max(low, -half):
            continue
        arc = semicircle_primitive(x1, radius) - semicircle_primitive(x0, radius)
        top = arc if half < high else high * (x1 - x0)
        bottom = -arc if -half > low else low * (x1 - x0)
        total += top - bottom
    require(
        -EPS <= total <= (b - a) * (high - low) + EPS,
        "Analytic cell area is outside cell bounds",
    )
    return max(0.0, total)


def cell_support(mask, x, y, reach):
    height, width = mask.shape
    lo_x, hi_x = max(0, math.floor(x - reach)), min(width, math.ceil(x + reach))
    lo_y, hi_y = max(0, math.floor(y - reach)), min(height, math.ceil(y + reach))
    xs = np.arange(lo_x, hi_x) - x
    ys = np.arange(lo_y, hi_y) - y
    section = mask[lo_y:hi_y, lo_x:hi_x]
    near_x, near_y = (
        np.maximum(0, np.maximum(xs, -xs - 1)),
        np.maximum(0, np.maximum(ys, -ys - 1)),
    )
    far_x, far_y = np.maximum(abs(xs), abs(xs + 1)), np.maximum(abs(ys), abs(ys + 1))
    return (
        section,
        xs,
        ys,
        near_x[None, :] ** 2 + near_y[:, None] ** 2,
        far_x[None, :] ** 2 + far_y[:, None] ** 2,
    )


def circle_integral(mask, x, y, radius):
    require(
        radius > 0 and radius <= min(x, y, mask.shape[1] - x, mask.shape[0] - y),
        "Analytic circle exceeds native raster",
    )
    cells, xs, ys, near, far = cell_support(mask, x, y, radius)
    full = far <= radius**2
    partial = (near < radius**2) & ~full
    areas = [[], []]
    for row, col in zip(*np.nonzero(partial), strict=True):
        area = analytic_rectangle(xs[col], xs[col] + 1, ys[row], ys[row] + 1, radius)
        areas[int(cells[row, col])].append(area)
    outside_positive = int((~cells & full).sum()) + math.fsum(areas[0])
    inside_positive = int((cells & full).sum()) + math.fsum(areas[1])
    target = math.pi * radius**2
    require(
        abs(outside_positive + inside_positive - target) <= 1e-6,
        "Independent strip integration does not conserve disk area",
    )
    return {
        "area_native_px2": target,
        "tumor_labeled_area_native_px2": inside_positive,
        "unclassified_area_native_px2": outside_positive,
        "unclassified_cells_with_positive_area": int(
            (~cells & (near < radius**2)).sum()
        ),
        "abs_area_conservation_error_native_px2": abs(
            outside_positive + inside_positive - target
        ),
    }


def direct_mask_clearance(mask, x, y, center_distance):
    # A nearest complement center exists within the sampled support. A cell
    # outside this support cannot improve on its center-distance upper bound.
    support = center_distance + HALF_DIAGONAL + 2
    cells, _, _, near, _ = cell_support(mask, x, y, support)
    boundary_clearance = min(x, y, mask.shape[1] - x, mask.shape[0] - y)
    if not np.any(~cells):
        require(
            boundary_clearance <= center_distance + HALF_DIAGONAL,
            "Expected a complement cell or outside-image boundary",
        )
        return boundary_clearance
    direct = float(np.sqrt(near[~cells].min()))
    require(
        direct <= center_distance + HALF_DIAGONAL + EPS,
        "Nearest rectangle exceeds a conservative bound from EDT",
    )
    return min(direct, boundary_clearance)


def parent_window(dims, x, y, window, core, radius):
    center = np.array([x, y])
    parent = np.clip(center, window / 2, np.array(dims) - window / 2)
    lo = parent - window / 2
    hi = parent + window / 2
    core_lo, core_hi = parent - core / 2, parent + core / 2
    if (
        np.any(lo < -EPS)
        or np.any(hi > np.array(dims) + EPS)
        or np.any(center - radius < core_lo - EPS)
        or np.any(center + radius > core_hi + EPS)
    ):
        return None
    return {
        "disk_center_xy_native_edges": center.tolist(),
        "parent_512um_window_xyxy_native_edges": np.r_[lo, hi].tolist(),
        "center_256um_core_xyxy_native_edges": np.r_[core_lo, core_hi].tolist(),
    }


def bounds(mask, pitch, window_um, core_um, target_um):
    dims = mask.shape[::-1]
    window, core, target = (v / pitch for v in (window_um, core_um, target_um))
    require(min(dims) >= window and core <= window, "Invalid core or parent extent")
    distance = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    centers_x = np.arange(dims[0], dtype=float)[None, :] + 0.5
    centers_y = np.arange(dims[1], dtype=float)[:, None] + 0.5
    core_clearance = core_components(dims, centers_x, centers_y, window, core)
    lower = np.minimum(distance - HALF_DIAGONAL, core_clearance)
    upper = np.minimum(np.minimum(distance, core_clearance) + HALF_DIAGONAL, core / 2)
    global_upper = max(0.0, float(upper.max()))
    low_arg = np.unravel_index(int(lower.argmax()), lower.shape)
    high_arg = np.unravel_index(int(upper.argmax()), upper.shape)
    candidates = [low_arg]
    if high_arg != low_arg and core_clearance[high_arg] >= 0:
        candidates.append(high_arg)
    exact_candidates = []
    for iy, ix in candidates:
        x, y = ix + 0.5, iy + 0.5
        exact = direct_mask_clearance(mask, x, y, distance[iy, ix])
        exact_candidates.append((min(exact, float(core_clearance[iy, ix])), x, y))
    best, cx, cy = max(exact_candidates)
    lower_exact = max(0.0, best - EPS)
    require(
        global_upper + EPS >= lower_exact >= max(0.0, float(lower.max())) - 2 * EPS,
        "Inradius lower and upper certificates are inconsistent",
    )
    max_disk = circle_integral(mask, cx, cy, lower_exact) if lower_exact > 0 else None
    require(
        max_disk is None or max_disk["unclassified_cells_with_positive_area"] == 0,
        "Attained lower bound crosses an unclassified cell",
    )
    target_geometry = parent_window(dims, cx, cy, window, core, target)
    target_integral = circle_integral(mask, cx, cy, target) if target_geometry else None
    feasible = (
        lower_exact >= target
        and target_integral is not None
        and target_integral["unclassified_cells_with_positive_area"] == 0
    )
    category = (
        "certified_feasible"
        if feasible
        else "certified_impossible"
        if global_upper < target - EPS
        else "unresolved"
    )
    labels, n_labels = ndimage.label(mask)
    counts = np.bincount(labels.ravel())
    qualifying = np.unique(labels[lower >= target])
    require(
        not np.any(qualifying == 0) and int(counts[1:].sum()) == int(mask.sum()),
        "Connected-component counts disagree",
    )
    witness_component = int(labels[int(cy), int(cx)])
    return {
        "status_55um": category,
        "inradius_lower_upper_um": [lower_exact * pitch, (global_upper + EPS) * pitch],
        "edt_lattice_lower_um": max(0.0, float(lower.max())) * pitch,
        "native_component_count": int(n_labels),
        "largest_five_edge_connected_component_cells": sorted(
            counts[1:].tolist(), reverse=True
        )[:5],
        "components_with_edt_certified_55um_disk": len(qualifying),
        "largest_clearance_witness_component_cells": int(counts[witness_component])
        if witness_component
        else 0,
        "positive_radius_target_analytic_check": target_integral,
        "max_radius_witness_analytic_check": max_disk,
    }, {
        "maximum_lower_witness_native_xy": [cx, cy],
        "target_intact_geometry": target_geometry,
    }


def synthetic_check():
    mask = np.zeros((22, 24), dtype=bool)
    mask[6:16, 7:17] = True
    total = circle_integral(mask, 12, 11, 5)
    require(
        total["unclassified_cells_with_positive_area"] == 0
        and abs(total["tumor_labeled_area_native_px2"] - 25 * math.pi) < EPS,
        "Square-tangent circle fixture failed",
    )
    crosses = circle_integral(mask, 12, 11, 5.2)
    require(
        crosses["unclassified_area_native_px2"] > 0,
        "Positive complement area fixture failed",
    )
    feasible, _ = bounds(mask, 1, 14, 8, 3.8)
    invalid, _ = bounds(mask, 1, 14, 8, 4.1)
    require(
        feasible["status_55um"] == "certified_feasible"
        and invalid["status_55um"] == "certified_impossible",
        "Exact half-core cap fixture failed",
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("lock", "e399-proof", "operator-join", "output", "private-output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    rules = json.loads(pinned(args.lock, LOCK_SHA).read_bytes())
    proof = json.loads(
        pinned(args.e399_proof, rules["e399_aggregate_sha256"]).read_bytes()
    )
    require(
        proof["verified_field_count"] == 4
        and proof["verified_original_normalized_mask_pixel_parity_count"] == 4,
        "Missing source mask parity receipt",
    )
    synthetic_check()
    rows = json.loads(
        pinned(
            args.operator_join, rules["e399_operator_join_sha256"], private=True
        ).read_bytes()
    )
    require(
        sorted(r["case"] for r in rows) == ["ID0002", "ID0004", "ID0005", "ID0006"],
        "Unexpected four-case join",
    )
    result, private = {}, {}
    pitch = rules["micrometers_per_native_pixel_nominal"]
    for row in sorted(rows, key=lambda x: x["case"]):
        pinned(Path(row["original_mask"]), row["original_mask_sha256"], private=True)
        path = pinned(
            Path(row["normalized_mask"]), row["normalized_mask_sha256"], private=True
        )
        with Image.open(path) as image:
            require(
                image.mode == "L" and list(image.size) == rules["field_dimensions_xy"],
                "Invalid mask mode or native dimensions",
            )
            native = np.asarray(image)
        require(
            np.logical_or(native == 0, native == 255).all(),
            "Mask is not exact canonical binary",
        )
        out, coords = bounds(
            native == 255,
            pitch,
            rules["window_side_um"],
            rules["center_core_side_um"],
            rules["test_disk_diameter_um"] / 2,
        )
        result[row["case"]] = out
        private[row["case"]] = {
            "reader_alias": row["alias"],
            "normalized_mask_sha256": row["normalized_mask_sha256"],
            **coords,
        }
    save(
        args.output,
        {
            "experiment": "E404",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": sha(Path(__file__)),
            "nominal_pitch_um": pitch,
            "target_radius_um": rules["test_disk_diameter_um"] / 2,
            "core_side_um": rules["center_core_side_um"],
            "parent_window_side_um": rules["window_side_um"],
            "cases": result,
            "synthetic_analytic_and_core_cap_checks_passed": True,
            "rgb_or_model_opened": False,
        },
    )
    save(
        args.private_output,
        {"experiment": "E404", "answer_sha256": sha(args.output), "cases": private},
    )


if __name__ == "__main__":
    main()
