"""Audit and project exact native Ternopil tumor-label components for E407."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage, sparse


LOCK_SHA = "b722e1a1e6232cc0bafed72c2b94619ba3cd0b91ddea7e3bd99fbcc3fd656d8f"
CASES = ("ID0002", "ID0004", "ID0005", "ID0006")
SIZE_EDGES = (1, 2, 10, 100, 1000, 10000)
SIZE_KEYS = ("1", "2-9", "10-99", "100-999", "1000-9999", "10000+")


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


def write(path, data):
    with path.open("x") as output:
        output.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def grid(dims, parent_side, core_side):
    """Return exact core rectangles in the parent grid's row-major order."""
    width, height = dims
    require(
        min(dims) >= parent_side
        and parent_side > core_side > 0
        and (parent_side - core_side) % 2 == 0,
        "Invalid parent/core dimensions",
    )
    require(
        (width - parent_side) % 2 == (height - parent_side) % 2 == 0,
        "Center parent does not lie on coordinate quanta",
    )
    inset = (parent_side - core_side) // 2
    xs = (0, (width - parent_side) // 2, width - parent_side)
    ys = (0, (height - parent_side) // 2, height - parent_side)
    return np.array(
        [
            (x + inset, y + inset, x + inset + core_side, y + inset + core_side)
            for y in ys
            for x in xs
        ],
        dtype=np.int64,
    )


def native_overlap(n, pitch, low, high):
    starts = np.arange(n, dtype=np.int64) * pitch
    return np.maximum(0, np.minimum(starts + pitch, high) - np.maximum(starts, low))


def axis_union(n, pitch, intervals):
    merged = []
    for low, high in sorted(set(intervals)):
        if merged and low <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], high)
        else:
            merged.append((low, high))
    weights = sum(native_overlap(n, pitch, low, high) for low, high in merged)
    require(np.max(weights) <= pitch, "Axis union double counted a native cell")
    return weights


def component_positions(boxes, cores, dims, parent_side, core_side):
    top_left = boxes[:, None, :2] - cores[None, :, :2]
    bottom_right = cores[None, :, 2:] - boxes[:, None, 2:]
    margins = np.minimum(top_left, bottom_right).min(axis=2)
    winner = margins.argmax(axis=1)
    best = margins[np.arange(len(boxes)), winner]
    assigned = np.where(best >= 0, winner, -1)
    max_left = np.maximum(parent_side // 2, boxes[:, 2:] - core_side // 2)
    min_right = np.minimum(
        np.asarray(dims) - parent_side // 2, boxes[:, :2] + core_side // 2
    )
    possible = np.all(max_left <= min_right, axis=1)
    require(
        np.all(possible[assigned >= 0]),
        "Fixed-core assignment violates arbitrary placement feasibility",
    )
    return assigned, best, (margins >= 0).sum(axis=1), possible


def overlap_operator(
    left, n_cells, target_pitch, native_begin, native_end, native_pitch
):
    target_left = left + np.arange(n_cells, dtype=np.int64)[:, None] * target_pitch
    native_left = (
        np.arange(native_begin, native_end, dtype=np.int64)[None, :] * native_pitch
    )
    lengths = np.maximum(
        0,
        np.minimum(target_left + target_pitch, native_left + native_pitch)
        - np.maximum(target_left, native_left),
    )
    return sparse.csr_matrix(lengths)


def area_raster(mask, rect, target, pitch, *, native_offset_xy=(0, 0)):
    """Project a native crop to exact integer area in each target-grid cell."""
    lo_x, lo_y, hi_x, hi_y = (int(value) for value in rect)
    require(
        (hi_x - lo_x) % target == (hi_y - lo_y) % target == 0,
        "Projection target cell alignment changed",
    )
    off_x, off_y = native_offset_xy
    x0 = max(off_x, lo_x // pitch)
    x1 = min(off_x + mask.shape[1], (hi_x + pitch - 1) // pitch)
    y0 = max(off_y, lo_y // pitch)
    y1 = min(off_y + mask.shape[0], (hi_y + pitch - 1) // pitch)
    nx, ny = (hi_x - lo_x) // target, (hi_y - lo_y) // target
    require(
        x0 < x1 and y0 < y1 and nx > 0 and ny > 0,
        "Projection core does not intersect source support",
    )
    source = mask[y0 - off_y : y1 - off_y, x0 - off_x : x1 - off_x]
    xop = overlap_operator(lo_x, nx, target, x0, x1, pitch)
    yop = overlap_operator(lo_y, ny, target, y0, y1, pitch)
    projected = (xop @ (yop @ source).T).T
    require(
        projected.min() >= 0 and projected.max() <= target**2,
        "Projected area exceeds cell area",
    )
    return projected.astype(np.uint32)


def direct_area(mask, rect, pitch):
    """Independently integrate native squares against one core rectangle."""
    x0, y0, x1, y1 = rect
    wy = native_overlap(mask.shape[0], pitch, y0, y1)
    wx = native_overlap(mask.shape[1], pitch, x0, x1)
    x_indices = np.flatnonzero(wx)
    y_indices = np.flatnonzero(wy)
    counts = mask[np.ix_(y_indices, x_indices)].astype(np.int64) @ wx[x_indices]
    return int(wy[y_indices] @ counts)


def histogram(values):
    sizes = np.searchsorted(SIZE_EDGES, values, side="right") - 1
    return dict(
        zip(
            SIZE_KEYS,
            (int(x) for x in np.bincount(sizes, minlength=len(SIZE_KEYS))),
            strict=True,
        )
    )


def pixel_summary(sizes, keep):
    selected = sizes[keep]
    return {
        "components": len(selected),
        "native_cells": int(selected.sum()),
        "size_distribution_native_cells": histogram(selected),
    }


def audit_mask(mask, rules):
    pitch = rules["nominal_native_pitch_quanta"]
    step = rules["target_cell_side_quanta"]
    parent, core_side = (
        rules[k] for k in ("parent_side_quanta", "center_core_side_quanta")
    )
    dims = mask.shape[1] * pitch, mask.shape[0] * pitch
    cores = grid(dims, parent, core_side)
    labels, n_labels = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int8))
    require(n_labels > 0, "Expected nonempty author tumor mask")
    objects = ndimage.find_objects(labels)
    boxes = (
        np.array(
            [(x.start, y.start, x.stop, y.stop) for y, x in objects], dtype=np.int64
        )
        * pitch
    )
    areas = np.bincount(labels.ravel())[1:]
    require(
        len(areas) == n_labels and int(areas.sum()) == int(mask.sum()),
        "Native label support disagrees with connected areas",
    )
    assigned, margins, n_fixed, possible = component_positions(
        boxes, cores, dims, parent, core_side
    )

    # The union factors as x-union times y-union because the grid is Cartesian.
    wx = axis_union(mask.shape[1], pitch, [(r[0], r[2]) for r in cores])
    wy = axis_union(mask.shape[0], pitch, [(r[1], r[3]) for r in cores])
    fy, fx = np.nonzero(mask)
    require(
        len(fx) * pitch**2 < 2**53,
        "Exact area cannot be represented in weighted bincount",
    )
    union_area = np.bincount(
        labels[fy, fx], weights=wy[fy] * wx[fx], minlength=n_labels + 1
    ).astype(np.int64)[1:]
    full_area = areas * pitch**2
    complete = assigned >= 0
    clipped = (union_area > 0) & ~complete
    outside = union_area == 0
    require(
        np.all(union_area <= full_area)
        and np.all(union_area[complete] == full_area[complete])
        and int(complete.sum() + clipped.sum() + outside.sum()) == n_labels,
        "Core area conservation or component partition failed",
    )

    arrays = {}
    full_grids = []
    for i, rect in enumerate(cores):
        projected = area_raster(mask, rect, step, pitch)
        require(
            projected.shape == (256, 256)
            and int(projected.sum()) == direct_area(mask, rect, pitch),
            "Independent area invariant failed at one core",
        )
        arrays[f"core_{i}"] = projected
        full_grids.append(projected)
    assigned_grids = np.zeros((len(cores), 256, 256), dtype=np.uint32)
    references = []
    for index in np.flatnonzero(complete):
        core_i = int(assigned[index])
        rect = cores[core_i]
        delta = boxes[index] - np.tile(rect[:2], 2)
        x0, y0 = delta[:2] // step
        x1, y1 = (delta[2:] + step - 1) // step
        crop = np.array([x0, y0, x1, y1]) * step + np.tile(rect[:2], 2)
        yr, xr = objects[index]
        component = labels[yr, xr] == index + 1
        projected = area_raster(
            component, crop, step, pitch, native_offset_xy=(xr.start, yr.start)
        )
        require(
            int(projected.sum()) == full_area[index],
            "A complete component lost exact area on 1 µm grid",
        )
        assigned_grids[core_i, y0:y1, x0:x1] += projected
        tag = f"component_{index + 1}"
        arrays[tag] = projected
        references.append(
            {
                "native_component_label": int(index + 1),
                "core_index_row_major_zero_based": core_i,
                "core_cells_xyxy_half_open": [int(x0), int(y0), int(x1), int(y1)],
                "native_component_positive_cells": int(areas[index]),
                "min_margin_coordinate_quanta": int(margins[index]),
                "exact_area_array": tag,
            }
        )
    require(
        np.all(assigned_grids <= np.stack(full_grids)),
        "Deduplicated component support exceeds full core mask",
    )

    result = {
        "whole_field": pixel_summary(areas, np.ones(n_labels, dtype=bool)),
        "complete_in_fixed_core_deduplicated": pixel_summary(areas, complete),
        "clipped_only_in_fixed_cores": {
            **pixel_summary(areas, clipped),
            "covered_area_quanta2": int(union_area[clipped].sum()),
        },
        "wholly_uncovered_by_fixed_cores": pixel_summary(areas, outside),
        "possible_complete_with_arbitrary_intact_parent": pixel_summary(
            areas, possible
        ),
        "possible_complete_lost_by_fixed_grid": pixel_summary(
            areas, possible & ~complete
        ),
        "additional_complete_core_instances_removed": int(
            n_fixed.sum() - complete.sum()
        ),
        "total_mask_area_quanta2": int(full_area.sum()),
        "fixed_union_covered_mask_area_quanta2": int(union_area.sum()),
        "fixed_union_uncovered_mask_area_quanta2": int((full_area - union_area).sum()),
        "complete_component_retained_area_quanta2": int(full_area[complete].sum()),
        "total_union_covered_area_verified_on_native_lattice": True,
        "all_9_core_area_rasters_check_direct_native_intersection": True,
        "all_complete_components_conserve_area_on_target_grid": True,
    }
    handoff = {
        "coordinate_unit_um": rules["coordinate_unit_um"],
        "center_core_bounds_xyxy_quanta_row_major": cores.tolist(),
        "fraction_denominator_per_1um_cell": step**2,
        "component_reference_arrays": references,
        "full_core_arrays_row_major": [f"core_{i}" for i in range(len(cores))],
    }
    return result, handoff, arrays


def synthetic():
    tiny = np.zeros((3, 3), dtype=bool)
    tiny[0, 0] = tiny[1, 1] = True
    require(
        ndimage.label(tiny, structure=np.ones((3, 3)))[1] == 1,
        "Diagonal eight-connectivity fixture failed",
    )
    target = area_raster(tiny, (1, 1, 5, 5), target=2, pitch=2)
    np.testing.assert_array_equal(target, [[2, 1], [1, 1]])
    require(
        int(target.sum()) == direct_area(tiny, (1, 1, 5, 5), 2) == 5,
        "Fractional area fixture failed",
    )
    boxes = np.array([(5, 5, 7, 7), (0, 0, 1, 1), (12, 12, 13, 13)])
    cores = np.array([(2, 2, 8, 8), (4, 4, 10, 10)])
    assigned, _, duplicate, possible = component_positions(
        boxes, cores, (20, 20), 10, 6
    )
    require(
        assigned.tolist() == [0, -1, -1]
        and duplicate.tolist() == [2, 0, 0]
        and possible.tolist() == [True, False, True],
        "Assignment tie or arbitrary placement fixture failed",
    )
    np.testing.assert_array_equal(axis_union(4, 2, [(1, 4), (3, 7)]), [1, 2, 2, 1])


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e399-proof",
        "e404-geometry",
        "operator-join",
        "output",
        "private-output-dir",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    rules = json.loads(pinned(args.lock, LOCK_SHA).read_bytes())
    synthetic()
    pinned(args.e399_proof, rules["e399_aggregate_sha256"])
    pinned(args.e404_geometry, rules["e404_exact_geometry_sha256"])
    operator = json.loads(
        pinned(
            args.operator_join, rules["e399_operator_join_sha256"], private=True
        ).read_bytes()
    )
    require(
        tuple(sorted(r["case"] for r in operator)) == CASES, "Unexpected frozen cases"
    )
    args.private_output_dir.mkdir(mode=0o700)
    result = {}
    for row in sorted(operator, key=lambda x: x["case"]):
        case = row["case"]
        pinned(Path(row["original_mask"]), row["original_mask_sha256"], private=True)
        normalized = pinned(
            Path(row["normalized_mask"]), row["normalized_mask_sha256"], private=True
        )
        with Image.open(normalized) as source:
            require(
                source.mode == "L"
                and list(source.size) == rules["native_dimensions_xy"],
                "Normalized mask is not on frozen native lattice",
            )
            raw = np.asarray(source)
        require(
            np.logical_or(raw == 0, raw == 255).all(),
            "Expected canonical binary labels",
        )
        stats, handoff, projected = audit_mask(raw == 255, rules)
        archive = args.private_output_dir / f"{case}.npz"
        np.savez_compressed(archive, **projected)
        handoff.update(
            case=case,
            normalized_native_mask_sha256=row["normalized_mask_sha256"],
            exact_area_archive=archive.name,
            exact_area_archive_sha256=sha(archive),
        )
        write(args.private_output_dir / f"{case}.json", handoff)
        result[case] = stats
    write(
        args.output,
        {
            "experiment": "E407",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": sha(Path(__file__)),
            "coordinate_unit_um": rules["coordinate_unit_um"],
            "nominal_native_pitch_quanta": rules["nominal_native_pitch_quanta"],
            "component_connectivity": 8,
            "fixed_grid_size_xy": [3, 3],
            "cases": result,
            "source_rgb_or_model_opened": False,
            "synthetic_connectivity_assignment_and_fraction_checks_passed": True,
        },
    )


if __name__ == "__main__":
    main()
