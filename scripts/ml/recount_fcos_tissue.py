"""Recount the frozen detector tables on registered CM5 and tissue grids."""

from dataclasses import dataclass
from math import floor, isfinite

import numpy as np


FIELD = 1024
CM5 = 128
SCORE = 0.548


@dataclass(frozen=True)
class Recount:
    original_count: int
    original_area: float
    tissue_count: int
    tissue_area: float
    physical_cancer_area: float
    physical_tissue_cancer_area: float


def grid_edges(start, stop, scale):
    cells = np.arange(floor(start * scale) + 1, floor(stop * scale) + 1)
    edges = cells / scale
    return edges[(edges > start) & (edges < stop)]


def intersect_axes(start, cm5_scale, tissue_scale):
    stop = start + FIELD
    edges = np.unique(
        np.concatenate(
            (
                [start, stop],
                grid_edges(start, stop, cm5_scale),
                grid_edges(start, stop, tissue_scale),
            )
        )
    )
    widths = np.diff(edges)
    midpoint = edges[:-1] + widths / 2
    return (
        widths,
        np.floor(midpoint * cm5_scale).astype(np.intp),
        np.floor(midpoint * tissue_scale).astype(np.intp),
    )


def grid_values(grid, rows, columns):
    """Slice first so the same function can read an on-demand native TIFF array."""
    y0, y1 = rows[0], rows[-1] + 1
    x0, x1 = columns[0], columns[-1] + 1
    if not (0 <= y0 < y1 <= grid.shape[0] and 0 <= x0 < x1 <= grid.shape[1]):
        raise ValueError("A sampled field is outside a registered mask canvas")
    return grid[y0:y1, x0:x1][np.ix_(rows - y0, columns - x0)]


def supported_area(cm5, tissue, cm5_scale, tissue_scale, x0, y0):
    wx, cx, tx = intersect_axes(x0, cm5_scale, tissue_scale[0])
    wy, cy, ty = intersect_axes(y0, cm5_scale, tissue_scale[1])
    cancer = grid_values(cm5, cy, cx) >= CM5
    foreground = grid_values(tissue, ty, tx) != 0
    weight = wy[:, None] * wx[None, :]
    return float(weight[cancer].sum()), float(weight[cancer & foreground].sum())


def original_mask_fractions(cm5, scale, x0, y0):
    x1, y1 = round((x0 + FIELD) * scale), round((y0 + FIELD) * scale)
    x0, y0 = round(x0 * scale), round(y0 * scale)
    window = cm5[y0 : max(y0 + 1, y1), x0 : max(x0 + 1, x1)]
    if not window.size:
        raise ValueError("The original CM5 field has no raster support")
    return tuple(
        np.count_nonzero(window >= cutoff) / window.size for cutoff in (128, 77, 179)
    )


def recount(
    fields, detections, cm5, tissue, *, wsi_dimensions, wsi_pitch, tissue_pitch
):
    """Use losslessly decoded rasters, with registration certified by source intake."""
    if cm5.ndim != 2 or tissue.ndim != 2 or cm5.dtype != np.dtype("uint8"):
        raise ValueError("Expected two grayscale masks and original uint8 CM5 values")
    if any(not isfinite(pitch) or pitch <= 0 for pitch in (*wsi_pitch, *tissue_pitch)):
        raise ValueError("Expected finite positive source pitches")
    slide_width, slide_height = wsi_dimensions
    scale = cm5.shape[1] / slide_width
    if abs(scale / (cm5.shape[0] / slide_height) - 1) > 0.02:
        raise ValueError("CM5 aspect exceeds the original producer tolerance")
    tissue_scale = tuple(a / b for a, b in zip(wsi_pitch, tissue_pitch, strict=True))
    field_mm2 = (FIELD * wsi_pitch[0] / 1000) ** 2
    l0_pixel_mm2 = wsi_pitch[0] * wsi_pitch[1] / 1e6
    sampled = set()
    previous_grid = (-1, -1)
    original_areas, tissue_areas, physical_areas, physical_tissue_areas = [], [], [], []
    for index, field in enumerate(fields):
        gx, gy, x0, y0 = (field[key] for key in ("gx", "gy", "x0", "y0"))
        if (
            (gy, gx) <= previous_grid
            or x0 != gx * FIELD
            or y0 != gy * FIELD
            or not 0 <= x0 <= slide_width - FIELD
            or not 0 <= y0 <= slide_height - FIELD
        ):
            raise ValueError("Original detector field coordinates or order changed")
        previous_grid = gy, gx
        fractions = original_mask_fractions(cm5, scale, x0, y0)
        old_area = field["cancer_mm2"]
        if (
            fractions
            != tuple(
                field[key]
                for key in (
                    "cancer_fraction",
                    "cancer_fraction_p30",
                    "cancer_fraction_p70",
                )
            )
            or fractions[0] < 0.5
            or old_area != field_mm2 * fractions[0]
        ):
            raise ValueError(
                "CM5 field fractions or original area differ from the detector table"
            )
        if not (field["sample"] and field["read_ok"]):
            continue
        sampled.add(index)
        original_areas.append(old_area)
        cancer_area, retained_area = supported_area(
            cm5, tissue, scale, tissue_scale, x0, y0
        )
        if not 0 <= retained_area <= cancer_area or cancer_area <= 0:
            raise ValueError("The registered intersection has an invalid area")
        tissue_areas.append(old_area * (retained_area / cancer_area))
        physical_areas.append(cancer_area * l0_pixel_mm2)
        physical_tissue_areas.append(retained_area * l0_pixel_mm2)

    original_count = tissue_count = 0
    for result in detections:
        index, x, y = (result[key] for key in ("field", "x", "y"))
        if type(index) is not int or not 0 <= index < len(fields):
            raise ValueError("A candidate does not reference an original field")
        field = fields[index]
        if (
            not field["read_ok"]
            or not field["x0"] <= x < field["x0"] + FIELD
            or not field["y0"] <= y < field["y0"] + FIELD
            or not 0.2 <= result["score"] <= 1
        ):
            raise ValueError(
                "A candidate lies outside its readable field or score range"
            )
        cx, cy = (
            min(int(x * scale), cm5.shape[1] - 1),
            min(int(y * scale), cm5.shape[0] - 1),
        )
        value = int(cm5[cy, cx])
        if value != result["cancer_value"] or (value >= CM5) != result["in_cancer"]:
            raise ValueError("Original candidate-center CM5 values did not reproduce")
        if index in sampled and result["score"] > SCORE and value >= CM5:
            original_count += 1
            tx, ty = int(x * tissue_scale[0]), int(y * tissue_scale[1])
            if not (0 <= tx < tissue.shape[1] and 0 <= ty < tissue.shape[0]):
                raise ValueError(
                    "An original detection is outside the registered tissue canvas"
                )
            tissue_count += int(tissue[ty, tx] != 0)

    original_area, tissue_area = sum(original_areas), sum(tissue_areas)
    if (
        not 0 <= tissue_area <= original_area
        or original_area <= 0
        or (tissue_count and tissue_area == 0)
    ):
        raise ValueError(
            "The frozen training slide has inconsistent measurement support"
        )
    return Recount(
        original_count,
        original_area,
        tissue_count,
        tissue_area,
        sum(physical_areas),
        sum(physical_tissue_areas),
    )
