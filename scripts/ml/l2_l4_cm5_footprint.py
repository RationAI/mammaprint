"""Measure fine-level CM5 rectangle-union support for each coarse tile."""

from __future__ import annotations

import numpy as np


def integral_at(prefix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Evaluate the continuous integral of a uniform cell grid at x/y points."""
    max_xy = np.array(prefix.shape[::-1]) - 1
    point = np.clip(points, 0, max_xy)
    floor = np.floor(point).astype(np.int64)
    x, y = floor.T
    next_x, next_y = np.minimum(floor + 1, max_xy).T
    frac_x, frac_y = (point - floor).T
    bottom = prefix[y, x] * (1 - frac_x) + prefix[y, next_x] * frac_x
    top = prefix[next_y, x] * (1 - frac_x) + prefix[next_y, next_x] * frac_x
    return bottom * (1 - frac_y) + top * frac_y


def covered_fraction(
    fine_xy: np.ndarray, coarse_xy: np.ndarray, level_ratio_xy: np.ndarray,
    stride: int = 112, fine_extent: int = 224, coarse_extent: int = 224,
) -> np.ndarray:
    """Return coarse footprint fractions covered by fine rectangles, counting overlap once."""
    fine = np.asarray(fine_xy)
    coarse = np.asarray(coarse_xy)
    ratio = np.asarray(level_ratio_xy, dtype=np.float64)
    if (
        fine.ndim != 2 or fine.shape[1] != 2
        or coarse.ndim != 2 or coarse.shape[1] != 2
        or fine.dtype.kind not in "iu" or coarse.dtype.kind not in "iu"
        or (fine < 0).any() or (coarse < 0).any()
        or ratio.shape != (2,) or not np.isfinite(ratio).all() or (ratio <= 0).any()
        or min(stride, fine_extent, coarse_extent) <= 0 or fine_extent % stride
    ):
        raise ValueError("Invalid origin coordinates or level response geometry")
    if len(fine) == 0:
        return np.zeros(len(coarse))
    origin = fine.min(axis=0)
    rel = fine - origin
    if np.any(rel % stride):
        raise ValueError("Fine tiles do not share the expected lattice")
    col, row = (rel // stride).T
    cells_per_tile = fine_extent // stride
    occupancy = np.zeros((row.max() + cells_per_tile, col.max() + cells_per_tile), dtype=bool)
    for dy in range(cells_per_tile):
        for dx in range(cells_per_tile):
            occupancy[row + dy, col + dx] = True
    prefix = np.zeros((occupancy.shape[0] + 1, occupancy.shape[1] + 1), dtype=np.int64)
    np.cumsum(occupancy, axis=0, dtype=np.int64, out=prefix[1:, 1:])
    np.cumsum(prefix[1:, 1:], axis=1, out=prefix[1:, 1:])
    lower = (coarse * ratio - origin) / stride
    size = coarse_extent * ratio / stride
    upper = lower + size
    cross0 = np.column_stack((upper[:, 0], lower[:, 1]))
    cross1 = np.column_stack((lower[:, 0], upper[:, 1]))
    overlap = (
        integral_at(prefix, upper) + integral_at(prefix, lower)
        - integral_at(prefix, cross0) - integral_at(prefix, cross1)
    ) / np.prod(size)
    if ((overlap < -1e-10) | (overlap > 1 + 1e-10)).any():
        raise ValueError("Fine union overlap is outside the physical footprint")
    return np.clip(overlap, 0, 1)
