"""Align tiles across pyramid levels into multi-scale regions.

Tiles at every level carry level-0 pixel coordinates (``x``/``y`` — the top-left
corner). A coarse tile's level-0 footprint ``[x, x + extent)`` x ``[y, y + extent)``
*contains* the finer tiles whose top-left corner falls inside it. Grouping is
therefore a deterministic containment query — no fuzzy overlap.

This module is pure (numpy only, no torch/OpenSlide) so it is cheap to unit-test.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LevelTiles:
    """Tile coordinates for a single pyramid level.

    Attributes:
        level: The pyramid level (larger = coarser).
        x: Level-0 x coordinates of each tile's top-left corner, shape ``(N,)``.
        y: Level-0 y coordinates of each tile's top-left corner, shape ``(N,)``.
        extent: Tile edge length in level-0 pixels (a coarse tile covers a larger
            level-0 area than a fine tile).
    """

    level: int
    x: np.ndarray
    y: np.ndarray
    extent: int


def align_regions(levels: list[LevelTiles]) -> list[dict[int, np.ndarray]]:
    """Group tiles across levels into aligned regions by level-0 containment.

    The coarsest level (largest ``extent``) defines the regions; each finer tile is
    assigned to the coarse tile whose footprint contains its top-left corner. A
    region keeps, per level, the row indices into that level's tile array.

    Args:
        levels: One :class:`LevelTiles` per pyramid level (order irrelevant).

    Returns:
        A list of regions. Each region maps ``level -> indices`` (a 1-D int array of
        row indices into that level's tiles). The coarse level contributes exactly
        one index per region; finer levels contribute zero or more. Coarse tiles
        with no finer children are still emitted (finer levels map to empty arrays),
        so no coarse context is dropped.

        With a single level the result is one region per tile, mapping that level to
        a single-element index array (the degenerate case).
    """
    if not levels:
        return []

    ordered = sorted(levels, key=lambda lt: lt.extent, reverse=True)
    coarse, finer = ordered[0], ordered[1:]

    regions: list[dict[int, np.ndarray]] = []
    for i in range(len(coarse.x)):
        region: dict[int, np.ndarray] = {coarse.level: np.array([i], dtype=np.int64)}
        x0, y0 = coarse.x[i], coarse.y[i]
        x1, y1 = x0 + coarse.extent, y0 + coarse.extent

        for lt in finer:
            inside = (lt.x >= x0) & (lt.x < x1) & (lt.y >= y0) & (lt.y < y1)
            region[lt.level] = np.flatnonzero(inside).astype(np.int64)

        regions.append(region)

    return regions


__all__ = ["LevelTiles", "align_regions"]
