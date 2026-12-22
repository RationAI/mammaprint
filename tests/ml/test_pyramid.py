"""Alignment of pyramid levels in ``PyramidSlideDataset``."""

import importlib

import pandas as pd
import pytest
import torch

import ml.typing


# Native pixels per level pixel, and the card spacing of each level.
LEVELS = {1: (2, 0.485), 2: (4, 0.97), 3: (8, 1.94)}
EXTENT = 224


@pytest.fixture
def pyramid(monkeypatch):
    # The multilevel types are commented out together with the dataset export.
    for name in ("MultiScaleSample", "Region"):
        monkeypatch.setattr(ml.typing, name, object, raising=False)
    return importlib.import_module("ml.data.datasets.pyramid")


def write_level(root, level, corners):
    """Save tiles as the tiler does; each embedding is the tile's level-0 rectangle."""
    downsample, mpp = LEVELS[level]
    directory = root / f"l{level}"
    directory.mkdir()
    pd.DataFrame(
        {
            "x": [x // downsample for x, _ in corners],
            "y": [y // downsample for _, y in corners],
            "embedding": [
                [x, y, x + EXTENT * downsample, y + EXTENT * downsample]
                for x, y in corners
            ],
        }
    ).astype({"x": "int32", "y": "int32"}).to_parquet(directory / "slide.parquet")
    return {"mpp": mpp, "tile_extent": EXTENT, "uris": {"val": str(directory)}}


@pytest.mark.parametrize("fine", [1, 2])
def test_aligned_tiles_cover_the_same_level0_area(tmp_path, pyramid, fine):
    fine_side = EXTENT * LEVELS[fine][0]
    coarse_side = EXTENT * LEVELS[3][0]
    coarse = [(0, 0), (3 * coarse_side, 2 * coarse_side)]
    grid = [
        (x, y)
        for y in range(0, 4 * coarse_side, fine_side)
        for x in range(0, 4 * coarse_side, fine_side)
    ]
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"path": ["slide.mrxs"], "mammaprint_index": [0.25]}).to_csv(
        labels, index=False
    )
    dataset = pyramid.PyramidSlideDataset(
        split="val",
        levels={
            fine: write_level(tmp_path, fine, grid),
            3: write_level(tmp_path, 3, coarse),
        },
        data_mapping=labels,
        label_mode="index",
    )

    regions, _, _ = dataset[0]

    assert len(regions) == len(coarse)
    for corner, region in zip(coarse, regions, strict=True):
        parent, children = region[3], region[fine]
        assert parent[0, :2].tolist() == list(corner)
        assert len(children) == (coarse_side // fine_side) ** 2
        covered = torch.cat([children[:, :2].amin(0), children[:, 2:].amax(0)])
        assert covered.tolist() == parent[0].tolist()
