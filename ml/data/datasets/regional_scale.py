"""Disjoint 2x2 groups of tile positions with a matched within-slide shuffle."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch

from ml.data.datasets.single_scale import SingleScaleDataset


if TYPE_CHECKING:
    from collections.abc import Mapping

    from ml.typing import LevelSpec


class RegionalScaleDataset(SingleScaleDataset):
    """Return rows of four ordered tile vectors, optionally with presence flags.

    The grid starts at (0, 0) in the saved tile coordinate system. Tile positions
    within each block are top-left, top-right, bottom-left and bottom-right.
    An incomplete block retains its occupied positions. Shuffling reassigns only
    the embeddings to occupied positions, deterministically per run seed and slide.
    """

    embedding_columns = ("embedding", "x", "y")

    def __init__(
        self,
        *,
        levels: Mapping[str | int, LevelSpec],
        region_mode: str,
        shuffle_seed: int,
        include_presence_flags: bool = True,
        **kwargs: Any,
    ) -> None:
        if region_mode not in ("neighbors", "shuffled"):
            raise ValueError(f"Unknown region mode: {region_mode!r}")
        if len(levels) != 1:
            raise ValueError("RegionalScaleDataset requires exactly one level.")
        grid_stride = next(iter(levels.values())).get("stride")
        if type(grid_stride) is not int or grid_stride <= 0:
            raise ValueError("RegionalScaleDataset requires a positive integer stride.")
        self.grid_stride = grid_stride
        self.region_mode = region_mode
        self.shuffle_seed = shuffle_seed
        self.include_presence_flags = include_presence_flags
        super().__init__(levels=levels, **kwargs)

    def _make_bag(self, frame: pd.DataFrame, slide_id: str) -> torch.Tensor:
        coordinates = frame[["x", "y"]].to_numpy()
        if (
            not np.issubdtype(coordinates.dtype, np.integer)
            or (coordinates < 0).any()
            or (coordinates % self.grid_stride).any()
        ):
            raise ValueError(f"Invalid coordinates on the tile grid for {slide_id!r}.")
        grid = coordinates // self.grid_stride
        blocks, region_ids = np.unique(grid // 2, axis=0, return_inverse=True)
        slots = (grid[:, 0] % 2) + 2 * (grid[:, 1] % 2)
        positions = 4 * region_ids + slots
        order = np.argsort(positions)
        if (np.diff(positions[order]) == 0).any():
            raise ValueError(f"Duplicate tile coordinates for {slide_id!r}.")

        embeddings = np.stack(frame["embedding"].tolist(), dtype=np.float32)
        width = embeddings.shape[1]
        flag_count = 4 if self.include_presence_flags else 0
        packed = np.zeros((len(blocks), 4 * width + flag_count), dtype=np.float32)
        features = packed[:, : 4 * width].reshape(-1, 4, width)
        if self.include_presence_flags:
            present = packed[:, 4 * width :]
            present[region_ids, slots] = 1
        if self.region_mode == "shuffled":
            digest = hashlib.blake2b(
                f"{self.shuffle_seed}:{slide_id}".encode(), digest_size=8
            ).digest()
            rng = np.random.default_rng(int.from_bytes(digest, "little"))
            destinations = rng.permutation(order)
            features[region_ids[destinations], slots[destinations]] = embeddings[order]
        else:
            features[region_ids, slots] = embeddings
        return torch.from_numpy(packed)
