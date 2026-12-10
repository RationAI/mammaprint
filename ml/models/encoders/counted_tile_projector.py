"""Project cluster centroids while retaining each cluster's tile count."""

import torch
from torch import Tensor

from ml.models.encoders.tile_projector import TileProjector


class CountedTileProjector(TileProjector):
    """Use ``out_dim`` projected features plus one unprojected count column."""

    @property
    def out_dim(self) -> int:
        return super().out_dim + 1

    def forward(self, tiles: Tensor) -> Tensor:
        projected = super().forward(tiles[:, :-1])
        return torch.cat((projected, tiles[:, -1:]), dim=-1)
