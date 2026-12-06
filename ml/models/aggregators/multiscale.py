"""Multi-scale MIL aggregator.

Consumes a multi-scale bag — a list of aligned regions, each mapping
``level -> Tensor[K, D]`` (a coarse tile plus the finer tiles that zoom into its
footprint). Each region is fused across levels into a single region vector, then a
nested :class:`~ml.models.aggregators.base.Aggregator` (the ``region_pool``, e.g.
gated attention) pools the region vectors into the slide vector.

Fusion and region-pooling are kept separate so they stay composable: the
region-pool is any flat aggregator, and the fusion mode is swappable. ``mean``
fusion is implemented for the skeleton; ``concat``/``attention`` are marked
extension points.
"""

import torch
from torch import Tensor, nn

from ml.models.aggregators.base import Aggregator
from ml.models.encoders.base import Encoder
from ml.typing import Bag, MultiScaleBag


class MultiScaleMIL(Aggregator[MultiScaleBag]):
    """Encode + fuse aligned multi-level tiles per region, then pool regions.

    Owns the whole multi-scale path so the LightningModule stays flat and never
    branches on bag structure. It holds its own ``encoder`` (applied per level to a
    region's tiles before fusion); the module-level encoder is set to identity in a
    multi-scale experiment to avoid double-encoding.

    Args:
        feature_dim: Per-tile feature width ``D`` after encoding (shared across
            levels when the same encoder produced every level).
        region_pool: A flat :class:`Aggregator` (e.g. ``AttentionMIL``) that pools
            the per-region vectors ``(num_regions, D)`` into the slide vector. Its
            ``feature_dim`` must equal ``feature_dim`` (mean fusion keeps width).
        encoder: Per-tile encoder applied to each level's tiles (identity for
            precomputed embeddings, an image backbone for raw tiles). Defaults to
            identity (no-op) when omitted.
        fusion: How to fuse a region's per-level tiles into one vector. ``"mean"``
            (implemented): mean-pool each level's tiles, then average across levels.
    """

    def __init__(
        self,
        feature_dim: int,
        region_pool: Aggregator[Bag],
        encoder: Encoder | None = None,
        fusion: str = "mean",
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.region_pool = region_pool
        self.encoder = encoder or nn.Identity()
        self.fusion = fusion

    @property
    def out_dim(self) -> int:
        return self.region_pool.out_dim

    def _fuse_region(self, region: dict[int, Tensor]) -> Tensor:
        """Encode then fuse one region's per-level tiles into a single ``(D,)`` vector."""
        if self.fusion == "mean":
            # Encode each level's tiles, mean within each level (ignoring empty
            # levels), then average across levels — keeps the feature width at D.
            per_level = [
                self.encoder(tiles).mean(dim=0)
                for tiles in region.values()
                if tiles.numel()
            ]
            return torch.stack(per_level).mean(dim=0)

        # TODO: extension points — concat per-level vectors, or cross-attention
        # between the coarse tile and its finer children.
        raise NotImplementedError(f"Unsupported fusion mode: {self.fusion!r}")

    def forward(self, bag: MultiScaleBag) -> tuple[Tensor, Tensor | None]:
        region_vectors = torch.stack([self._fuse_region(r) for r in bag])  # (R, D)
        return self.region_pool(region_vectors)


__all__ = ["MultiScaleMIL"]
