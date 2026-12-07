"""Learned-query MIL pooling with optional transformer mixing over the queries."""

import torch
from torch import Tensor, nn

from ml.models.aggregators.base import Aggregator
from ml.typing import Bag


class CompactTransformerMIL(Aggregator[Bag]):
    """Pool a bag into a fixed number of learned queries before any self-attention.

    Every query attends to every tile. Attention scales linearly with the number
    of tiles for a fixed query count. The optional encoder block only mixes the
    resulting query vectors. Both variants average the queries and normalize the
    slide vector.

    In evaluation mode the returned tile weights average cross-attention across
    heads and queries. They describe the initial pooling, before any query
    mixing, and do not measure each tile's contribution to the prediction.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        num_heads: int = 4,
        num_queries: int = 8,
        contextualize: bool = False,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_queries < 1:
            raise ValueError("num_queries must be positive.")
        self.feature_dim = feature_dim
        self.queries = nn.Parameter(torch.empty(1, num_queries, feature_dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.query_norm = nn.LayerNorm(feature_dim)
        self.tile_norm = nn.LayerNorm(feature_dim)
        self.cross_attention = nn.MultiheadAttention(
            feature_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_dropout = nn.Dropout(dropout)
        self.context_block = (
            nn.TransformerEncoderLayer(
                d_model=feature_dim,
                nhead=num_heads,
                dim_feedforward=2 * feature_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            if contextualize
            else nn.Identity()
        )
        self.output_norm = nn.LayerNorm(feature_dim)

    @property
    def out_dim(self) -> int:
        return self.feature_dim

    def forward(self, bag: Tensor) -> tuple[Tensor, Tensor | None]:
        if bag.ndim != 2 or bag.shape[0] == 0 or bag.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected a nonempty tile bag of shape (N, {self.feature_dim}), "
                f"got {tuple(bag.shape)}."
            )

        tiles = self.tile_norm(bag).unsqueeze(0)
        pooled, weights = self.cross_attention(
            self.query_norm(self.queries),
            tiles,
            tiles,
            need_weights=not self.training,
        )
        queries = self.context_block(self.queries + self.cross_dropout(pooled))
        slide = self.output_norm(queries.mean(dim=1)).squeeze(0)
        attention = weights[0].mean(dim=0) if weights is not None else None
        return slide, attention
