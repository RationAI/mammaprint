"""Agent attention for contextualizing tiles before mean pooling."""

import torch
from torch import Tensor, nn

from ml.models.aggregators.base import Aggregator
from ml.typing import Bag


class AgentAttentionMIL(Aggregator[Bag]):
    """Gather tile information into agents, then broadcast it back to tiles.

    Learned agents first attend to all tiles. Each tile then attends to the
    agent keys and retrieves a mixture of the gathered values. Mean pooling
    uses the original tile features plus those contextual updates. Both
    attention steps use O(N * M) tile-agent pairs for M agents and N tiles.

    Evaluation weights describe only the initial gather, averaged over agents
    and heads. They do not measure contributions to the final prediction.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        num_heads: int = 4,
        num_agents: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_agents < 1:
            raise ValueError("num_agents must be positive.")
        self.feature_dim = feature_dim
        self.agents = nn.Parameter(torch.empty(1, num_agents, feature_dim))
        nn.init.trunc_normal_(self.agents, std=0.02)
        self.agent_norm = nn.LayerNorm(feature_dim)
        self.tile_norm = nn.LayerNorm(feature_dim)
        self.gather = nn.MultiheadAttention(
            feature_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.broadcast = nn.MultiheadAttention(
            feature_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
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
        agents = self.agent_norm(self.agents)
        values, weights = self.gather(
            agents, tiles, tiles, need_weights=not self.training
        )
        context, _ = self.broadcast(tiles, agents, values, need_weights=False)
        contextual_tiles = bag + self.dropout(context.squeeze(0))
        slide = self.output_norm(contextual_tiles.mean(dim=0))
        attention = weights[0].mean(dim=0) if weights is not None else None
        return slide, attention
