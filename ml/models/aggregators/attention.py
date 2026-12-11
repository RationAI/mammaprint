"""Gated-attention MIL aggregator.

Inspired by "Attention-based Deep Multiple Instance Learning" (Ilse et al., 2018,
arXiv:1802.04712) and adapted from the RationAI ``feature/mil`` reference
implementation to the encoder -> aggregator -> head contract.
"""

import torch
from torch import Tensor, nn

from ml.models.aggregators.base import Aggregator
from ml.typing import Bag


class AttentionMIL(Aggregator[Bag]):
    """Gated-attention pooling over a bag of tile features.

    Learns a scalar attention weight per tile via the gated mechanism
    ``tanh(V h) * sigmoid(U h)``, softmax-normalises the weights across the bag,
    and returns the attention-weighted sum of tile features. The per-tile weights
    are returned for interpretability (heatmaps).

    Args:
        feature_dim: Dimensionality of the incoming tile features.
        attention_dim: Width of the attention hidden layer.
        normalize_features: Apply LayerNorm before scoring and pooling.
        standardize_logits: Per-slide z-score attention logits before scaling
            and softmax to prevent high-entropy collapse on large bags.
        logit_scale: Inverse temperature multiplier applied to attention logits
            before softmax (e.g. ``5.0`` to cross the ``O(log N)`` phase boundary).
        logit_eps: Minimum denominator when standardizing per-slide logits.
    """

    def __init__(
        self,
        feature_dim: int,
        attention_dim: int = 512,
        normalize_features: bool = True,
        standardize_logits: bool = False,
        logit_scale: float = 1.0,
        logit_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if logit_scale <= 0:
            raise ValueError("logit_scale must be positive.")
        if logit_eps <= 0:
            raise ValueError("logit_eps must be positive.")
        self.feature_dim = feature_dim
        self.standardize_logits = standardize_logits
        self.logit_scale = float(logit_scale)
        self.logit_eps = float(logit_eps)
        self.norm = nn.LayerNorm(feature_dim) if normalize_features else nn.Identity()
        self.attention_v = nn.Linear(feature_dim, attention_dim)
        self.attention_u = nn.Linear(feature_dim, attention_dim)
        self.attention_weights = nn.Linear(attention_dim, 1)

    @property
    def out_dim(self) -> int:
        return self.feature_dim

    def attention_inputs(self, bag: Tensor) -> tuple[Tensor, Tensor]:
        """Return the tile values and logits used by the attention pool."""
        bag = self.norm(bag)  # (N, D)

        gate = torch.tanh(self.attention_v(bag)) * torch.sigmoid(
            self.attention_u(bag)
        )  # (N, attention_dim)
        scores = self.attention_weights(gate).squeeze(-1)  # (N,)
        if self.standardize_logits and scores.numel() > 1:
            std = scores.std(unbiased=False).clamp_min(self.logit_eps)
            scores = (scores - scores.mean()) / std
        if self.logit_scale != 1.0:
            scores = scores * self.logit_scale
        return bag, scores

    def forward(self, bag: Tensor) -> tuple[Tensor, Tensor]:
        bag, scores = self.attention_inputs(bag)
        attention = torch.softmax(scores, dim=0)  # (N,)

        pooled = (attention.unsqueeze(-1) * bag).sum(dim=0)  # (D,)
        return pooled, attention


__all__ = ["AttentionMIL"]
