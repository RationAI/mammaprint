"""Mean pooling of layer-normalised tiles, the control for gated attention."""

from torch import Tensor, nn

from ml.models.aggregators.mean import MeanPool
from ml.typing import Bag


class LayerNormMeanPool(MeanPool):
    """Averages tile features after the trainable LayerNorm of ``AttentionMIL``.

    ``AttentionMIL`` scores and pools layer-normalised tiles, while ``MeanPool``
    averages raw ones. This control equals ``AttentionMIL`` with uniform weights, so
    attention minus this arm isolates the attention weights. It is a separate class
    because ``cache_bag_means`` accepts ``MeanPool`` and averages before any norm.

    Args:
        feature_dim: Dimensionality of the incoming tile features.
    """

    def __init__(self, feature_dim: int) -> None:
        super().__init__(feature_dim)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, bag: Bag) -> tuple[Tensor, None]:
        return super().forward(self.norm(bag))


__all__ = ["LayerNormMeanPool"]
