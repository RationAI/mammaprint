"""Use just the L2 features pooled on the historical complete pyramids."""

from torch import Tensor

from ml.models.heads.base import Head
from ml.models.heads.linear import LinearHead


class L2PyramidHead(Head):
    """Keep the original L4/L3/L2 selection but train the linear head on L2."""

    def __init__(self, in_dim: int, out_dim: int = 1, dropout: float = 0.5):
        if in_dim != 3 * 2560:
            raise ValueError("Expected three concatenated Virchow2 level means")
        super().__init__(in_dim=in_dim, out_dim=out_dim)
        self.l2_head = LinearHead(in_dim=2560, out_dim=out_dim, dropout=dropout)

    def forward(self, features: Tensor) -> Tensor:
        if features.shape[-1] != self.in_dim:
            raise ValueError("Expected the pooled L4/L3/L2 vector")
        # The frozen pyramid recipe concatenates levels coarse to fine.
        return self.l2_head(features[..., -2560:])
