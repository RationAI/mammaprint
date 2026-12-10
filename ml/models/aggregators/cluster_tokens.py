"""Count-weighted pooling with optional attention over representative clusters."""

from torch import Tensor, nn

from ml.models.aggregators.base import Aggregator
from ml.typing import Bag


class ClusterTokenPool(Aggregator[Bag]):
    """Pool projected centroids using the cluster counts in the final column.

    In the contextual arm, adding log counts to key logits gives repeated
    identical tiles the same total softmax mass as their representative token.
    Both arms take a count-weighted average followed by the same output norm.
    Returned weights describe cluster membership proportions only.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        num_heads: int = 4,
        contextualize: bool = False,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.context_block = (
            nn.TransformerEncoderLayer(
                d_model=feature_dim,
                nhead=num_heads,
                dim_feedforward=2 * feature_dim,
                dropout=dropout,
                activation="gelu",
                norm_first=True,
            )
            if contextualize
            else None
        )
        self.output_norm = nn.LayerNorm(feature_dim)

    @property
    def out_dim(self) -> int:
        return self.feature_dim

    def forward(self, bag: Tensor) -> tuple[Tensor, Tensor]:
        width = self.feature_dim + 1
        if bag.ndim != 2 or bag.shape[0] == 0 or bag.shape[1] != width:
            raise ValueError(f"Expected a nonempty counted bag of shape (N, {width}).")

        centroids, counts = bag[:, :-1], bag[:, -1]
        if self.context_block is not None:
            key_bias = counts.log().expand(len(counts), -1)
            # Use the layer's unbatched path to preserve the additive attention
            # bias. The batched inference fast path can treat it as a mask.
            centroids = self.context_block(centroids, src_mask=key_bias)
        weights = counts / counts.sum()
        slide = self.output_norm((centroids * weights[:, None]).sum(dim=0))
        return slide, weights
