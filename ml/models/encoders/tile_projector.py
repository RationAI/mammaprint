"""Learn a compact nonlinear representation of each frozen tile embedding."""

from torch import Tensor, nn

from ml.models.encoders.base import Encoder


class TileProjector(Encoder):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        hidden_dim: int | None = None,
        use_layernorm: bool = False,
        weight_init_gain: float | None = None,
    ) -> None:
        super().__init__()
        if weight_init_gain is not None and weight_init_gain <= 0:
            raise ValueError("weight_init_gain must be positive.")
        self._out_dim = out_dim
        projection_width = out_dim if hidden_dim is None else hidden_dim
        self.projection = nn.Linear(in_dim, projection_width)
        self.norm: nn.Module = (
            nn.LayerNorm(projection_width) if use_layernorm else nn.Identity()
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.output = (
            nn.Identity() if hidden_dim is None else nn.Linear(hidden_dim, out_dim)
        )
        if weight_init_gain is not None:
            nn.init.xavier_uniform_(self.projection.weight, gain=weight_init_gain)
            nn.init.zeros_(self.projection.bias)
            if isinstance(self.output, nn.Linear):
                nn.init.xavier_uniform_(self.output.weight, gain=weight_init_gain)
                nn.init.zeros_(self.output.bias)

    @property
    def out_dim(self) -> int:
        return self._out_dim

    def forward(self, tiles: Tensor) -> Tensor:
        return self.output(
            self.dropout(self.activation(self.norm(self.projection(tiles))))
        )
