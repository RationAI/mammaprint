"""Learn a compact nonlinear representation of each frozen tile embedding."""

from torch import Tensor, nn

from ml.models.encoders.base import Encoder


class TileProjector(Encoder):
    def __init__(
        self, in_dim: int, out_dim: int, dropout: float, hidden_dim: int | None = None
    ) -> None:
        super().__init__()
        self._out_dim = out_dim
        projection_width = out_dim if hidden_dim is None else hidden_dim
        self.projection = nn.Linear(in_dim, projection_width)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.output = (
            nn.Identity() if hidden_dim is None else nn.Linear(hidden_dim, out_dim)
        )

    @property
    def out_dim(self) -> int:
        return self._out_dim

    def forward(self, tiles: Tensor) -> Tensor:
        return self.output(self.dropout(self.activation(self.projection(tiles))))
