"""Pure-PyTorch TransMIL with Nystrom attention, real-grid PPEG, and Lookahead wrapper (E625)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class DropPath(nn.Module):
    """Stochastic depth per residual sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep) / keep
        return x * mask


def _moore_penrose_iter_pinv(x: Tensor, iters: int = 6) -> Tensor:
    """Iterative Moore-Penrose pseudoinverse from Xiong et al. (Nystromformer)."""
    abs_x = x.abs()
    col = abs_x.sum(dim=-1)
    row = abs_x.sum(dim=-2)
    denom = (col.max(dim=-1).values * row.max(dim=-1).values).clamp_min(1e-8)
    z = x.transpose(-1, -2) / denom.unsqueeze(-1).unsqueeze(-1)
    eye = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
    for _ in range(iters):
        xz = x @ z
        z = 0.25 * z @ (
            13.0 * eye - xz @ (15.0 * eye - xz @ (7.0 * eye - xz))
        )
    return z


class NystromAttention(nn.Module):
    """O(N * m) Nystrom self-attention with depthwise value residual (Shao et al. 2021)."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        num_landmarks: int = 64,
        pinv_iterations: int = 6,
        residual: bool = True,
        residual_conv_kernel: int = 33,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads}).")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.num_landmarks = num_landmarks
        self.pinv_iterations = pinv_iterations

        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj_drop = nn.Dropout(proj_dropout)

        self.res_conv: nn.Conv2d | None = None
        if residual:
            pad = residual_conv_kernel // 2
            self.res_conv = nn.Conv2d(
                heads,
                heads,
                kernel_size=(residual_conv_kernel, 1),
                padding=(pad, 0),
                groups=heads,
                bias=False,
            )

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, N, D)
        b, n, d = x.shape
        qkv = self.to_qkv(x).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (B, H, N, Dh)
        q = q * self.scale

        if n <= self.num_landmarks:
            attn = torch.softmax(q @ k.transpose(-1, -2), dim=-1)
            attn = self.attn_drop(attn)
            out = attn @ v
        else:
            m = self.num_landmarks
            # Pad sequence length to a multiple of m for segment-mean landmarks.
            rem = n % m
            pad_len = (m - rem) % m
            if pad_len > 0:
                q_p = F.pad(q, (0, 0, 0, pad_len))
                k_p = F.pad(k, (0, 0, 0, pad_len))
            else:
                q_p, k_p = q, k
            seg = q_p.shape[2] // m
            q_lm = q_p.reshape(b, self.heads, m, seg, self.head_dim).mean(dim=3)
            k_lm = k_p.reshape(b, self.heads, m, seg, self.head_dim).mean(dim=3)

            k1 = torch.softmax(q @ k_lm.transpose(-1, -2), dim=-1)  # (B, H, N, m)
            k2 = torch.softmax(q_lm @ k_lm.transpose(-1, -2), dim=-1)  # (B, H, m, m)
            k3 = torch.softmax(q_lm @ k.transpose(-1, -2), dim=-1)  # (B, H, m, N)
            k2_pinv = _moore_penrose_iter_pinv(k2, iters=self.pinv_iterations)
            k1 = self.attn_drop(k1)
            out = (k1 @ k2_pinv) @ (k3 @ v)

        if self.res_conv is not None:
            out = out + self.res_conv(v)

        out = out.transpose(1, 2).reshape(b, n, d)
        return self.proj_drop(self.to_out(out))


class NystromTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        mlp_ratio: float = 4.0,
        num_landmarks: int = 64,
        attn_dropout: float = 0.0,
        dropout: float = 0.1,
        drop_path: float = 0.0,
        residual_init_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = NystromAttention(
            dim=dim,
            heads=heads,
            num_landmarks=num_landmarks,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.drop_path1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self.drop_path2 = DropPath(drop_path)

        if residual_init_scale is not None:
            with torch.no_grad():
                self.attn.to_out.weight.mul_(residual_init_scale)
                self.ffn[3].weight.mul_(residual_init_scale)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.ffn(self.norm2(x)))
        return x


class RealGridPPEG(nn.Module):
    """Pyramid Position Encoding Generator (3x3, 5x5, 7x7 depthwise convs) on real tile coordinates."""

    def __init__(
        self,
        dim: int,
        mode: str = "real_grid",
        max_grid: int = 256,
    ) -> None:
        super().__init__()
        if mode not in {"real_grid", "identity", "permuted_grid"}:
            raise ValueError(f"Unsupported PPEG mode: {mode}")
        self.dim = dim
        self.mode = mode
        self.max_grid = max_grid
        self.conv3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.conv5 = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.conv7 = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)

    def _grid_indices(self, coords: Tensor) -> tuple[Tensor, Tensor, int, int]:
        """Map level-0 (x, y) pixel coordinates onto compact integer grid cells."""
        # coords: (N, 2)
        shifted = coords - coords.min(dim=0).values
        steps: list[float] = []
        for axis in (0, 1):
            uniq = torch.unique(shifted[:, axis], sorted=True)
            if uniq.numel() >= 2:
                diffs = uniq[1:] - uniq[:-1]
                pos = diffs[diffs > 0]
                if pos.numel() > 0:
                    steps.append(float(pos.min().item()))
        step = min(steps) if steps else 1.0
        gx = torch.round(shifted[:, 0] / step).long()
        gy = torch.round(shifted[:, 1] / step).long()

        w = int(gx.max().item()) + 1
        h = int(gy.max().item()) + 1
        if w > self.max_grid:
            gx = torch.clamp((gx.float() * (self.max_grid - 1) / max(w - 1, 1)).long(), 0, self.max_grid - 1)
            w = self.max_grid
        if h > self.max_grid:
            gy = torch.clamp((gy.float() * (self.max_grid - 1) / max(h - 1, 1)).long(), 0, self.max_grid - 1)
            h = self.max_grid
        return gx, gy, h, w

    def forward(
        self,
        tokens: Tensor,
        coords: Tensor | None,
        perm: Tensor | None = None,
    ) -> Tensor:
        """Apply PPEG to non-CLS tokens ``tokens[:, 1:]`` while leaving CLS at index 0 intact."""
        if self.mode == "identity" or coords is None or tokens.shape[1] <= 1:
            return tokens
        cls_tok = tokens[:, :1]  # (1, 1, D)
        feat = tokens[:, 1:]  # (1, N, D)
        n = feat.shape[1]
        gx, gy, h, w = self._grid_indices(coords)
        if self.mode == "permuted_grid" and perm is not None:
            gx = gx[perm]
            gy = gy[perm]

        flat_idx = gy * w + gx  # (N,)
        grid = feat.new_zeros((h * w, self.dim))
        counts = feat.new_zeros((h * w, 1))
        grid.index_add_(0, flat_idx, feat[0])
        counts.index_add_(0, flat_idx, torch.ones((n, 1), device=feat.device, dtype=feat.dtype))
        grid = grid / counts.clamp_min(1.0)
        canvas = grid.view(h, w, self.dim).permute(2, 0, 1).unsqueeze(0)  # (1, D, H, W)
        conv_out = self.conv3(canvas) + self.conv5(canvas) + self.conv7(canvas)
        gathered = conv_out[0].permute(1, 2, 0).reshape(h * w, self.dim)[flat_idx]
        updated = feat + gathered.unsqueeze(0)
        return torch.cat([cls_tok, updated], dim=1)


class TransMILPPEG(nn.Module):
    """TransMIL with 2 Nystromformer layers, real-grid PPEG, and CLS readout."""

    def __init__(
        self,
        in_dim: int,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_landmarks: int = 64,
        mlp_ratio: float = 2.0,
        ppeg_mode: str = "real_grid",
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        drop_path: float = 0.0,
        head_dropout: float = 0.0,
        head_init_gain: float = 1.0,
        residual_init_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.layer1 = NystromTransformerBlock(
            dim=embed_dim,
            heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_landmarks=num_landmarks,
            attn_dropout=attn_dropout,
            dropout=dropout,
            drop_path=drop_path,
            residual_init_scale=residual_init_scale,
        )
        self.ppeg = RealGridPPEG(dim=embed_dim, mode=ppeg_mode)
        self.layer2 = NystromTransformerBlock(
            dim=embed_dim,
            heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_landmarks=num_landmarks,
            attn_dropout=attn_dropout,
            dropout=dropout,
            drop_path=drop_path,
            residual_init_scale=residual_init_scale,
        )
        self.cls_norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(embed_dim, 1),
        )
        nn.init.xavier_uniform_(self.head[1].weight, gain=head_init_gain)
        nn.init.zeros_(self.head[1].bias)

    def aggregator_modules(self) -> tuple[nn.Module, ...]:
        return (self.layer1, self.ppeg, self.layer2, self.cls_norm)

    def aggregator_l2_norm(self) -> float:
        sq = float(self.cls_token.detach().float().square().sum().item())
        for mod in self.aggregator_modules():
            for p in mod.parameters():
                sq += float(p.detach().float().square().sum().item())
        return float(math.sqrt(sq))

    def forward(
        self,
        bag: Tensor,
        coords: Tensor | None = None,
        perm: Tensor | None = None,
    ) -> Tensor:
        # bag: (N, D)
        h = self.encoder(bag).unsqueeze(0)  # (1, N, E)
        x = torch.cat([self.cls_token, h], dim=1)  # (1, N + 1, E)
        x = self.layer1(x)
        x = self.ppeg(x, coords, perm=perm)
        x = self.layer2(x)
        cls_vec = self.cls_norm(x[:, 0])  # (1, E)
        return self.head(cls_vec).squeeze()


class Lookahead:
    """Exact Lookahead optimizer wrapper (Zhang et al. 2019) around any PyTorch optimizer."""

    def __init__(
        self,
        base_optimizer: torch.optim.Optimizer,
        k: int = 5,
        alpha: float = 0.5,
    ) -> None:
        if k < 1 or not 0.0 < alpha <= 1.0:
            raise ValueError("Lookahead requires k >= 1 and 0 < alpha <= 1.")
        self.optimizer = base_optimizer
        self.k = int(k)
        self.alpha = float(alpha)
        self._step = 0
        self.param_groups = self.optimizer.param_groups
        self._slow: list[list[Tensor]] = [
            [p.detach().clone() for p in group["params"]]
            for group in self.optimizer.param_groups
        ]

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        self.optimizer.step()
        self._step += 1
        if self._step % self.k == 0:
            for group, slow_group in zip(
                self.optimizer.param_groups, self._slow, strict=True
            ):
                for fast, slow in zip(group["params"], slow_group, strict=True):
                    slow.add_(fast.detach() - slow, alpha=self.alpha)
                    fast.copy_(slow)

    @torch.no_grad()
    def sync_slow_to_fast(self) -> None:
        for group, slow_group in zip(
            self.optimizer.param_groups, self._slow, strict=True
        ):
            for fast, slow in zip(group["params"], slow_group, strict=True):
                fast.copy_(slow)
