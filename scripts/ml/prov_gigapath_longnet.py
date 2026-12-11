"""Shared Prov-GigaPath LongNet slide-encoder utilities for E579, E608, and E626.

Key runtime invariants verified against the pinned cluster image
(Python 3.12.3, PyTorch 2.11.0+cu130, timm 1.0.26, NVIDIA A40 sm_86, no nvcc):

1. Pinned provenance:
   - Hugging Face repo/revision: ``prov-gigapath/prov-gigapath@64f9e26c15019f2d4f6d9113c6822f88bb16b01b``
   - GitHub package commit: ``prov-gigapath/prov-gigapath@55431e04ff853a08f752a0ba42e6e9c48e60c776``
   - Extra runtime deps (no external ``torchscale`` wheel needed; ``gigapath`` vendors
     ``gigapath.torchscale``): ``einops==0.8.2``, ``fairscale==0.4.13``.
2. FlashAttention-2 LSE shim without ``flash-attn`` / ``nvcc``:
   - Upstream ``DilatedAttention`` hard-asserts ``flash_attn_func is not None``.
   - PyPI ``flash-attn`` ships sdist-only and cannot compile in the ``nvcc``-free
     cluster image.
   - ``install_pytorch_flash_attn_shim()`` patches both
     ``gigapath.torchscale.component.multihead_attention.flash_attn_func`` and
     ``torchscale.component.multihead_attention.flash_attn_func`` (which are two
     distinct module objects because ``LongNet.py`` adds ``gigapath/`` to ``sys.path``)
     to use PyTorch 2.11's built-in FlashAttention-2 CUDA kernel
     ``torch.ops.aten._scaled_dot_product_flash_attention`` on CUDA FP16/BF16 and an
     exact float32 log-sum-exp fallback on CPU / FP32.
3. Exact coordinate rescaling:
   - Maps L1 224-px stride coordinates to Prov-GigaPath's 256-px grid via
     ``np.round(coords.astype(np.float64) * (256.0 / 224.0))`` and asserts all
     grid indices fall within ``[0, slide_ngrids)`` (``1000``).
4. Race-free, revision-pinned weight loading:
   - Downloads ``slide_encoder.pth`` once at the pinned HF commit SHA (avoiding
     upstream ``create_model``'s unpinned ``force_download=True`` multi-arm race)
     and verifies strict state-dict key coverage (allowing only non-persistent
     ``pos_embed`` to be absent from the checkpoint).
"""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor, nn


GIGAPATH_HF_REPO = "prov-gigapath/prov-gigapath"
GIGAPATH_HF_REVISION = "64f9e26c15019f2d4f6d9113c6822f88bb16b01b"
GIGAPATH_CODE_COMMIT = "55431e04ff853a08f752a0ba42e6e9c48e60c776"
GIGAPATH_MODEL_ARCH = "gigapath_slide_enc12l768d"
GIGAPATH_SLIDE_WEIGHTS_FILENAME = "slide_encoder.pth"
GIGAPATH_EMBED_DIM = 768
GIGAPATH_TILE_DIM = 1536
GIGAPATH_TILE_SIZE = 256
GIGAPATH_SLIDE_NGRIDS = 1000
GIGAPATH_COORD_SCALE = 256.0 / 224.0

GIGAPATH_PIP_SPECS = (
    "einops==0.8.2",
    "fairscale==0.4.13",
    f"git+https://github.com/prov-gigapath/prov-gigapath.git@{GIGAPATH_CODE_COMMIT}",
)

DEFAULT_TILE_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_prov_gigapath/l1.yaml"
DEFAULT_SLIDE_CARD = (
    "configs/data/derived/cancer_mask_5_qc_residual90_prov_gigapath_slide_cls/l1.yaml"
)


def rescale_coords_to_gigapath(
    coords: np.ndarray,
    *,
    tile_size: int = GIGAPATH_TILE_SIZE,
    slide_ngrids: int = GIGAPATH_SLIDE_NGRIDS,
) -> np.ndarray:
    """Rescale 224-px L1 coordinates to Prov-GigaPath's 256-px grid with bounds check."""
    arr = np.asarray(coords)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) tile coordinates, got shape {arr.shape}")
    if len(arr) == 0:
        return np.empty((0, 2), dtype=np.float32)
    if (arr < 0).any():
        raise ValueError("Tile coordinates must be non-negative")
    rescaled = np.round(arr.astype(np.float64) * GIGAPATH_COORD_SCALE)
    grid = np.floor(rescaled / float(tile_size)).astype(np.int64)
    if (grid < 0).any() or (grid >= slide_ngrids).any():
        raise ValueError(
            f"Rescaled tile grid indices exceed [0, {slide_ngrids}): "
            f"min={grid.min(axis=0).tolist()}, max={grid.max(axis=0).tolist()}"
        )
    return rescaled.astype(np.float32)


def sdpa_lse_flash_attn_func(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dropout: float = 0.0,
    bias: Tensor | None = None,
    softmax_scale: float | None = None,
    is_causal: bool = False,
) -> tuple[Tensor, Tensor]:
    """Drop-in replacement for torchscale's ``flash_attn_func`` returning ``(attn, lse)``.

    Inputs ``q, k, v`` have shape ``(B, L, H, D)``; returns ``attn`` of shape
    ``(B, L, H, D)`` and float32 ``lse`` of shape ``(B, H, L)``.
    """
    if bias is not None:
        raise ValueError("DilatedAttention flash_attn_func does not support explicit bias")
    _b, seq_len, _h, head_dim = q.shape
    scale = (head_dim**-0.5) if softmax_scale is None else float(softmax_scale)
    eff_dropout = float(dropout) if torch.is_grad_enabled() else 0.0

    qt = q.transpose(1, 2).contiguous()
    kt = k.transpose(1, 2).contiguous()
    vt = v.transpose(1, 2).contiguous()

    if (
        q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    ):
        res = torch.ops.aten._scaled_dot_product_flash_attention(
            qt,
            kt,
            vt,
            dropout_p=eff_dropout,
            is_causal=bool(is_causal),
            return_debug_mask=False,
            scale=scale,
        )
        out = res[0].transpose(1, 2)
        lse = res[1][:, :, :seq_len].float()
        return out, lse

    # Exact float32 log-sum-exp fallback (CPU or float32 CUDA).
    logits = torch.matmul(qt.float(), kt.float().transpose(-2, -1)) * scale
    if is_causal:
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=q.device, dtype=torch.bool),
            diagonal=1,
        )
        logits = logits.masked_fill(causal_mask, float("-inf"))
    lse = torch.logsumexp(logits, dim=-1)  # (B, H, L) float32
    probs = torch.softmax(logits, dim=-1).to(q.dtype)
    if eff_dropout > 0.0:
        probs = F.dropout(probs, p=eff_dropout, training=True)
    out = torch.matmul(probs, vt).transpose(1, 2)
    return out, lse


def install_pytorch_flash_attn_shim() -> list[str]:
    """Patch torchscale's ``flash_attn_func`` when upstream ``flash_attn`` is absent."""
    # Ensure gigapath.slide_encoder is imported first so LongNet.py registers the
    # vendored ``torchscale`` alias on sys.path before we patch both module objects.
    importlib.import_module("gigapath.slide_encoder")
    patched: list[str] = []
    for mod_name in (
        "gigapath.torchscale.component.multihead_attention",
        "torchscale.component.multihead_attention",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if getattr(mod, "flash_attn_func", None) is None:
            mod.flash_attn_func = sdpa_lse_flash_attn_func
            patched.append(mod_name)
    return patched


def download_slide_encoder_weights(
    *,
    cache_dir: Path | str | None = None,
    repo_id: str = GIGAPATH_HF_REPO,
    revision: str = GIGAPATH_HF_REVISION,
    filename: str = GIGAPATH_SLIDE_WEIGHTS_FILENAME,
) -> Path:
    """Download ``slide_encoder.pth`` once at the pinned HF commit SHA (race-free)."""
    import huggingface_hub

    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "revision": revision,
    }
    if cache_dir is not None:
        kwargs["local_dir"] = str(cache_dir)
    downloaded = huggingface_hub.hf_hub_download(**kwargs)
    return Path(downloaded)


def _load_checkpoint_state_dict(weights_path: Path) -> dict[str, Tensor]:
    try:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        return ckpt["model"]
    if isinstance(ckpt, dict):
        return ckpt
    raise ValueError(f"Unexpected Prov-GigaPath checkpoint payload in {weights_path}")


def build_prov_gigapath_slide_encoder(
    *,
    model_name: str = GIGAPATH_MODEL_ARCH,
    in_chans: int = GIGAPATH_TILE_DIM,
    drop_path_rate: float = 0.0,
    dropout: float = 0.25,
    weights_path: Path | str | None = None,
    cache_dir: Path | str | None = None,
    revision: str = GIGAPATH_HF_REVISION,
) -> tuple[nn.Module, int]:
    """Build and strictly load the pinned Prov-GigaPath LongNet slide encoder."""
    try:
        import timm

        install_pytorch_flash_attn_shim()
    except ImportError as exc:
        raise ImportError(
            "Prov-GigaPath slide encoder requires 'gigapath' (pinned commit "
            f"{GIGAPATH_CODE_COMMIT}), 'einops', and 'fairscale'."
        ) from exc

    resolved_weights = (
        Path(weights_path)
        if weights_path is not None
        else download_slide_encoder_weights(cache_dir=cache_dir, revision=revision)
    )
    if not resolved_weights.is_file():
        raise FileNotFoundError(
            f"Missing Prov-GigaPath slide encoder weights: {resolved_weights}"
        )

    model = timm.create_model(
        model_name,
        pretrained=False,
        in_chans=in_chans,
        drop_path_rate=drop_path_rate,
        dropout=dropout,
        global_pool=False,
    )
    state_dict = _load_checkpoint_state_dict(resolved_weights)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # ``pos_embed`` is a non-persistent fixed 2D sin-cos buffer initialized in __init__.
    disallowed_missing = [k for k in missing if k != "pos_embed"]
    if disallowed_missing or unexpected:
        raise ValueError(
            f"Prov-GigaPath state_dict mismatch: missing={disallowed_missing}, "
            f"unexpected={unexpected}"
        )
    embed_dim = int(getattr(model, "embed_dim", GIGAPATH_EMBED_DIM))
    return model, embed_dim


def resolve_gigapath_tile_card(
    *,
    root: Path,
    card_path: Path | None = None,
    allow_placeholder: bool = False,
) -> dict[str, Any]:
    """Read and validate E573 Prov-GigaPath tile-embedding card (sharded or split URIs)."""
    resolved = card_path if card_path is not None else Path(root) / DEFAULT_TILE_CARD
    if not resolved.is_file():
        if allow_placeholder:
            return {
                "card_path": str(resolved),
                "card_sha256": "placeholder-missing-e573-card",
                "layout": "sharded",
                "shards": {
                    str(i): "mlflow-artifacts:/3/<run_id>/artifacts" for i in range(4)
                },
                "pending": True,
            }
        raise ValueError(
            f"Prerequisite E573 (I06) dataset card missing: {resolved}. "
            "Create and commit the Prov-GigaPath L1 CM5 residual90 dataset card "
            "with verified shard/split MLflow URIs before rendering."
        )
    raw = resolved.read_bytes()
    card_sha = hashlib.sha256(raw).hexdigest()
    data = yaml.safe_load(raw) or {}

    if "shard_runs" in data:
        runs = data["shard_runs"]
        if not isinstance(runs, dict) or not runs:
            raise ValueError(f"Invalid shard_runs mapping in {resolved}")
        shards = {
            str(shard): f"mlflow-artifacts:/3/{run_id}/artifacts"
            for shard, run_id in sorted(runs.items(), key=lambda kv: int(kv[0]))
        }
        pending = any(
            not isinstance(run_id, str) or "<" in run_id or len(run_id) != 32
            for run_id in runs.values()
        )
        if pending and not allow_placeholder:
            raise ValueError(
                f"Unpublished shard_runs in {resolved}: {runs!r}. "
                "Complete the four E573 Prov-GigaPath tile-embedding shards first."
            )
        return {
            "card_path": str(resolved),
            "card_sha256": card_sha,
            "layout": "sharded",
            "shards": shards,
            "pending": pending,
        }

    uris = data.get("uris", {})
    train_uri, val_uri = uris.get("train"), uris.get("val")
    pending = any(
        not isinstance(u, str) or not u.startswith("mlflow-artifacts:/") or "<" in u
        for u in (train_uri, val_uri)
    )
    if pending and not allow_placeholder:
        raise ValueError(
            f"Unpublished split URIs in {resolved}: train={train_uri!r}, val={val_uri!r}. "
            "Complete E573 Prov-GigaPath tile-embedding production first."
        )
    return {
        "card_path": str(resolved),
        "card_sha256": card_sha,
        "layout": "split",
        "train_uri": str(train_uri),
        "val_uri": str(val_uri),
        "pending": pending,
    }
