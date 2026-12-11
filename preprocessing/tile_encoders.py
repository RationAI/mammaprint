"""Tile encoders and their preprocessing contracts for saved embeddings."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    model_id: str
    feature_dim: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    normalization: str


ENCODERS = {
    "virchow2": EncoderSpec(
        "virchow2",
        "paige-ai/Virchow2",
        2560,
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
        "imagenet-rgb-fp32-v1",
    ),
    **{
        f"h_optimus_{version}": EncoderSpec(
            f"h_optimus_{version}",
            f"bioptimus/H-optimus-{version}",
            1536,
            (0.707223, 0.578729, 0.703617),
            (0.211883, 0.230117, 0.177517),
            "h-optimus-rgb-fp32-v1",
        )
        for version in (0, 1)
    },
    "midnight_12k": EncoderSpec(
        "midnight_12k",
        "kaiko-ai/midnight",
        3072,
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
        "midnight-rgb-fp32-v1",
    ),
    "midnight_12k_spectra": EncoderSpec(
        "midnight_12k_spectra",
        "medarc/Midnight-12k-SPECTRA",
        3072,
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
        "midnight-rgb-fp32-v1",
    ),
    "prov_gigapath": EncoderSpec(
        "prov_gigapath",
        "prov-gigapath/prov-gigapath",
        1536,
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
        "imagenet-rgb-fp32-v1",
    ),
}


def encoder_spec(name: str = "virchow2") -> EncoderSpec:
    try:
        return ENCODERS[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown tile encoder {name!r}; choose from {tuple(ENCODERS)}"
        ) from exc


class Virchow2(nn.Module):
    spec = ENCODERS["virchow2"]
    embed_dim = spec.feature_dim

    def __init__(self, revision: str | None = None) -> None:
        super().__init__()
        import timm
        from timm.layers.mlp import SwiGLUPacked

        self.revision = revision
        model_id = f"hf-hub:{self.spec.model_id}"
        if revision is not None:
            model_id = f"{model_id}@{revision}"
        self.module = timm.create_model(
            model_id,
            pretrained=True,
            mlp_layer=SwiGLUPacked,
            act_layer=nn.SiLU,
        ).eval()

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.module(x)
        # Exclude the four register tokens; retain CLS plus mean patch features.
        return torch.cat([output[:, 0], output[:, 5:].mean(1)], dim=-1)


class HOptimus(nn.Module):
    def __init__(self, version: int = 0, revision: str | None = None) -> None:
        super().__init__()
        if version not in (0, 1):
            raise ValueError("HOptimus version must be 0 or 1")
        if revision is None or not re.fullmatch(r"[a-fA-F0-9]{40}", revision):
            raise ValueError(
                "HOptimus requires a pinned 40-character Hugging Face commit SHA"
            )
        import timm

        self.spec = ENCODERS[f"h_optimus_{version}"]
        self.embed_dim = self.spec.feature_dim
        self.revision = revision
        model_id = f"hf-hub:{self.spec.model_id}"
        if revision is not None:
            model_id = f"{model_id}@{revision}"
        self.module = timm.create_model(
            model_id,
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=False,
        ).eval()

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (3, 224, 224):
            raise ValueError("HOptimus requires RGB tiles of shape (N, 3, 224, 224)")
        features = self.module(x)
        if features.shape != (x.shape[0], self.embed_dim):
            raise ValueError(
                f"Unexpected HOptimus feature shape {tuple(features.shape)}"
            )
        return features


class Midnight(nn.Module):
    """Midnight-12k and its SPECTRA-merged variant through transformers.

    Both checkpoints are Hugging Face ``Dinov2Model`` weights (hidden size 1536,
    no register tokens, final layer norm applied by the model). The embedding is
    the model card's classification recipe: CLS concatenated with the mean of
    the 256 patch tokens of a 224 x 224 tile (3,072 features).
    """

    def __init__(self, name: str = "midnight_12k", revision: str | None = None) -> None:
        super().__init__()
        if name not in MIDNIGHT_ENCODERS:
            raise ValueError(f"Midnight name must be one of {MIDNIGHT_ENCODERS}")
        if revision is None or not re.fullmatch(r"[a-fA-F0-9]{40}", revision):
            raise ValueError(
                "Midnight requires a pinned 40-character Hugging Face commit SHA"
            )
        # transformers is not a locked project dependency; import it lazily.
        from transformers import AutoModel

        self.spec = ENCODERS[name]
        self.embed_dim = self.spec.feature_dim
        self.revision = revision
        self.module = AutoModel.from_pretrained(
            self.spec.model_id, revision=revision
        ).eval()

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (3, 224, 224):
            raise ValueError("Midnight requires RGB tiles of shape (N, 3, 224, 224)")
        tokens = self.module(x).last_hidden_state
        if tokens.shape != (x.shape[0], 257, self.embed_dim // 2):
            raise ValueError(f"Unexpected Midnight token shape {tuple(tokens.shape)}")
        return torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=-1)


class ProvGigaPath(nn.Module):
    """Prov-GigaPath ViT-g/14 tile encoder (1,536-dim pooled output) via timm.

    Accepts 224 x 224 RGB tiles directly with ImageNet normalization (no Resize
    256 + CenterCrop 224) so every MammaPrint encoder sees the identical L1 FOV.
    """

    spec = ENCODERS["prov_gigapath"]
    embed_dim = spec.feature_dim

    def __init__(self, revision: str | None = None) -> None:
        super().__init__()
        if revision is None or not re.fullmatch(r"[a-fA-F0-9]{40}", revision):
            raise ValueError(
                "ProvGigaPath requires a pinned 40-character Hugging Face commit SHA"
            )
        import timm

        self.revision = revision
        model_id = f"hf-hub:{self.spec.model_id}@{revision}"
        self.module = timm.create_model(model_id, pretrained=True).eval()

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (3, 224, 224):
            raise ValueError(
                "ProvGigaPath requires RGB tiles of shape (N, 3, 224, 224)"
            )
        features = self.module(x)
        if features.shape != (x.shape[0], self.embed_dim):
            raise ValueError(
                f"Unexpected ProvGigaPath feature shape {tuple(features.shape)}"
            )
        return features


MIDNIGHT_ENCODERS = ("midnight_12k", "midnight_12k_spectra")


def create_encoder(
    name: str, revision: str | None = None
) -> Virchow2 | HOptimus | Midnight | ProvGigaPath:
    spec = encoder_spec(name)
    if spec.name == "virchow2":
        return Virchow2(revision=revision)
    if spec.name in MIDNIGHT_ENCODERS:
        return Midnight(spec.name, revision=revision)
    if spec.name == "prov_gigapath":
        return ProvGigaPath(revision=revision)
    return HOptimus(version=int(spec.name[-1]), revision=revision)
