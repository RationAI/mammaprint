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


def create_encoder(name: str, revision: str | None = None) -> Virchow2 | HOptimus:
    spec = encoder_spec(name)
    if spec.name == "virchow2":
        return Virchow2(revision=revision)
    return HOptimus(version=int(spec.name[-1]), revision=revision)
