"""Re-embed the sealed E54 tiles using a checksum-verified offline Virchow2 cache."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from huggingface_hub import constants, hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from PIL import Image

from preprocessing.slide_statistics import file_digest, write_json
from preprocessing.tile_encoders import Virchow2


REVISION = "71aa9ff4b94476f3d2629e865d3728b9c59241f7"
WEIGHT_SHA256 = "8d6cea947eb2418c3b0dff48cfb9b238e47744ab0dfca21b2b0637b140769b4b"
CONFIG_BLOB = "a865c8284d24278d62aa1a5ae014442afae33040"
FIXTURE_MANIFEST_SHA256 = (
    "95f73de55a899aa71c44da4bff6399e8dfd6b432e221b5bc4b037c00555e0042"
)


def verified_cache() -> None:
    if not constants.HF_HUB_OFFLINE:
        raise ValueError("Set HF_HUB_OFFLINE=1 before using the protected fixture")
    try:
        cached = {
            name: Path(
                hf_hub_download(
                    Virchow2.spec.model_id,
                    name,
                    revision=REVISION,
                    local_files_only=True,
                    token=False,
                )
            )
            for name in ("config.json", "model.safetensors")
        }
    except LocalEntryNotFoundError as exc:
        raise FileNotFoundError(
            f"Authorized Virchow2 config and weights must be cached at revision {REVISION}"
        ) from exc
    config = cached["config.json"].read_bytes()
    config_blob = hashlib.sha1(
        f"blob {len(config)}\0".encode() + config, usedforsecurity=False
    ).hexdigest()
    if config_blob != CONFIG_BLOB:
        raise ValueError("Virchow2 config differs from the publisher's pinned Git blob")
    if file_digest(cached["model.safetensors"]) != WEIGHT_SHA256:
        raise ValueError("Virchow2 weights differ from the publisher's pinned SHA-256")


def read_tiles(fixture: Path) -> tuple[list[str], list[np.ndarray]]:
    path = fixture / "manifest.json"
    if file_digest(path) != FIXTURE_MANIFEST_SHA256:
        raise ValueError("Fixture manifest changed")
    manifest = json.loads(path.read_bytes())
    images = []
    tile_ids = manifest["tile_ids"]
    for tile in tile_ids:
        name = f"{tile}.png"
        image_path = fixture / name
        if file_digest(image_path) != manifest["artifacts"][name]["sha256"]:
            raise ValueError(f"Fixture image changed: {name}")
        with Image.open(image_path) as image:
            if image.mode != "RGB" or image.size != (224, 224):
                raise ValueError(f"Expected native 224-by-224 RGB data for {name}")
            images.append(np.asarray(image))
    return tile_ids, images


def embed_images(images: list[np.ndarray], threads: int) -> np.ndarray:
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    import albumentations as A

    torch.set_num_threads(threads)
    normalizer = A.Normalize(mean=Virchow2.spec.mean, std=Virchow2.spec.std)
    model = Virchow2(revision=REVISION).to(device="cpu", dtype=torch.float32).eval()
    features = []
    with torch.inference_mode():
        for image in images:
            tensor = torch.from_numpy(normalizer(image=image)["image"])
            batch = tensor.permute(2, 0, 1).unsqueeze(0).contiguous()
            features.append(model(batch).numpy())
    values = np.concatenate(features)
    if (
        values.shape != (len(images), Virchow2.spec.feature_dim)
        or values.dtype != np.float32
        or not np.isfinite(values).all()
    ):
        raise ValueError("Unexpected Virchow2 embedding output")
    return values


def run(fixture: Path, output: Path, threads: int) -> None:
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    verified_cache()
    tile_ids, images = read_tiles(fixture)
    values = embed_images(images, threads)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".virchow2-fixture-", dir=output.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir(mode=0o700)
        candidate = result / "embeddings.npz"
        np.savez(candidate, tile_ids=np.asarray(tile_ids), embeddings=values)
        write_json(
            result / "manifest.json",
            {
                "model_id": Virchow2.spec.model_id,
                "model_revision": REVISION,
                "weight_sha256": WEIGHT_SHA256,
                "config_git_blob": CONFIG_BLOB,
                "fixture_manifest_sha256": FIXTURE_MANIFEST_SHA256,
                "normalization": Virchow2.spec.normalization,
                "device": "cpu",
                "precision": "float32",
                "batch_size": 1,
                "torch_threads": threads,
                "shape": list(values.shape),
                "embeddings_sha256": file_digest(candidate),
                "wall_seconds": time.monotonic() - started,
                "versions": {
                    name: importlib.metadata.version(name)
                    for name in ("timm", "torch", "albumentations", "safetensors")
                },
            },
        )
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    run(args.fixture, args.output, args.threads)


if __name__ == "__main__":
    main()
