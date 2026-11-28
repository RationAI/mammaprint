import json
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import albumentations as A
import hydra
import pandas as pd
import torch
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from torch.utils.data import DataLoader
from tqdm import tqdm

from preprocessing.resolution_embeddings import lock, write_json
from preprocessing.tile_encoders import HOptimus as HOptimus
from preprocessing.tile_encoders import Virchow2 as Virchow2


__all__ = ["HOptimus", "Virchow2", "embed_dataset", "save_embeddings"]


def _pin_output(dest: Path, identity: dict[str, Any]) -> None:
    """Refuse to skip existing files whose encoder or input cannot be verified."""
    with lock(dest / ".settings.lock", blocking=True):
        settings = dest / "metadata" / "encoder.json"
        if settings.exists():
            if json.loads(settings.read_text()) != identity:
                raise ValueError(
                    f"Embedding settings differ in {dest}; use a new output_dir"
                )
        else:
            if any(dest.glob("*.parquet")):
                raise ValueError(
                    f"Existing embeddings in {dest} have no encoder metadata; use a new output_dir"
                )
            write_json(settings, identity)


def save_embeddings(
    slide_tiles_embeddings: torch.Tensor,
    slide_tiles_x: torch.Tensor,
    slide_tiles_y: torch.Tensor,
    embeddings_path: Path,
) -> None:
    """Save the slide embeddings to the specified path.

    Args:
        slide_tiles_embeddings: The embeddings to save.
        slide_tiles_x: The x-coordinates of the tiles.
        slide_tiles_y: The y-coordinates of the tiles.
        embeddings_path: The path to save the embeddings to.
    """
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(
        {
            "x": slide_tiles_x.numpy(),
            "y": slide_tiles_y.numpy(),
            "embedding": [emb.numpy() for emb in slide_tiles_embeddings],
        }
    )

    temporary = embeddings_path.with_name(f".{embeddings_path.name}.{uuid4().hex}")
    try:
        df.to_parquet(temporary, index=False, engine="pyarrow")
        temporary.replace(embeddings_path)
    finally:
        temporary.unlink(missing_ok=True)


def embed_dataset(config: DictConfig, logger: MLFlowLogger) -> None:
    from ml.data.datasets import SlideDataset

    dest = Path(config.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tile_encoder: Virchow2 | HOptimus = hydra.utils.instantiate(config.tile_encoder)
    tile_encoder = tile_encoder.to(device)
    spec = tile_encoder.spec
    identity = {
        "encoder": spec.name,
        "model_id": spec.model_id,
        "encoder_revision": tile_encoder.revision,
        "feature_dim": spec.feature_dim,
        "normalization": spec.normalization,
        "dataset": str(config.dataset.path),
        "precision": "fp32",
    }
    _pin_output(dest, identity)

    dataset = SlideDataset(
        uris=[config.dataset.path],
        transforms=A.Compose([A.Normalize(mean=spec.mean, std=spec.std)]),
    )
    failures = []

    # Process each slide's tiles separately so embeddings can be saved per-slide
    for tile_dataset in tqdm(dataset.generate_datasets(), desc="Slides"):
        slide_name = tile_dataset.slide_path.stem
        embeddings_path = dest / f"{slide_name}.parquet"

        if embeddings_path.exists():
            print(f"Embeddings for slide {slide_name} already exist, skipping...")
            continue

        try:
            dataloader = DataLoader(
                tile_dataset,
                batch_size=config.dataloader.batch_size,
                num_workers=config.dataloader.num_workers,
                persistent_workers=config.dataloader.persistent_workers
                and config.dataloader.num_workers > 0,
            )

            slide_tiles_embeddings = torch.zeros(
                (len(tile_dataset), tile_encoder.embed_dim), dtype=torch.float32
            )
            slide_tiles_x = torch.zeros((len(tile_dataset),), dtype=torch.int32)
            slide_tiles_y = torch.zeros((len(tile_dataset),), dtype=torch.int32)

            for i, (x, metadata) in enumerate(dataloader):
                x = x.to(device)
                embeddings = cast("torch.Tensor", tile_encoder(x))
                if embeddings.shape != (x.shape[0], spec.feature_dim):
                    raise ValueError(
                        f"Unexpected encoder feature shape {tuple(embeddings.shape)}"
                    )

                start = i * config.dataloader.batch_size
                end = start + embeddings.size(0)

                slide_tiles_embeddings[start:end] = embeddings.to("cpu")
                slide_tiles_x[start:end] = metadata["x"].to("cpu")
                slide_tiles_y[start:end] = metadata["y"].to("cpu")

            if not torch.isfinite(slide_tiles_embeddings).all():
                raise ValueError(f"Nonfinite embeddings for {slide_name}")
            save_embeddings(
                slide_tiles_embeddings,
                slide_tiles_x,
                slide_tiles_y,
                embeddings_path,
            )

        except Exception as e:
            failures.append(slide_name)
            print(f"Error processing slide {slide_name}: {e}")

    logger.log_artifacts(str(dest / "metadata"), artifact_path="metadata")
    logger.log_artifacts(str(dest), artifact_path="embeddings")
    if failures:
        raise RuntimeError(f"Failed to embed {len(failures)} slide(s): {failures}")


@with_cli_args(["+preprocessing=embeddings"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    embed_dataset(config, logger)


if __name__ == "__main__":
    main()
