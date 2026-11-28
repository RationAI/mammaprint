import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import albumentations as A
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

import ml.data.datasets as dataset_module
from preprocessing.embeddings import _pin_output, embed_dataset
from preprocessing.tile_encoders import encoder_spec


def test_output_refuses_unidentified_files_and_changed_encoder(tmp_path):
    identity = {"model_id": "bioptimus/H-optimus-0", "encoder_revision": "a" * 40}
    _pin_output(tmp_path, identity)
    _pin_output(tmp_path, identity)
    with pytest.raises(ValueError, match="settings differ"):
        _pin_output(tmp_path, identity | {"model_id": "bioptimus/H-optimus-1"})
    with pytest.raises(ValueError, match="settings differ"):
        _pin_output(tmp_path, identity | {"encoder_revision": "b" * 40})
    other = tmp_path / "old"
    other.mkdir()
    (other / "slide.parquet").touch()
    with pytest.raises(ValueError, match="no encoder metadata"):
        _pin_output(other, identity)


@pytest.mark.parametrize("version", [0, 1])
def test_legacy_embedding_preserves_coordinates_and_optimus_normalization(
    tmp_path, version
):
    class Encoder(torch.nn.Module):
        spec = encoder_spec(f"h_optimus_{version}")
        embed_dim = 1536
        revision = "a" * 40

        def forward(self, images):
            return images[:, 0, 0, 0, None].expand(-1, 1536)

    class Tiles(torch.utils.data.Dataset):
        slide_path = Path("sample.scan.svs")

        def __init__(self, transforms):
            self.transforms = transforms

        def __len__(self):
            return 3

        def __getitem__(self, index):
            raw = np.full((224, 224, 3), index * 50, dtype=np.uint8)
            image = self.transforms(image=raw)["image"]
            return torch.from_numpy(image.transpose(2, 0, 1)), {
                "x": index * 112,
                "y": 7,
            }

    def dataset(*, uris, transforms):
        assert uris == ["immutable-tiling-uri"]
        assert isinstance(transforms[0], A.Normalize)
        return SimpleNamespace(generate_datasets=lambda: [Tiles(transforms)])

    config = OmegaConf.create(
        {
            "output_dir": str(tmp_path / "out"),
            "dataset": {"path": "immutable-tiling-uri"},
            "tile_encoder": {},
            "dataloader": {
                "batch_size": 2,
                "num_workers": 0,
                "persistent_workers": True,
            },
        }
    )
    logger = Mock()
    with (
        patch.dict(dataset_module.__dict__, {"SlideDataset": dataset}),
        patch(
            "preprocessing.embeddings.hydra.utils.instantiate", return_value=Encoder()
        ),
    ):
        embed_dataset(config, logger)
    frame = pd.read_parquet(tmp_path / "out" / "sample.scan.parquet")
    assert frame.x.tolist() == [0, 112, 224]
    assert frame.y.tolist() == [7, 7, 7]
    vectors = np.stack(frame.embedding)
    assert vectors.shape == (3, 1536)
    np.testing.assert_allclose(
        vectors[:, 0],
        (np.arange(3) * 50 / 255 - Encoder.spec.mean[0]) / Encoder.spec.std[0],
        rtol=1e-6,
    )
    metadata = json.loads((tmp_path / "out" / "metadata" / "encoder.json").read_text())
    assert metadata["encoder"] == f"h_optimus_{version}"
    assert metadata["feature_dim"] == 1536
