import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from hydra import compose, initialize_config_dir

from preprocessing.tile_encoders import (
    HOptimus,
    Midnight,
    ProvGigaPath,
    Virchow2,
    create_encoder,
    encoder_spec,
)


@pytest.mark.parametrize("version", [0, 1])
def test_optimus_uses_pinned_weights_and_official_features(version):
    class Backbone(torch.nn.Module):
        def forward(self, images):
            return torch.ones(images.shape[0], 1536)

    revision = "a" * 40
    with patch("timm.create_model", return_value=Backbone()) as load:
        encoder = create_encoder(f"h_optimus_{version}", revision=revision)
    load.assert_called_once_with(
        f"hf-hub:bioptimus/H-optimus-{version}@{revision}",
        pretrained=True,
        init_values=1e-5,
        dynamic_img_size=False,
    )
    images = torch.zeros(2, 3, 224, 224, requires_grad=True)
    features = encoder(images)
    assert features.shape == (2, 1536)
    assert not features.requires_grad
    assert not encoder.module.training
    assert encoder.spec.mean == (0.707223, 0.578729, 0.703617)
    assert encoder.spec.std == (0.211883, 0.230117, 0.177517)
    with pytest.raises(ValueError, match="224"):
        encoder(torch.zeros(2, 3, 112, 112))
    with (
        patch.object(encoder.module, "forward", return_value=torch.zeros(2, 2560)),
        pytest.raises(ValueError, match="feature shape"),
    ):
        encoder(images)


def test_virchow2_still_excludes_register_tokens():
    class Backbone(torch.nn.Module):
        def forward(self, images):
            tokens = torch.full((images.shape[0], 261, 1280), 2.0)
            tokens[:, 0] = 1
            tokens[:, 1:5] = 100
            return tokens

    with patch("timm.create_model", return_value=Backbone()):
        encoder = Virchow2()
    result = encoder(torch.zeros(1, 3, 224, 224))
    assert result.shape == (1, 2560)
    torch.testing.assert_close(result[:, :1280], torch.ones(1, 1280))
    torch.testing.assert_close(result[:, 1280:], torch.full((1, 1280), 2.0))


def test_unknown_encoder_is_rejected_before_loading_weights():
    with pytest.raises(ValueError, match="Unknown tile encoder"):
        encoder_spec("other")
    with pytest.raises(ValueError, match="version"):
        HOptimus(version=2)
    for revision in (None, "main", "../other"):
        with pytest.raises(ValueError, match="commit SHA"):
            HOptimus(revision=revision)


@pytest.mark.parametrize("version", [0, 1])
def test_hydra_selects_optimus_and_separate_output(version):
    repo = Path(__file__).resolve().parents[2]
    with initialize_config_dir(config_dir=str(repo / "configs"), version_base=None):
        config = compose(
            config_name="preprocessing",
            overrides=[
                "+preprocessing=embeddings",
                "+experiment=preprocessing/embeddings/cancer_mask/l1",
                f"preprocessing/tile_encoder=h_optimus_{version}",
                f"tile_encoder.revision={'a' * 40}",
            ],
        )
    assert config.tile_encoder._target_ == "preprocessing.tile_encoders.HOptimus"
    assert config.tile_encoder.version == version
    assert config.tile_encoder.revision == "a" * 40
    assert config.output_dir.endswith(f"/h_optimus_{version}/{'a' * 40}")
    assert config.dataset.path == config.dataset.levels["1"].raw_uris.all


class _FakeDinov2(torch.nn.Module):
    def forward(self, images):
        tokens = torch.full((images.shape[0], 257, 1536), 2.0)
        tokens[:, 0] = 1
        return SimpleNamespace(last_hidden_state=tokens)


@pytest.mark.parametrize(
    ("name", "model_id"),
    [
        ("midnight_12k", "kaiko-ai/midnight"),
        ("midnight_12k_spectra", "medarc/Midnight-12k-SPECTRA"),
    ],
)
def test_midnight_uses_pinned_weights_and_cls_plus_mean_patch(name, model_id):
    revision = "a" * 40
    loader = MagicMock(return_value=_FakeDinov2())
    transformers = SimpleNamespace(AutoModel=SimpleNamespace(from_pretrained=loader))
    with patch.dict(sys.modules, {"transformers": transformers}):
        encoder = create_encoder(name, revision=revision)
    loader.assert_called_once_with(model_id, revision=revision)
    assert not encoder.module.training
    assert encoder.revision == revision
    assert encoder.spec.model_id == model_id
    assert encoder.spec.feature_dim == encoder.embed_dim == 3072
    assert encoder.spec.mean == encoder.spec.std == (0.5, 0.5, 0.5)
    images = torch.zeros(2, 3, 224, 224, requires_grad=True)
    features = encoder(images)
    assert features.shape == (2, 3072)
    assert not features.requires_grad
    torch.testing.assert_close(features[:, :1536], torch.ones(2, 1536))
    torch.testing.assert_close(features[:, 1536:], torch.full((2, 1536), 2.0))
    with pytest.raises(ValueError, match="224"):
        encoder(torch.zeros(2, 3, 112, 112))
    with (
        patch.object(
            encoder.module,
            "forward",
            return_value=SimpleNamespace(last_hidden_state=torch.zeros(2, 261, 1536)),
        ),
        pytest.raises(ValueError, match="token shape"),
    ):
        encoder(images)


def test_midnight_requires_a_pinned_revision_before_loading_weights():
    loader = MagicMock()
    transformers = SimpleNamespace(AutoModel=SimpleNamespace(from_pretrained=loader))
    with patch.dict(sys.modules, {"transformers": transformers}):
        for revision in (None, "main", "../other"):
            with pytest.raises(ValueError, match="commit SHA"):
                Midnight(revision=revision)
        with pytest.raises(ValueError, match="Midnight name"):
            Midnight("other", revision="a" * 40)
    loader.assert_not_called()


def test_prov_gigapath_uses_pinned_weights_imagenet_norm_and_224_direct():
    class Backbone(torch.nn.Module):
        def forward(self, images):
            return torch.full((images.shape[0], 1536), 3.0)

    revision = "64f9e26c15019f2d4f6d9113c6822f88bb16b01b"
    with patch("timm.create_model", return_value=Backbone()) as load:
        encoder = create_encoder("prov_gigapath", revision=revision)
    load.assert_called_once_with(
        f"hf-hub:prov-gigapath/prov-gigapath@{revision}",
        pretrained=True,
    )
    assert isinstance(encoder, ProvGigaPath)
    assert not encoder.module.training
    assert encoder.embed_dim == encoder.spec.feature_dim == 1536
    assert encoder.spec.mean == (0.485, 0.456, 0.406)
    assert encoder.spec.std == (0.229, 0.224, 0.225)
    assert encoder.spec.normalization == "imagenet-rgb-fp32-v1"
    images = torch.zeros(2, 3, 224, 224, requires_grad=True)
    features = encoder(images)
    assert features.shape == (2, 1536)
    assert not features.requires_grad
    with pytest.raises(ValueError, match="224"):
        encoder(torch.zeros(2, 3, 256, 256))
    with (
        patch.object(encoder.module, "forward", return_value=torch.zeros(2, 768)),
        pytest.raises(ValueError, match="feature shape"),
    ):
        encoder(images)
    for bad_rev in (None, "main", "../other"):
        with pytest.raises(ValueError, match="commit SHA"):
            ProvGigaPath(revision=bad_rev)


def test_hydra_selects_prov_gigapath_and_separate_output():
    repo = Path(__file__).resolve().parents[2]
    revision = "64f9e26c15019f2d4f6d9113c6822f88bb16b01b"
    with initialize_config_dir(config_dir=str(repo / "configs"), version_base=None):
        config = compose(
            config_name="preprocessing",
            overrides=[
                "+preprocessing=embeddings",
                "+experiment=preprocessing/embeddings/cancer_mask/l1",
                "preprocessing/tile_encoder=prov_gigapath",
                f"tile_encoder.revision={revision}",
            ],
        )
    assert config.tile_encoder._target_ == "preprocessing.tile_encoders.ProvGigaPath"
    assert config.tile_encoder.revision == revision
    assert config.output_dir.endswith(f"/prov_gigapath/{revision}")
