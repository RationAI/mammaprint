import pytest
import torch

from ml.models.aggregators.spatial_transformer import SpatialTransformerMIL
from ml.models.aggregators.transformer import TransformerMIL


FEATURE_DIM = 16


def make_model(spatial, layers, dropout, cls_query_only):
    options = {
        "feature_dim": FEATURE_DIM,
        "num_heads": 4,
        "num_layers": layers,
        "dropout": dropout,
        "final_cls_query_only": cls_query_only,
    }
    if spatial:
        return SpatialTransformerMIL(tile_extent=224, mpp=1.94, **options)
    return TransformerMIL(**options)


def ragged_bags(spatial, dtype):
    generator = torch.Generator().manual_seed(17)
    coords = torch.tensor(
        [
            [224, 336],
            [448, 336],
            [112, 672],
            [336, 448],
            [560, 112],
            [112, 896],
            [0, 0],
        ],
        dtype=dtype,
    )
    bags = []
    for tiles in (1, 3, 7):
        features = torch.randn(tiles, FEATURE_DIM, dtype=dtype, generator=generator)
        bags.append(
            torch.cat((features, coords[:tiles]), dim=-1) if spatial else features
        )
    return bags


def evaluate(model, bags):
    inputs = [bag.clone().requires_grad_() for bag in bags]
    outputs = [model(bag) for bag in inputs]
    loss = sum(
        slide.square().mean()
        + (attention * torch.arange(len(attention), dtype=attention.dtype)).mean()
        for slide, attention in outputs
    )
    gradients = torch.autograd.grad(loss, (*inputs, *model.parameters()))
    return outputs, gradients


@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_final_cls_query_matches_full_attention(spatial, layers, training, dtype):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        dropout = 0.0 if training else 0.1
        baseline = make_model(spatial, layers, dropout, False).to(dtype).train(training)
        candidate = make_model(spatial, layers, dropout, True).to(dtype).train(training)
    candidate.load_state_dict(baseline.state_dict(), strict=True)
    assert tuple(dict(candidate.named_parameters())) == tuple(
        dict(baseline.named_parameters())
    )

    transformer = candidate.transformer if spatial else candidate
    final_lengths = []
    earlier_lengths = []

    def observe_final(_module, inputs):
        final_lengths.append(tuple(value.shape[-2] for value in inputs[:3]))

    def observe_earlier(_module, inputs):
        earlier_lengths.append(inputs[0].shape[-2])

    transformer.final_attn.register_forward_pre_hook(observe_final)
    if transformer.blocks is not None:
        transformer.blocks.register_forward_pre_hook(observe_earlier)

    bags = ragged_bags(spatial, dtype)
    expected, expected_grads = evaluate(baseline, bags)
    measured, measured_grads = evaluate(candidate, bags)

    assert final_lengths == [(1, 2, 2), (1, 4, 4), (1, 8, 8)]
    assert earlier_lengths == ([2, 4, 8] if layers == 2 else [])
    tolerance = (
        {"atol": 1e-11, "rtol": 1e-9}
        if dtype == torch.float64
        else {
            "atol": 3e-6,
            "rtol": 1e-4,
        }
    )
    for (measured_slide, measured_attention), (
        expected_slide,
        expected_attention,
    ), bag in zip(measured, expected, bags, strict=True):
        assert measured_slide.shape == (FEATURE_DIM,)
        assert measured_attention.shape == (len(bag),)
        torch.testing.assert_close(measured_slide, expected_slide, **tolerance)
        torch.testing.assert_close(measured_attention, expected_attention, **tolerance)
        torch.testing.assert_close(
            measured_attention.sum(), torch.ones((), dtype=dtype)
        )
    for measured_gradient, expected_gradient in zip(
        measured_grads, expected_grads, strict=True
    ):
        torch.testing.assert_close(measured_gradient, expected_gradient, **tolerance)
    if not training:
        with torch.no_grad():
            for bag in bags:
                torch.testing.assert_close(candidate(bag), baseline(bag), **tolerance)


@pytest.mark.parametrize("spatial", [False, True])
def test_final_cls_query_preserves_active_dropout(spatial):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        model = make_model(spatial, 2, 0.1, True).train()
        transformer = model.transformer if spatial else model
        assert transformer.final_attn.dropout == 0.1
        assert transformer.final_attn_dropout.p == 0.1
        assert transformer.final_ff[2].p == 0.1
        assert transformer.final_ff_dropout.p == 0.1

        bags = ragged_bags(spatial, torch.float32)
        outputs, gradients = evaluate(model, bags)
        repeated, _ = evaluate(model, bags)
    assert all(torch.isfinite(value).all() for output in outputs for value in output)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(
        not torch.equal(first[0], second[0])
        for first, second in zip(outputs, repeated, strict=True)
    )
