"""Synthetic tests for embedding-level MIL tile explainability."""

import unittest
from typing import cast

import torch
from torch import Tensor, nn

from ml.explainability.attribution import (
    explain_bag,
    forward_raw,
    integrated_gradients,
    leave_one_out,
    native_attention,
    singleton_sufficiency,
    validate_pipeline,
)
from ml.explainability.faithfulness import patch_flipping
from ml.models.aggregators.attention import AttentionMIL
from ml.models.aggregators.base import Aggregator
from ml.models.aggregators.max import MaxPool
from ml.models.aggregators.mean import MeanPool
from ml.models.heads.base import Head
from ml.models.heads.linear import LinearHead
from ml.models.heads.mlp import MLPHead


FEATURE_DIM = 4
OUTPUT_DIM = 2


def _aggregator(name: str, feature_dim: int = FEATURE_DIM) -> Aggregator[Tensor]:
    if name == "mean":
        return MeanPool(feature_dim)
    if name == "max":
        return MaxPool(feature_dim)
    if name == "attention":
        return AttentionMIL(feature_dim, attention_dim=3)
    raise AssertionError(f"Unknown test aggregator: {name}")


def _head(name: str, feature_dim: int = FEATURE_DIM) -> Head:
    if name == "linear":
        return LinearHead(feature_dim, out_dim=OUTPUT_DIM, dropout=0.0)
    if name == "mlp":
        return MLPHead(
            feature_dim,
            out_dim=OUTPUT_DIM,
            hidden_dim=5,
            dropout=0.0,
        )
    raise AssertionError(f"Unknown test head: {name}")


def _bag() -> Tensor:
    return torch.tensor(
        [
            [0.2, -1.0, 0.7, 2.0],
            [1.5, 0.3, -0.4, 0.1],
            [-0.2, 0.8, 1.1, -0.5],
            [0.9, -0.6, 0.2, 1.3],
            [0.0, 1.2, -0.7, 0.4],
        ],
        dtype=torch.float32,
    )


class AttributionTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(13)

    def test_leave_one_out_matches_brute_force_for_all_combinations(self) -> None:
        bag = _bag()
        for aggregator_name in ("mean", "max", "attention"):
            for head_name in ("linear", "mlp"):
                with self.subTest(aggregator=aggregator_name, head=head_name):
                    aggregator = _aggregator(aggregator_name)
                    head = _head(head_name)
                    result = leave_one_out(
                        aggregator,
                        head,
                        bag,
                        head_batch_size=2,
                    )
                    brute = torch.stack(
                        [
                            forward_raw(
                                aggregator,
                                head,
                                torch.cat((bag[:index], bag[index + 1 :])),
                            ).scores
                            for index in range(bag.shape[0])
                        ]
                    )
                    torch.testing.assert_close(
                        result.without_tile,
                        brute,
                        atol=2e-5,
                        rtol=2e-5,
                    )
                    torch.testing.assert_close(
                        result.delta,
                        result.full_output.unsqueeze(0) - brute,
                    )

    def test_max_leave_one_out_handles_tied_maxima(self) -> None:
        bag = torch.tensor(
            [
                [3.0, 1.0, 2.0, 0.0],
                [3.0, 2.0, 0.0, 4.0],
                [1.0, 5.0, 2.0, 3.0],
                [0.0, 4.0, 1.0, 2.0],
            ]
        )
        aggregator = MaxPool(FEATURE_DIM)
        head = _head("mlp")
        result = leave_one_out(aggregator, head, bag)
        brute = torch.stack(
            [
                forward_raw(
                    aggregator,
                    head,
                    torch.cat((bag[:index], bag[index + 1 :])),
                ).scores
                for index in range(bag.shape[0])
            ]
        )
        torch.testing.assert_close(result.without_tile, brute)

    def test_singletons_match_direct_one_tile_pipeline_for_all_combinations(
        self,
    ) -> None:
        bag = _bag()
        for aggregator_name in ("mean", "max", "attention"):
            for head_name in ("linear", "mlp"):
                with self.subTest(aggregator=aggregator_name, head=head_name):
                    aggregator = _aggregator(aggregator_name)
                    head = _head(head_name)
                    actual = singleton_sufficiency(
                        aggregator,
                        head,
                        bag,
                        head_batch_size=2,
                    )
                    expected = torch.stack(
                        [
                            forward_raw(aggregator, head, tile.unsqueeze(0)).scores
                            for tile in bag
                        ]
                    )
                    torch.testing.assert_close(actual, expected)

    def test_mean_linear_integrated_gradients_is_analytic(self) -> None:
        bag = _bag()
        baseline = torch.tensor([0.1, -0.2, 0.3, 0.4])
        aggregator = MeanPool(FEATURE_DIM)
        head = LinearHead(FEATURE_DIM, out_dim=OUTPUT_DIM, dropout=0.0)
        weights = torch.tensor([[0.5, -1.0, 0.25, 2.0], [-0.2, 0.3, 1.2, -0.7]])
        with torch.no_grad():
            head.linear.weight.copy_(weights)
            head.linear.bias.copy_(torch.tensor([0.7, -0.4]))

        result = integrated_gradients(
            aggregator,
            head,
            bag,
            baseline,
            steps=4,
        )
        expected = torch.einsum("nd,od->no", bag - baseline, weights) / len(bag)
        torch.testing.assert_close(result.attributions, expected)
        torch.testing.assert_close(
            result.attributions.sum(dim=0),
            result.full_output - result.baseline_output,
        )
        torch.testing.assert_close(
            result.completeness_residual,
            torch.zeros(OUTPUT_DIM),
            atol=2e-7,
            rtol=0,
        )

    def test_max_linear_integrated_gradients_is_exact_and_splits_ties(self) -> None:
        bag = torch.tensor(
            [
                [3.0, 1.0, 2.0, 0.0],
                [3.0, 2.0, 0.0, 4.0],
                [1.0, 5.0, 2.0, 3.0],
                [0.0, 4.0, 1.0, 2.0],
            ]
        )
        baseline = torch.tensor([0.5, -1.0, 0.25, 1.0])
        aggregator = MaxPool(FEATURE_DIM)
        head = LinearHead(FEATURE_DIM, out_dim=OUTPUT_DIM, dropout=0.0)
        weights = torch.tensor([[0.5, -1.0, 0.25, 2.0], [-0.2, 0.3, 1.2, -0.7]])
        with torch.no_grad():
            head.linear.weight.copy_(weights)
            head.linear.bias.copy_(torch.tensor([0.7, -0.4]))

        result = integrated_gradients(
            aggregator,
            head,
            bag,
            baseline,
            steps=1,
        )
        maximum = bag.amax(dim=0)
        is_maximum = bag == maximum.unsqueeze(0)
        winner_count = is_maximum.sum(dim=0)
        feature_attributions = (maximum - baseline).unsqueeze(1) * weights.transpose(
            0, 1
        )
        expected = is_maximum.float() @ (
            feature_attributions / winner_count.unsqueeze(1)
        )

        torch.testing.assert_close(result.attributions, expected)
        torch.testing.assert_close(
            result.attributions.sum(dim=0),
            result.full_output - result.baseline_output,
        )
        torch.testing.assert_close(
            result.completeness_residual,
            torch.zeros(OUTPUT_DIM),
            atol=5e-7,
            rtol=0,
        )

    def test_max_mlp_integrated_gradients_is_exact_across_relu_crossings(
        self,
    ) -> None:
        bag = _bag()
        baseline = torch.zeros(FEATURE_DIM)
        aggregator = MaxPool(FEATURE_DIM)
        head = MLPHead(
            FEATURE_DIM,
            out_dim=OUTPUT_DIM,
            hidden_dim=4,
            dropout=0.0,
        )
        linear_layers = [layer for layer in head.net if isinstance(layer, nn.Linear)]
        first, second = linear_layers
        with torch.no_grad():
            first.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [-1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
            )
            first.bias.copy_(torch.tensor([-0.75, 0.75, -1.0, 0.5]))
            second.weight.copy_(
                torch.tensor(
                    [
                        [0.5, -0.4, 0.8, 1.1],
                        [-0.7, 0.9, 0.3, -0.2],
                    ]
                )
            )
            second.bias.copy_(torch.tensor([0.2, -0.6]))

        one_step = integrated_gradients(
            aggregator,
            head,
            bag,
            baseline,
            steps=1,
        )
        many_steps = integrated_gradients(
            aggregator,
            head,
            bag,
            baseline,
            steps=256,
        )

        torch.testing.assert_close(one_step.attributions, many_steps.attributions)
        torch.testing.assert_close(
            one_step.attributions.sum(dim=0),
            one_step.full_output - one_step.baseline_output,
            atol=5e-7,
            rtol=0,
        )
        torch.testing.assert_close(
            one_step.completeness_residual,
            torch.zeros(OUTPUT_DIM),
            atol=5e-7,
            rtol=0,
        )
        self.assertTrue(bool((one_step.relative_completeness_error < 1e-5).all()))

    def test_integrated_gradients_is_finite_and_deterministic(self) -> None:
        bag = _bag()
        baseline = torch.zeros(FEATURE_DIM)
        for aggregator_name in ("mean", "max", "attention"):
            for head_name in ("linear", "mlp"):
                with self.subTest(aggregator=aggregator_name, head=head_name):
                    aggregator = _aggregator(aggregator_name)
                    head = _head(head_name)
                    aggregator.train()
                    head.train()
                    first = integrated_gradients(
                        aggregator,
                        head,
                        bag,
                        baseline,
                        steps=8,
                    )
                    second = integrated_gradients(
                        aggregator,
                        head,
                        bag,
                        baseline,
                        steps=8,
                    )
                    self.assertTrue(bool(torch.isfinite(first.attributions).all()))
                    self.assertEqual(first.attributions.shape, (len(bag), OUTPUT_DIM))
                    torch.testing.assert_close(
                        first.attributions,
                        second.attributions,
                    )
                    self.assertTrue(aggregator.training)
                    self.assertTrue(head.training)

    def test_native_attention_is_diagnostic_only_for_attention_pooling(self) -> None:
        bag = _bag()
        head = _head("linear")
        attention_aggregator = AttentionMIL(FEATURE_DIM, attention_dim=3)
        actual = native_attention(attention_aggregator, head, bag)
        expected = attention_aggregator(bag)[1]
        self.assertIsNotNone(actual)
        assert actual is not None
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.sum(), torch.tensor(1.0))
        self.assertIsNone(native_attention(MeanPool(FEATURE_DIM), head, bag))

    def test_complete_explanation_and_single_tile_edge_case(self) -> None:
        bag = _bag()
        result = explain_bag(
            AttentionMIL(FEATURE_DIM, attention_dim=3),
            _head("mlp"),
            bag,
            torch.zeros(FEATURE_DIM),
            ig_steps=4,
            head_batch_size=2,
        )
        self.assertEqual(result.full_output.shape, (OUTPUT_DIM,))
        self.assertEqual(result.leave_one_out.shape, (len(bag), OUTPUT_DIM))
        self.assertEqual(result.singleton.shape, (len(bag), OUTPUT_DIM))
        self.assertEqual(result.integrated_gradients.shape, (len(bag), OUTPUT_DIM))
        assert result.attention is not None
        self.assertEqual(result.attention.shape, (len(bag),))

        one_tile = leave_one_out(MeanPool(FEATURE_DIM), _head("linear"), bag[:1])
        self.assertTrue(bool(torch.isnan(one_tile.without_tile).all()))
        self.assertTrue(bool(torch.isnan(one_tile.delta).all()))

    def test_validation_rejects_unsupported_and_invalid_inputs(self) -> None:
        with self.assertRaisesRegex(TypeError, "MeanPool"):
            validate_pipeline(
                cast("Aggregator[Tensor]", nn.Identity()), _head("linear")
            )
        with self.assertRaisesRegex(ValueError, "empty bag"):
            validate_pipeline(
                MeanPool(FEATURE_DIM),
                _head("linear"),
                torch.empty(0, FEATURE_DIM),
            )


class PatchFlippingTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(29)

    def test_curves_match_brute_force_for_each_aggregator(self) -> None:
        bag = _bag()
        baseline = torch.zeros(FEATURE_DIM)
        tile_scores = torch.tensor(
            [
                [5.0, -2.0],
                [4.0, 0.0],
                [3.0, 4.0],
                [2.0, 1.0],
                [1.0, 3.0],
            ]
        )
        percentages = (0, 25, 50, 75, 100)
        counts = [len(bag) * percentage // 100 for percentage in percentages]

        for aggregator_name in ("mean", "max", "attention"):
            with self.subTest(aggregator=aggregator_name):
                aggregator = _aggregator(aggregator_name)
                head = _head("mlp")
                result = patch_flipping(
                    aggregator,
                    head,
                    bag,
                    tile_scores,
                    baseline,
                    percentage_step=25,
                    random_repeats=2,
                    head_batch_size=2,
                    generator=torch.Generator().manual_seed(7),
                )

                for output_index in range(OUTPUT_DIM):
                    order = torch.argsort(
                        tile_scores[:, output_index], descending=True, stable=True
                    )
                    expected = []
                    for count in counts:
                        remaining = (
                            baseline.unsqueeze(0)
                            if count == len(bag)
                            else bag.index_select(0, order[count:])
                        )
                        expected.append(
                            forward_raw(aggregator, head, remaining).scores[
                                output_index
                            ]
                        )
                    torch.testing.assert_close(
                        result.descending[output_index],
                        torch.stack(expected),
                        atol=2e-5,
                        rtol=2e-5,
                    )

                self.assertEqual(result.random.shape, (2, OUTPUT_DIM, 5))
                torch.testing.assert_close(
                    result.srg,
                    result.ascending_auc - result.descending_auc,
                )

    def test_oracle_ranking_has_positive_symmetric_relevance_gain(self) -> None:
        bag = torch.tensor([[8.0], [4.0], [2.0], [1.0]])
        aggregator = MeanPool(1)
        head = LinearHead(1, out_dim=1, dropout=0.0)
        with torch.no_grad():
            head.linear.weight.fill_(1.0)
            head.linear.bias.zero_()

        result = patch_flipping(
            aggregator,
            head,
            bag,
            tile_scores=bag.clone(),
            baseline=torch.zeros(1),
            percentage_step=25,
            random_repeats=1,
            generator=torch.Generator().manual_seed(3),
        )
        self.assertGreater(result.srg.item(), 0.0)
        self.assertGreater(result.ascending_auc.item(), result.descending_auc.item())

    def test_one_percent_attention_flipping_reuses_gated_logits(self) -> None:
        bag = torch.randn(100, FEATURE_DIM)
        aggregator = AttentionMIL(FEATURE_DIM, attention_dim=3)
        head = _head("linear")
        calls = 0

        def count_gate_calls(
            _module: nn.Module,
            _inputs: tuple[Tensor, ...],
            _output: Tensor,
        ) -> None:
            nonlocal calls
            calls += 1

        handle = aggregator.attention_v.register_forward_hook(count_gate_calls)
        try:
            result = patch_flipping(
                aggregator,
                head,
                bag,
                tile_scores=torch.randn(100, OUTPUT_DIM),
                baseline=torch.zeros(FEATURE_DIM),
                percentage_step=1,
                random_repeats=1,
            )
        finally:
            handle.remove()

        self.assertEqual(result.fractions.shape, (101,))
        # One precomputation plus the exact full-bag and baseline-bag endpoints.
        self.assertEqual(calls, 3)


if __name__ == "__main__":
    unittest.main()
