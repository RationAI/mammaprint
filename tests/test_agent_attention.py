import unittest
from unittest.mock import patch

import torch

from ml.models.aggregators import AgentAttentionMIL


class AgentAttentionMILTest(unittest.TestCase):
    def test_regression_backward_through_gather_and_broadcast(self):
        torch.manual_seed(19)
        model = AgentAttentionMIL(16, dropout=0)
        bag = torch.randn(29, 16, requires_grad=True)
        slide, attention = model(bag)

        self.assertEqual(slide.shape, (model.out_dim,))
        self.assertIsNone(attention)
        prediction = slide @ torch.randn(model.out_dim)
        (prediction - 0.25).square().backward()
        for tensor in (
            bag,
            model.agents,
            model.gather.in_proj_weight,
            model.broadcast.in_proj_weight,
        ):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(torch.count_nonzero(tensor.grad).item(), 0)

    def test_slide_invariance_and_linear_attention_shapes(self):
        torch.manual_seed(7)
        model = AgentAttentionMIL(16, num_agents=8).eval()
        bag = torch.randn(1_079, 16)
        order = torch.randperm(len(bag))
        with (
            torch.no_grad(),
            patch.object(model.gather, "forward", wraps=model.gather.forward) as gather,
            patch.object(
                model.broadcast, "forward", wraps=model.broadcast.forward
            ) as broadcast,
        ):
            slide, weights = model(bag)
            permuted_slide, permuted_weights = model(bag[order])

        assert weights is not None and permuted_weights is not None
        self.assertEqual(weights.shape, (len(bag),))
        self.assertTrue(torch.isfinite(slide).all())
        torch.testing.assert_close(slide, permuted_slide)
        torch.testing.assert_close(weights[order], permuted_weights)
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))
        self.assertEqual(
            [x.shape[1] for x in gather.call_args.args], [8, len(bag), len(bag)]
        )
        self.assertEqual(
            [x.shape[1] for x in broadcast.call_args.args], [len(bag), 8, 8]
        )
        self.assertFalse(broadcast.call_args.kwargs["need_weights"])

    def test_rejects_empty_bag(self):
        model = AgentAttentionMIL(16)
        with self.assertRaisesRegex(ValueError, "nonempty tile bag"):
            model(torch.empty(0, 16))
