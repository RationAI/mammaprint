import unittest
from unittest.mock import patch

import torch
from torch import nn

from ml.models.aggregators import CompactTransformerMIL
from ml.models.encoders import TileProjector
from ml.models.heads import LinearHead
from ml.models.module import MammaprintModule


class CompactTransformerMILTest(unittest.TestCase):
    def test_slide_vector_is_invariant_and_attention_follows_tile_order(self):
        torch.manual_seed(7)
        bag = torch.randn(19, 16)
        order = torch.randperm(len(bag))
        for contextualize in (False, True):
            with self.subTest(contextualize=contextualize), torch.no_grad():
                model = CompactTransformerMIL(16, contextualize=contextualize).eval()
                slide, weights = model(bag)
                permuted_slide, permuted_weights = model(bag[order])
                assert weights is not None and permuted_weights is not None
                self.assertEqual(slide.shape, (model.out_dim,))
                self.assertEqual(weights.shape, (len(bag),))
                torch.testing.assert_close(slide, permuted_slide)
                torch.testing.assert_close(weights[order], permuted_weights)
                torch.testing.assert_close(weights.sum(), torch.tensor(1.0))
                self.assertTrue(torch.all(weights >= 0))

    def test_long_bag_cross_attention_uses_fixed_number_of_queries(self):
        model = CompactTransformerMIL(16, contextualize=True).eval()
        bag = torch.randn(10_766, 16)
        with (
            patch.object(
                model.cross_attention, "forward", wraps=model.cross_attention.forward
            ) as cross,
            patch.object(
                model.context_block, "forward", wraps=model.context_block.forward
            ) as context,
            torch.no_grad(),
        ):
            slide, weights = model(bag)

        cross.assert_called_once()
        context.assert_called_once()
        query, key, value = cross.call_args.args
        self.assertEqual(query.shape, (1, 8, 16))
        self.assertEqual(key.shape, (1, len(bag), 16))
        self.assertEqual(value.shape, key.shape)
        self.assertEqual(context.call_args.args[0].shape, query.shape)
        assert weights is not None
        self.assertEqual(weights.shape, (len(bag),))
        self.assertTrue(torch.isfinite(slide).all())

    def test_train_and_validation_steps_work_with_variable_length_bags(self):
        torch.manual_seed(19)
        batch = [
            (torch.randn(1, 32), torch.tensor([-0.25]), {"slide_id": "one-tile"}),
            (torch.randn(21, 32), torch.tensor([0.3]), {"slide_id": "more-tiles"}),
        ]
        for contextualize in (False, True):
            with self.subTest(contextualize=contextualize):
                aggregator = CompactTransformerMIL(16, contextualize=contextualize)
                projector = TileProjector(32, 16, 0)
                model = MammaprintModule(
                    encoder=projector,
                    aggregator=aggregator,
                    head=LinearHead(16, dropout=0),
                    loss=nn.MSELoss(),
                )
                with patch.object(model, "log"), patch.object(model, "log_dict"):
                    _, weights = model(batch[0][0])
                    self.assertIsNone(weights)
                    loss = model.training_step(batch, 0)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    model.eval()
                    with torch.no_grad():
                        self.assertTrue(torch.isfinite(model.validation_step(batch, 0)))
                        output = model.predict_step(batch, 0)

                self.assertEqual(output["predictions"].shape, (2, 1))
                self.assertEqual([len(x) for x in output["attentions"]], [1, 21])
                parameters = (
                    projector.projection.weight,
                    aggregator.queries,
                    aggregator.cross_attention.in_proj_weight,
                )
                if contextualize:
                    parameters += (aggregator.context_block.linear1.weight,)
                for parameter in parameters:
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0)


if __name__ == "__main__":
    unittest.main()
