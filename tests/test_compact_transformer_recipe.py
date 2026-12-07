import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from ml.models.aggregators import AttentionMIL, CompactTransformerMIL, MeanPool


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ARMS = {
    "mean": ("ml/aggregator=mean",),
    "gated": ("ml/aggregator=abmil_attention",),
    "query": ("ml.aggregator.contextualize=false",),
    "contextual": ("ml.aggregator.contextualize=true",),
}


def _compose(arm):
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        return compose(
            config_name="ml",
            overrides=[
                "+experiment=ml/train_mil_embeddings_compact_transformer_regression",
                "seed=7",
                *ARMS[arm],
            ],
        )


class CompactTransformerRecipeTest(unittest.TestCase):
    def test_all_arms_compose_with_the_matched_validation_only_recipe(self):
        expected_aggregators = {
            "mean": MeanPool,
            "gated": AttentionMIL,
            "query": CompactTransformerMIL,
            "contextual": CompactTransformerMIL,
        }
        expected_settings = None
        scores = torch.tensor([0.0, -0.5, 0.1, 0.4])
        targets = torch.tensor([-0.3, -0.6, 0.0, 0.4])
        for arm in ARMS:
            with self.subTest(arm=arm):
                config = _compose(arm)
                self.assertFalse(config.test_after_fit)
                self.assertTrue(config.initialize_index_head)
                self.assertEqual(config.datamodule.batch_size, 1)
                self.assertEqual(config.datamodule.eval_batch_size, 1)
                self.assertEqual(config.datamodule.train.train_tile_cap, 1024)
                self.assertEqual(config.trainer.accumulate_grad_batches, 4)
                self.assertEqual(config.trainer.max_epochs, 30)
                self.assertEqual(config.trainer.callbacks.early_stopping.patience, 8)
                self.assertEqual(
                    config.trainer.callbacks.early_stopping.monitor, "valid/mae"
                )
                self.assertEqual(
                    config.trainer.callbacks.model_checkpoint.monitor, "valid/mae"
                )
                self.assertEqual(
                    config.dataset.levels["2"].name, "l2_cancer_mask_5_embed"
                )

                model_settings = OmegaConf.to_container(config.ml, resolve=True)
                model_settings.pop("aggregator")
                matched = (
                    model_settings,
                    OmegaConf.to_container(config.trainer, resolve=True),
                    OmegaConf.to_container(config.datamodule, resolve=True),
                )
                if expected_settings is None:
                    expected_settings = matched
                self.assertEqual(matched, expected_settings)

                model = instantiate(config.ml)
                optimizer = model.configure_optimizers()["optimizer"]
                self.assertIsInstance(optimizer, torch.optim.AdamW)
                self.assertEqual(optimizer.param_groups[0]["lr"], 1.5e-4)
                self.assertIsInstance(model.aggregator, expected_aggregators[arm])
                if isinstance(model.aggregator, CompactTransformerMIL):
                    block = model.aggregator.context_block
                    self.assertEqual(
                        isinstance(block, torch.nn.Identity), arm == "query"
                    )

                for score, target in zip(scores, targets, strict=True):
                    model.valid_metrics.update(
                        score.reshape(1, 1), target.reshape(1, 1)
                    )
                metrics = model.valid_metrics.compute()
                self.assertEqual(metrics["valid/strong_high_risk_misses"].item(), 1)
                self.assertAlmostEqual(
                    metrics["valid/prediction_sd"].item(),
                    scores.std(correction=0).item(),
                )
                expected_r2 = (
                    1
                    - (targets - scores).square().sum()
                    / (targets - targets.mean()).square().sum()
                )
                torch.testing.assert_close(metrics["valid/r2"], expected_r2)

    def test_train_tile_samples_match_across_arms_and_validation_uses_all_tiles(self):
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            train, val = root / "train", root / "val"
            train.mkdir()
            val.mkdir()
            mapping = root / "data_mapping.csv"
            mapping.write_text(
                "path,split,mammaprint_index\n"
                "/a.svs,train,-0.5\n"
                "/b.svs,train,0.2\n"
                "/c.svs,train,0.6\n"
                "/d.svs,val,-0.4\n"
            )
            frame = pd.DataFrame({"embedding": [[float(i)] for i in range(8)]})
            for name in ("a", "b", "c"):
                frame.to_parquet(train / f"{name}.parquet")
            frame.to_parquet(val / "d.parquet")

            expected_samples = None
            for arm in ARMS:
                with self.subTest(arm=arm):
                    config = _compose(arm)
                    config.dataset.data_mapping = str(mapping)
                    config.dataset.levels["2"].uris.train = train.as_uri()
                    config.dataset.levels["2"].uris.val = val.as_uri()
                    config.datamodule.train.train_tile_cap = 4
                    datamodule = instantiate(config.datamodule, _recursive_=False)
                    datamodule.setup("fit")
                    samples = [
                        (metadata["slide_id"], tiles.flatten().tolist())
                        for batch in datamodule.train_dataloader()
                        for tiles, _, metadata in batch
                    ]
                    self.assertEqual(
                        sorted(name for name, _ in samples), ["a", "b", "c"]
                    )
                    self.assertTrue(all(len(tiles) == 4 for _, tiles in samples))
                    if expected_samples is None:
                        expected_samples = samples
                    self.assertEqual(samples, expected_samples)
                    held = next(iter(datamodule.val_dataloader()))[0][0]
                    torch.testing.assert_close(held.flatten(), torch.arange(8).float())
