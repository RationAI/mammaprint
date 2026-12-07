"""Check the exact generated targets used by the E519 production-entry pilot."""

import csv
import tempfile
import unittest
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from scripts.ml.run_e519_lightning_parity import (
    fixture_sources,
    scheduler_state,
    stage,
    synthetic_target,
    verify_monitors,
)


class E519TargetsTest(unittest.TestCase):
    def test_full_scope_grids_are_centered_and_alternate_sign(self):
        for count in (32, 96):
            targets = [synthetic_target(rank, count) for rank in range(count)]
            self.assertEqual(
                sorted(targets),
                [(2 * rank + 1 - count) / count for rank in range(count)],
            )
            self.assertEqual(
                [target > 0 for target in targets], [True, False] * (count // 2)
            )

    def test_staged_csv_contains_only_generated_targets_and_aliases(self):
        selected = {"train": ["one", "two", "three", "four"], "val": ["five", "six"]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            fixture_sources(sources, selected)

            def source_for(split, view, slide):
                return sources / f"{split}-{view}" / f"{slide}.parquet"

            _, mapping, report = stage(selected, source_for, root, fixture=True)
            with mapping.open(newline="") as stream:
                rows = list(csv.reader(stream))
        self.assertEqual(report["bags"], 10)
        self.assertEqual(
            rows,
            [
                ["path", "split", "mammaprint_index"],
                ["train-000.parquet", "train", "0.25"],
                ["train-001.parquet", "train", "-0.25"],
                ["train-002.parquet", "train", "0.75"],
                ["train-003.parquet", "train", "-0.75"],
                ["val-000.parquet", "val", "0.5"],
                ["val-001.parquet", "val", "-0.5"],
            ],
        )


class E519MonitorTest(unittest.TestCase):
    def test_subthreshold_gain_moves_only_the_raw_minimum(self):
        configs = Path(__file__).resolve().parents[1] / "configs/ml"
        ml_config = {
            "optimizer": OmegaConf.load(configs / "optimizer/adam.yaml"),
            "lr_scheduler": OmegaConf.load(
                configs / "lr_scheduler/reduce_lr_on_plateau.yaml"
            ),
        }
        optimizer = instantiate(ml_config["optimizer"])(
            [torch.zeros((), requires_grad=True)]
        )
        scheduler = instantiate(ml_config["lr_scheduler"]["scheduler"])(optimizer)
        losses = [0.25, 0.24999]
        for loss in losses:
            scheduler.step(loss)
        state = scheduler_state(scheduler.state_dict())
        early_stopping = {"best_score": 0.24999, "wait_count": 0, "stopped_epoch": 0}
        self.assertEqual(state["best"], 0.25)
        self.assertEqual(state["num_bad_epochs"], 1)
        self.assertEqual(verify_monitors(losses, state, early_stopping, ml_config), 1)
        with self.assertRaisesRegex(ValueError, "Plateau scheduler state differs"):
            verify_monitors(
                losses, {**state, "best": 0.24999}, early_stopping, ml_config
            )


if __name__ == "__main__":
    unittest.main()
