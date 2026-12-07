"""Check the exact generated targets used by the E519 production-entry pilot."""

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.ml.run_e519_lightning_parity import (
    fixture_sources,
    stage,
    synthetic_target,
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


if __name__ == "__main__":
    unittest.main()
