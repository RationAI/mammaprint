"""Tests for the single-scale embedding dataset."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ml.data.datasets.single_scale import SingleScaleDataset


if TYPE_CHECKING:
    from collections.abc import Mapping

    from ml.typing import LevelSpec


class SingleScaleDatasetTest(unittest.TestCase):
    def test_empty_embedding_bags_are_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            embeddings_dir = Path(tmp_dir)
            pd.DataFrame(
                {
                    "x": [0, 1],
                    "y": [2, 3],
                    "embedding": [
                        np.array([1.0, 2.0], dtype=np.float32),
                        np.array([3.0, 4.0], dtype=np.float32),
                    ],
                }
            ).to_parquet(embeddings_dir / "valid.parquet", index=False)
            pd.DataFrame(
                {
                    "x": pd.Series(dtype="int32"),
                    "y": pd.Series(dtype="int32"),
                    "embedding": pd.Series(dtype="object"),
                }
            ).to_parquet(embeddings_dir / "empty.parquet", index=False)

            slides = pd.DataFrame(
                {
                    "name": ["valid", "empty"],
                    "type_label": [1, 0],
                }
            )
            levels: Mapping[str | int, LevelSpec] = {
                3: {
                    "mpp": 1.94,
                    "tile_extent": 224,
                    "uris": {"train": "unused"},
                }
            }
            with (
                patch(
                    "ml.data.datasets.single_scale.download_level_sources",
                    return_value={3: embeddings_dir},
                ),
                patch(
                    "ml.data.datasets.single_scale.load_labeled_slides",
                    return_value=slides,
                ),
                self.assertLogs("ml.data.datasets.single_scale", level="WARNING") as logs,
            ):
                dataset = SingleScaleDataset(
                    split="train",
                    levels=levels,
                    data_mapping="unused.csv",
                )

            self.assertEqual(dataset.empty_slides, ("empty",))
            self.assertEqual(dataset.slides["name"].tolist(), ["valid"])
            self.assertIn("empty embedding bags", logs.output[0])
            self.assertIn("empty", logs.output[0])

            bag, label, metadata = dataset[0]
            torch.testing.assert_close(
                bag,
                torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            )
            torch.testing.assert_close(label, torch.tensor([1.0]))
            self.assertEqual(metadata["slide_id"], "valid")


if __name__ == "__main__":
    unittest.main()
