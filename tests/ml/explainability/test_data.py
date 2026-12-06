"""Tests for embedding data and task metadata helpers."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ml.explainability.data import (
    EmbeddingSlide,
    _validate_frame,
    label_values,
    streaming_mean_embedding,
    target_names,
)


if TYPE_CHECKING:
    from ml.data.datasets.single_scale import SingleScaleDataset


class TargetNamesTest(unittest.TestCase):
    def test_all_supported_modes(self) -> None:
        self.assertEqual(target_names("type", 1), ["luminal_a_logit"])
        self.assertEqual(target_names("index", 1), ["mammaprint_index"])
        self.assertEqual(
            target_names("both", 2),
            ["luminal_a_logit", "mammaprint_index"],
        )

    def test_output_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires 2 outputs"):
            target_names("both", 1)

    def test_label_values_flattens_tensor(self) -> None:
        self.assertEqual(label_values(torch.tensor([1.0, -0.25])), [1.0, -0.25])

    def test_invalid_coordinates_are_rejected_before_integer_cast(self) -> None:
        for invalid_x in (-1, 0.5, np.inf):
            with self.subTest(invalid_x=invalid_x):
                frame = pd.DataFrame(
                    {
                        "x": [invalid_x],
                        "y": [0],
                        "embedding": [np.zeros(2, dtype=np.float32)],
                    }
                )
                with self.assertRaisesRegex(ValueError, "tile coordinates"):
                    _validate_frame(frame, Path("slide.parquet"))

    def test_baseline_mean_skips_a_corrupt_slide(self) -> None:
        dataset = SimpleNamespace(slides=pd.DataFrame({"name": ["valid", "corrupt"]}))
        valid = EmbeddingSlide(
            slide_id="valid",
            embeddings=torch.tensor([[1.0, 3.0], [3.0, 5.0]]),
            x=np.array([0, 1]),
            y=np.array([0, 1]),
            label=torch.tensor([1.0]),
            slide_path=Path("valid.svs"),
            level=3,
        )
        with patch(
            "ml.explainability.data.read_embedding_slide",
            side_effect=[valid, ValueError("broken parquet")],
        ):
            mean, tile_count, failures = streaming_mean_embedding(
                cast("SingleScaleDataset", dataset),
                expected_feature_dim=2,
            )
        torch.testing.assert_close(mean, torch.tensor([2.0, 4.0]))
        self.assertEqual(tile_count, 2)
        self.assertEqual(failures[0]["slide_id"], "corrupt")


if __name__ == "__main__":
    unittest.main()
