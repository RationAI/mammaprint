import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ml.data.datasets import single_scale
from ml.data.datasets.single_scale import SingleScaleDataset, spatial_tile_indices


class TileSamplingTest(unittest.TestCase):
    def test_spatial_quota_covers_sparse_disjoint_regions(self):
        sizes = (100, 10, 5)
        coordinates = np.concatenate(
            [
                np.column_stack((np.arange(size) + x, np.full(size, y)))
                for size, x, y in zip(sizes, [0, 1000, 1000], [0, 0, 2000], strict=True)
            ]
        )
        groups = np.repeat(np.arange(len(sizes)), sizes)

        draw = spatial_tile_indices(coordinates, 24, np.random.default_rng(42))
        repeat = spatial_tile_indices(coordinates, 24, np.random.default_rng(42))
        other_seed = spatial_tile_indices(coordinates, 24, np.random.default_rng(43))

        np.testing.assert_array_equal(draw, repeat)
        np.testing.assert_array_equal(np.bincount(groups[draw]), (15, 5, 4))
        self.assertEqual(len(np.unique(draw)), 24)
        self.assertFalse(np.array_equal(np.sort(draw), np.sort(other_seed)))

    def test_spatial_sampling_respects_tiny_budget_and_degenerate_bags(self):
        coordinates = np.repeat(
            np.array([(x, y) for x in range(4) for y in range(4)]), 2, axis=0
        )
        sampled = spatial_tile_indices(coordinates, 3, np.random.default_rng(1))
        self.assertEqual(len(np.unique(coordinates[sampled], axis=0)), 3)

        small = spatial_tile_indices(coordinates[:2], 4, np.random.default_rng(1))
        np.testing.assert_array_equal(small, (0, 1))

        uniform = np.random.default_rng(1).choice(32, size=6, replace=False)
        duplicate_locations = np.zeros((32, 2))
        sampled = spatial_tile_indices(duplicate_locations, 6, np.random.default_rng(1))
        np.testing.assert_array_equal(sampled, uniform)
        with self.assertRaisesRegex(ValueError, "finite"):
            spatial_tile_indices([(0, 0), (1, np.nan)], 1, np.random.default_rng(1))

    def test_dataset_reads_spatial_coordinates_only_for_capped_training_bags(self):
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            mapping = root / "mapping.csv"
            mapping.write_text(
                "path,mammaprint_index\n/large.svs,0.2\n/small.svs,-0.4\n"
            )
            coords = np.array([(row * 100, 0) for row in range(16)])
            pd.DataFrame(
                {
                    "embedding": [[i] for i in range(len(coords))],
                    "x": coords[:, 0],
                    "y": coords[:, 1],
                }
            ).to_parquet(root / "large.parquet")
            pd.DataFrame({"embedding": [[50]]}).to_parquet(root / "small.parquet")
            levels = {
                2: {"uris": dict.fromkeys(("train", "val", "test"), root.as_uri())}
            }

            def dataset(split, **sampling):
                return SingleScaleDataset(
                    split,
                    levels,
                    mapping,
                    "index",
                    train_tile_cap=4,
                    tile_seed=7,
                    **sampling,
                )

            with patch.object(
                single_scale,
                "_embedding_coordinates",
                wraps=single_scale._embedding_coordinates,
            ) as read_coordinates:
                uniform = dataset("train")
                expected = np.random.default_rng(7).choice(16, 4, replace=False)
                np.testing.assert_array_equal(uniform[0][0].flatten(), expected)

                spatial = dataset("train", tile_sampling="spatial")
                torch.testing.assert_close(spatial[1][0], torch.tensor([[50.0]]))
                for split in ("val", "test"):
                    evaluation = dataset(split, tile_sampling="spatial")
                    torch.testing.assert_close(
                        evaluation[0][0].flatten(), torch.arange(16).float()
                    )
                read_coordinates.assert_not_called()

                draw = spatial[0][0].flatten().to(torch.int64).numpy()
                read_coordinates.assert_called_once_with(root / "large.parquet")
                np.testing.assert_array_equal(np.sort(draw // 4), np.arange(4))

            state = spatial.tile_sampler_state()
            next_draw = spatial[0][0]
            restored = dataset("train", tile_sampling="spatial")
            restored.restore_tile_sampler(state)
            torch.testing.assert_close(restored[0][0], next_draw)

    def test_unknown_sampling_mode_fails_early(self):
        with self.assertRaisesRegex(ValueError, "tile_sampling"):
            SingleScaleDataset(
                "train", {2: {}}, "unused.csv", tile_sampling="random-spatial"
            )
