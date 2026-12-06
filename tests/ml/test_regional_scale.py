import tempfile
import unittest
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from ml.data.datasets.regional_scale import RegionalScaleDataset


class RegionalScaleDatasetTest(unittest.TestCase):
    def test_shuffle_preserves_tiles_and_occupied_slots_in_parquet_bags(self) -> None:
        frame = pd.DataFrame(
            {
                "x": [224, 112, 0, 0, 112, 336],
                "y": [0, 0, 112, 0, 112, 112],
                "embedding": [
                    [60, 61],
                    [20, 21],
                    [30, 31],
                    [10, 11],
                    [40, 41],
                    [50, 51],
                ],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tile_path = root / "example.parquet"
            frame.to_parquet(tile_path, index=False)
            labels = root / "labels.csv"
            pd.DataFrame({"path": ["example.tiff"], "mammaprint_index": [0.25]}).to_csv(
                labels, index=False
            )
            options: dict[str, Any] = {
                "levels": {
                    2: {
                        "stride": 112,
                        "mpp": 0.97,
                        "tile_extent": 224,
                        "uris": {"val": str(root)},
                    }
                },
                "split": "val",
                "data_mapping": labels,
                "label_mode": "index",
                "shuffle_seed": 2,
            }
            neighbors = RegionalScaleDataset(region_mode="neighbors", **options)
            shuffled = RegionalScaleDataset(region_mode="shuffled", **options)
            real_bag, real_label, real_meta = neighbors[0]
            shuffled_bag, shuffled_label, shuffled_meta = shuffled[0]
            for mode, packed in (("neighbors", real_bag), ("shuffled", shuffled_bag)):
                bare = RegionalScaleDataset(
                    region_mode=mode, include_presence_flags=False, **options
                )
                torch.testing.assert_close(bare[0][0], packed[:, :8])
            frame.iloc[::-1].to_parquet(tile_path, index=False)
            torch.testing.assert_close(shuffled_bag, shuffled[0][0])
            frame.loc[0, ["x", "y"]] = [0, 0]
            frame.to_parquet(tile_path, index=False)
            with self.assertRaisesRegex(ValueError, "Duplicate tile coordinates"):
                neighbors[0]

        torch.testing.assert_close(real_label, shuffled_label)
        self.assertEqual(real_meta, shuffled_meta)
        torch.testing.assert_close(
            real_bag,
            torch.tensor(
                [
                    [10, 11, 20, 21, 30, 31, 40, 41, 1, 1, 1, 1],
                    [60, 61, 0, 0, 0, 0, 50, 51, 1, 0, 0, 1],
                ],
                dtype=torch.float32,
            ),
        )
        self.assertFalse(torch.equal(real_bag, shuffled_bag))
        torch.testing.assert_close(real_bag[:, 8:], shuffled_bag[:, 8:])
        present = real_bag[:, 8:].bool()
        real_tiles = real_bag[:, :8].reshape(-1, 4, 2)
        shuffled_tiles = shuffled_bag[:, :8].reshape(-1, 4, 2)
        self.assertEqual(
            sorted(real_tiles[present].tolist()),
            sorted(shuffled_tiles[present].tolist()),
        )
        self.assertEqual(shuffled_tiles[~present].count_nonzero().item(), 0)
