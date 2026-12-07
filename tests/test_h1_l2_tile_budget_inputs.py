import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.ml import h1_l2_tile_budget_inputs as compact
from scripts.ml import pool_optimus_matched as e90
from scripts.ml import run_h1_l1_cap_ridge as l1
from scripts.ml import run_h1_l2_tile_budget as worker
from scripts.ml.pool_magnification_masks import Archive


class CompactTileBudgetTest(unittest.TestCase):
    def test_e90_native_reduction_equals_registered_l1_full_mean_bitwise(self):
        rng = np.random.default_rng(20261207)
        embeddings = rng.normal(size=(1537, 6)).astype(np.float32)
        indexes = rng.permutation(len(embeddings))
        table = pa.table(
            {
                "x": indexes * 224,
                "y": np.zeros(len(indexes), dtype=np.int32),
                "embedding": pa.FixedSizeListArray.from_arrays(embeddings.ravel(), 6),
            }
        )
        with TemporaryDirectory() as work, patch.object(l1, "WIDTH", 6):
            root = Path(work)
            bag = root / "fixture.parquet"
            pq.write_table(table, bag, row_group_size=313)
            archive = Archive(
                str(root),
                root,
                {"fixture": {"name": bag.name, "bytes": bag.stat().st_size}},
            )
            _, mean = e90.embedding_mean(archive, "fixture", 6, root)
            _, legacy, count = l1.bag_means(bag, "fixture")
            self.assertEqual(count, 1537)
            self.assertEqual(mean.dtype, np.dtype("<f4"))
            np.testing.assert_array_equal(mean.view("<u4"), legacy.view("<u4"))

    def test_projection_excludes_other_splits_and_preserves_canonical_order(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            m = root / "mapping.csv"
            m.write_text(
                "\ufeffpath,split,record_num,mammaprint_index\n/b.tiff,train,b,ignored\n/x.tiff,test,x,ignored\n/a.mrxs,train,a,ignored\n/y.mrxs,val,y,ignored\n"
            )
            sources = compact.training_paths(
                m,
                {"original_mapping_sha256": hashlib.sha256(m.read_bytes()).hexdigest()},
                {"a": {"record_num": "a"}, "b": {"record_num": "b"}},
                ["a", "b"],
            )
            self.assertEqual(sources, ["/a.mrxs", "/b.tiff"])
            raw_slides = root / "slides.parquet"
            pq.write_table(
                pa.table(
                    {
                        "id": ["B", "Y", "A", "X"],
                        "path": ["/b.tiff", "/y.mrxs", "/a.mrxs", "/x.tiff"],
                        "level": [2] * 4,
                        "stride_x": [112] * 4,
                        "stride_y": [112] * 4,
                        "tile_extent_x": [224] * 4,
                        "tile_extent_y": [224] * 4,
                    }
                ),
                raw_slides,
            )
            tiler_keys = compact.train_tiler_keys(raw_slides, sources)
            self.assertEqual(tiler_keys, ["A", "B"])
            raw_tiles = root / "tiles.parquet"
            pq.write_table(
                pa.table(
                    {
                        "slide_id": ["B", "Y", "A", "B", "X", "A"],
                        "x": [112, 0, 112, 0, 0, 0],
                        "y": [112, -3, 336, 112, -7, 112],
                    }
                ),
                raw_tiles,
                row_group_size=2,
            )
            bags = [
                compact.native_keys(np.array([[0, 112], [112, 336]])),
                compact.native_keys(np.array([[0, 112], [112, 112]])),
            ]
            hashes = np.asarray(
                [compact.coordinate_digest(b) for b in bags], dtype="S64"
            )
            counts = np.array([2, 2], dtype="<i8")
            offsets, actual = compact.project_tiles(
                raw_tiles, tiler_keys, counts, hashes
            )
            np.testing.assert_array_equal(offsets, [0, 2, 4])
            np.testing.assert_array_equal(actual, np.concatenate(bags))
            with self.assertRaisesRegex(ValueError, "per-bag coordinate digest"):
                compact.verify_coordinates(
                    offsets, np.concatenate(bags[::-1]), counts, hashes
                )

    def test_tiler_rejects_nontraining_alias_of_a_training_key(self):
        with TemporaryDirectory() as work:
            raw_slides = Path(work) / "slides.parquet"
            pq.write_table(
                pa.table(
                    {
                        "id": ["A", "A"],
                        "path": ["/a.mrxs", "/x.tiff"],
                        "level": [2, 2],
                        "stride_x": [112, 112],
                        "stride_y": [112, 112],
                        "tile_extent_x": [224, 224],
                        "tile_extent_y": [224, 224],
                    }
                ),
                raw_slides,
            )
            with self.assertRaisesRegex(ValueError, "shared outside its exact path"):
                compact.train_tiler_keys(raw_slides, ["/a.mrxs"])

    def test_all_shard_gate_precedes_archive_and_optional_input_reads(self):
        args = SimpleNamespace(
            mapping=Path("fixture-mapping"),
            roster=Path("fixture-roster"),
            l2_tissue=Path("fixture-tissue"),
            compact_inputs=Path("fixture-compact"),
        )
        roster = {"dummy": {"split": "train", "record_num": "1", "fold": 1}}
        with (
            patch.object(worker, "TRAIN_SLIDES", 1),
            patch.object(worker, "TRAIN_FAMILIES", 1),
            patch.object(worker, "load_reference_roster", return_value=roster),
            patch.object(
                worker, "file_digest", return_value=worker.FILES["data_mapping"][2]
            ),
            patch.object(worker, "training_targets", return_value=np.array([0.0])),
            patch.object(worker, "verify_shards", side_effect=ValueError("shard gate")),
            patch.object(worker.Archive, "open") as archive,
            patch.object(compact, "load_compact") as pooled,
            self.assertRaisesRegex(ValueError, "shard gate"),
        ):
            worker.run(args)
        archive.assert_not_called()
        pooled.assert_not_called()

    def test_duplicate_and_off_grid_coordinates_are_rejected(self):
        counts = np.array([2], dtype="<i8")
        offsets = np.array([0, 2], dtype="<i8")
        duplicate = compact.native_keys(np.array([[0, 0], [0, 0]]))
        with self.assertRaisesRegex(ValueError, "exact unique order"):
            compact.verify_coordinates(
                offsets, duplicate, counts, np.asarray(["0" * 64], dtype="S64")
            )
        off_grid = compact.native_keys(np.array([[0, 0], [113, 112]]))
        hashes = np.asarray([compact.coordinate_digest(off_grid)], dtype="S64")
        with self.assertRaisesRegex(ValueError, "112-pixel lattice"):
            compact.verify_coordinates(offsets, off_grid, counts, hashes)

    def test_l2_sorted_projection_preserves_legacy_cap_and_full_reductions(self):
        xy = np.array([[224, 112], [0, 0], [336, 336], [112, 224], [448, 448]])
        embedding = np.arange(20, dtype=np.float32).reshape(5, 4)
        tissue = pa.table(
            {
                "x": xy[:, 0],
                "y": xy[:, 1],
                "embedding": pa.FixedSizeListArray.from_arrays(embedding.ravel(), 4),
            }
        )
        by_position = np.array([3, 1, 2, 0])
        cm5 = pa.table({"x": xy[by_position, 0], "y": xy[by_position, 1]})
        ordered = xy[[1, 3, 0, 2]]
        with patch.object(worker, "WIDTH", 4), patch.object(worker, "MAX_TILES", 3):
            original = worker.l2_means(tissue, cm5, "fixture")
            compact_route = worker.l2_means_from_coordinates(tissue, ordered, "fixture")
        self.assertEqual(original[-1], compact_route[-1])
        for left, right in zip(original[:2], compact_route[:2], strict=True):
            np.testing.assert_array_equal(left.view("<u4"), right.view("<u4"))

    def test_read_only_witness_open_does_not_decode_other_members(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            packet = root / "membership.npz"
            value = np.array([None], dtype=object)
            keys = compact.native_keys(np.array([[0, 0], [112, 0]]))
            h = compact.coordinate_digest(keys)
            np.savez(
                packet,
                original_counts=np.array([2], dtype="<i8"),
                coordinate_sha256=np.asarray([h], dtype="S64"),
                retained_counts=value,
                packed=value,
                offsets=value,
            )
            packet.chmod(0o600)
            receipt = root / "manifest.json"
            receipt.write_text(
                json.dumps(
                    {
                        "lock_sha256": compact.E180_LOCK_SHA,
                        "scope": "train_only",
                        "training_bags": 1,
                        "original_training_rows": 2,
                        "canonical_slide_order_sha256": compact.canonical_sha(
                            ["fixture"]
                        ),
                        "coordinate_values_or_slide_ids_embedded": False,
                        "membership_bytes": packet.stat().st_size,
                        "membership_sha256": hashlib.sha256(
                            packet.read_bytes()
                        ).hexdigest(),
                    }
                )
            )
            receipt.chmod(0o600)
            lock = hashlib.sha256(receipt.read_bytes()).hexdigest()
            with (
                patch.object(compact, "TRAIN_L2_TILES", 2),
                patch.object(compact, "E180_MANIFEST_SHA", lock),
            ):
                counts, hashes = compact.e180_geometry(root, ["fixture"])
                np.testing.assert_array_equal(counts, [2])
                self.assertEqual(hashes[0].decode("ascii"), h)
