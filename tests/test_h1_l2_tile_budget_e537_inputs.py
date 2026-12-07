import json
import unittest
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.ml import h1_l2_tile_budget_e537_inputs as e537
from scripts.ml import h1_l2_tile_budget_inputs as e180


class E537ScorerTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.mapping = self.root / "mapping.csv"
        self.mapping.write_text(
            "path,split,record_num,mammaprint_index\n"
            "/actual/b.tiff,train,B,forbidden\n"
            "/actual/x.tiff,val,X,forbidden\n"
            "/actual/a.mrxs,train,A,forbidden\n"
        )
        self.roster = {stem: {"record_num": stem.upper()} for stem in ("a", "b")}
        self.ids = ["a", "b"]
        self.lock = {
            "original_mapping_sha256": self.digest(self.mapping),
            "original_roster_sha256": "synthetic roster witness",
            "canonical_training_order_sha256": e180.canonical_sha(self.ids),
        }
        self.config = {
            role: self.root / f"{role}.parquet"
            for role in ("tiler_slides", "tiler_tiles")
        }
        self.raw_tiles = {
            "slide_id": ["B", "A", "X", "B", "A", "B"],
            "x": [224, 112, -5, 0, 0, 0],
            "y": [448, 0, -5, 112, 224, 0],
        }
        pq.write_table(
            pa.table(
                {
                    "id": ["B", "X", "A"],
                    "path": ["/actual/b.tiff", "/actual/x.tiff", "/actual/a.mrxs"],
                    "level": [2] * 3,
                    "stride_x": [112] * 3,
                    "stride_y": [112] * 3,
                    "tile_extent_x": [224] * 3,
                    "tile_extent_y": [224] * 3,
                }
            ),
            self.config["tiler_slides"],
        )
        self.write_tiles()
        self.offsets = np.asarray([0, 2, 5], dtype="<i8")
        self.keys = e180.native_keys(
            np.array([[0, 224], [112, 0], [0, 0], [0, 112], [224, 448]])
        ).astype("<u8")
        self.receipt = self.root / "receipt.json"

    @staticmethod
    def digest(file):
        return sha256(file.read_bytes()).hexdigest()

    def write_tiles(self):
        pq.write_table(
            pa.table(self.raw_tiles), self.config["tiler_tiles"], row_group_size=2
        )

    def verify(self, *, change=None):
        proof = {
            "experiment": "E537",
            "scope": "original_training_cm5_archive_coordinates_vs_original_tiler",
            "status": "verified",
            "training_bags": 2,
            "exact_sorted_coordinate_digest_matches": 2,
            "training_coordinates": 5,
            "canonical_training_order_sha256": self.lock[
                "canonical_training_order_sha256"
            ],
            "archive_inventory_sha256": e537.SOURCES["cm5"]["inventory_sha256"],
            "input_hashes": {
                "roster": self.lock["original_roster_sha256"],
                **{
                    role: self.digest(self.config[f"tiler_{role}"])
                    for role in ("slides", "tiles")
                },
            },
            "assay_values_decoded": False,
            "embedding_values_decoded": False,
            "coordinate_packet_persisted": False,
            "canonical_offsets_sha256": sha256(memoryview(self.offsets)).hexdigest(),
            "canonical_native_keys_sha256": sha256(memoryview(self.keys)).hexdigest(),
        }
        if change:
            change(proof)
        self.receipt.write_text(json.dumps(proof))
        with ExitStack() as context:
            patches = (
                (e180, "TRAIN_SLIDES", 2),
                (e180, "TRAIN_L2_TILES", 5),
                (e180, "TILER_SLIDES_SHA", proof["input_hashes"]["slides"]),
                (e180, "TILER_TILES_SHA", proof["input_hashes"]["tiles"]),
                (e537, "E537_AGGREGATE", self.receipt),
                (e537, "E537_AGGREGATE_SHA", self.digest(self.receipt)),
                (
                    e537,
                    "TILER_BYTES",
                    {
                        k: self.config[f"tiler_{k}"].stat().st_size
                        for k in ("slides", "tiles")
                    },
                ),
            )
            for module, attribute, value in patches:
                context.enter_context(patch.object(module, attribute, value))
            return e537.load_geometry(
                self.config, self.mapping, self.lock, self.roster, self.ids
            )

    def test_exact_mapping_and_projection_match_legacy_order_and_bytes(self):
        offsets, keys, receipt = self.verify()
        train_paths = e180.training_paths(
            self.mapping, self.lock, self.roster, self.ids
        )
        tiler_ids = e180.train_tiler_keys(self.config["tiler_slides"], train_paths)
        hashes = np.asarray(
            [
                e180.coordinate_digest(self.keys[lo:hi])
                for lo, hi in zip(self.offsets[:-1], self.offsets[1:], strict=True)
            ],
            dtype="S64",
        )
        legacy_offsets, legacy_keys = e180.project_tiles(
            self.config["tiler_tiles"], tiler_ids, np.diff(self.offsets), hashes
        )
        self.assertEqual(offsets.dtype.str, "<i8")
        self.assertEqual(keys.dtype.str, "<u8")
        self.assertEqual(offsets.tobytes(), self.offsets.tobytes())
        self.assertEqual(keys.tobytes(), self.keys.tobytes())
        self.assertEqual(offsets.tobytes(), legacy_offsets.tobytes())
        self.assertEqual(keys.tobytes(), legacy_keys.tobytes())
        self.assertEqual(
            receipt["e537_canonical_native_keys_sha256"],
            sha256(memoryview(keys)).hexdigest(),
        )

    def test_same_stem_with_wrong_full_path_is_rejected(self):
        self.mapping.write_text(
            self.mapping.read_text().replace("/actual/a.mrxs", "/wrong/a.mrxs")
        )
        self.lock["original_mapping_sha256"] = self.digest(self.mapping)
        with self.assertRaisesRegex(ValueError, "exact training paths"):
            self.verify()

    def test_shifted_tile_count_and_same_count_key_changes_are_independent_failures(
        self,
    ):
        self.raw_tiles["slide_id"][4] = "B"
        self.write_tiles()
        with self.assertRaisesRegex(ValueError, "coordinate offsets differ"):
            self.verify()
        self.raw_tiles["slide_id"][4] = "A"
        self.raw_tiles["y"][4] = 336
        self.write_tiles()
        with self.assertRaisesRegex(ValueError, "coordinate native_keys differ"):
            self.verify()

    def test_duplicate_and_absolute_lattice_checks_are_independent_of_hashes(self):
        self.raw_tiles["x"][4], self.raw_tiles["y"][4] = 112, 0
        self.write_tiles()
        with self.assertRaisesRegex(ValueError, "not unique"):
            self.verify()
        self.raw_tiles["x"][1], self.raw_tiles["x"][4] = 113, 1
        self.write_tiles()
        with self.assertRaisesRegex(ValueError, "112-pixel lattice"):
            self.verify()

    def test_receipt_must_be_verified_and_sealed_before_projection(self):
        with self.assertRaisesRegex(ValueError, "E537 geometry provenance"):
            self.verify(change=lambda receipt: receipt.update(status="blocked"))
        with (
            patch.object(e537, "E537_AGGREGATE", self.receipt),
            self.assertRaisesRegex(ValueError, "Sealed L2 input differs"),
        ):
            e537.verify_receipt(self.lock, self.ids)

    def test_either_complete_config_is_required_for_compact_dispatch(self):
        config = self.root / "config.json"
        config.write_text(
            json.dumps({key: str(self.root / key) for key in e180.COMPACT_FIELDS})
        )
        with patch.object(e180, "load_compact", return_value="legacy") as legacy:
            self.assertEqual(
                e537.load_compact(
                    config, self.mapping, self.roster, self.ids, None, None, None
                ),
                "legacy",
            )
            legacy.assert_called_once_with(
                config, self.roster, self.ids, None, None, None
            )
            config.write_text(
                json.dumps(
                    {
                        key: str(self.root / key)
                        for key in e537.E537_FIELDS | {"e180_membership"}
                    }
                )
            )
            with self.assertRaisesRegex(
                ValueError, "exact optional local source document"
            ):
                e537.load_compact(
                    config, self.mapping, self.roster, self.ids, None, None, None
                )
            legacy.assert_called_once()

    def test_complete_e537_config_reuses_exact_h1_l1_matrix_and_score_witnesses(self):
        config_path = self.root / "compact.json"
        paths = {key: self.root / key for key in e537.E537_FIELDS} | self.config
        config_path.write_text(
            json.dumps({key: str(path) for key, path in paths.items()})
        )
        paths["e90_pool"].write_bytes(b"fixture pool")
        paths["e90_manifest"].write_text(
            json.dumps(
                {
                    "inventory": [
                        {
                            "encoder": "h_optimus_1",
                            "scope": "train",
                            "inventory_sha256": e180.TRAIN_INVENTORY_SHA256,
                            "uri": e180.TRAIN_ARCHIVE,
                        }
                    ],
                    "tiles_by_split": {"train": e180.TRAIN_TILES},
                }
            )
        )
        self.lock.update(
            e90_cm5_manifest_sha256=self.digest(paths["e90_manifest"]),
            e90_cm5_pool_sha256=self.digest(paths["e90_pool"]),
        )
        features = np.array([[0, 3], [2, 1]], dtype="<f4")
        receipt = {
            "scope": "train_only",
            "source_lock_sha256": e180.binder.LOCK_SHA,
            "canonical_training_order_sha256": self.lock[
                "canonical_training_order_sha256"
            ],
            "arrays": {
                "l1_optimus_1": {
                    "sha256": e180.binder.array_digest(features),
                    "shape": list(features.shape),
                    "dtype": features.dtype.str,
                }
            },
        }
        paths["e492_training_receipt"].write_text(json.dumps(receipt))
        folds, families, scores = (
            np.array([3, 5]),
            np.array(["a", "b"]),
            np.array([0.3, -0.5]),
        )
        with (
            patch.object(e180.binder, "load_lock", return_value=self.lock),
            patch.object(
                e537,
                "load_geometry",
                return_value=(self.offsets, self.keys, {"e537": "verified"}),
            ) as geometry,
            patch.object(
                e180, "training_pool", return_value=features.astype(np.float64)
            ) as pool,
            patch.object(e180, "witness_scores", return_value=scores) as witness,
            patch.object(
                e180, "E492_RECEIPT_SHA", self.digest(paths["e492_training_receipt"])
            ),
            patch.object(e180, "load_compact") as legacy,
        ):
            actual, checked_scores, offsets, keys, proof = e537.load_compact(
                config_path,
                self.mapping,
                self.roster,
                self.ids,
                families,
                folds,
                scores,
            )
        geometry.assert_called_once_with(
            paths, self.mapping, self.lock, self.roster, self.ids
        )
        pool.assert_called_once()
        witness.assert_called_once()
        legacy.assert_not_called()
        self.assertEqual(actual.tobytes(), features.tobytes())
        self.assertIs(checked_scores, scores)
        self.assertIs(offsets, self.offsets)
        self.assertIs(keys, self.keys)
        self.assertEqual(proof["e537"], "verified")


if __name__ == "__main__":
    unittest.main()
