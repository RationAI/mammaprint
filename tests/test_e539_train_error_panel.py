import json
import stat
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.ml import run_e539_train_error_panel as selector


class SelectionTest(unittest.TestCase):
    def test_strong_boundary_and_exact_fold_format_count_gap_checks(self):
        families = np.array(["a", "b", "c", "d", "e", "f", "g", "a"])
        folds = np.array([1, 1, 1, 2, 1, 1, 1, 1])
        target = np.array([-0.38, -0.30, -0.299, -0.38, -0.38, -0.461, -0.38, -0.35])
        scores = np.array([0.0, -0.01, -0.01, -0.01, -0.01, -0.01, -0.01, -0.01])
        formats = np.array(
            ["mrxs", "mrxs", "mrxs", "mrxs", "tiff", "mrxs", "mrxs", "mrxs"]
        )
        counts = np.array([100, 125, 100, 100, 100, 100, 126, 100])
        pairs = selector.candidates(
            False, families, folds, target, scores, formats, counts
        )
        self.assertEqual(
            pairs,
            [
                selector.Pair(
                    0, 1, frozenset(("a", "b")), Fraction(5, 4), Decimal("0.08")
                )
            ],
        )

    def test_joint_objective_never_reuses_a_family_and_breaks_ties_by_seed_hash(self):
        def pair(a, b, left, right, ratio, gap):
            return selector.Pair(
                a, b, frozenset((left, right)), Fraction(ratio), Decimal(gap)
            )

        negative = [
            pair(1, 2, "a", "x", "1", ".01"),
            pair(3, 4, "b", "c", "1.1", ".01"),
        ]
        positive = [
            pair(5, 6, "x", "y", "1", ".01"),
            pair(7, 8, "d", "e", "1.2", ".001"),
        ]
        self.assertEqual(selector.choose_panel(negative, positive), (3, 4, 5, 6))
        self.assertIsNone(selector.choose_panel(negative[:1], positive[:1]))
        positive = [
            pair(9, 10, "f", "g", "1", ".02"),
            pair(11, 12, "h", "i", "1", ".01"),
            positive[0],
        ]
        self.assertEqual(
            selector.choose_panel(negative[1:], positive[:2]), (3, 4, 11, 12)
        )
        choices = [(3, 4, 11, 12), (3, 4, 5, 6)]
        expected = min(
            choices,
            key=lambda ordinals: sha256(
                ":".join((selector.SEED, *(str(i) for i in ordinals))).encode()
            ).hexdigest(),
        )
        self.assertEqual(selector.choose_panel(negative[1:], positive), expected)
        self.assertEqual(selector.choose_panel(negative[1:], positive[::-1]), expected)

    def test_scope_and_private_ledger_have_separate_outputs(self):
        with TemporaryDirectory() as work:
            root = Path(work).resolve()
            ids = np.array(["protected-a", "protected-b", "protected-c", "protected-d"])
            families = np.array(["family-a", "family-b", "family-c", "family-d"])
            folds = np.array([1, 1, 2, 2])
            target = np.array([-0.34, -0.32, 0.34, 0.32])
            score = np.array([0.1, -0.1, -0.1, 0.1])
            paths = [f"/private/{s}.mrxs" for s in ids]
            with (
                patch.object(selector, "bind_files", return_value={}),
                patch.object(
                    selector.geometry.original.binder, "load_lock", return_value={}
                ),
                patch.object(
                    selector,
                    "raw_l2_inputs",
                    return_value=(ids, families, folds, target, score),
                ),
                patch.object(
                    selector,
                    "metadata",
                    return_value=(paths, np.array(["mrxs"] * 4), np.full(4, 100)),
                ),
            ):
                report = selector.run(root, root, root)
                ledger = root / selector.LEDGER_NAME
                self.assertEqual(stat.S_IMODE(ledger.stat().st_mode), 0o600)
                decoded = json.loads(ledger.read_bytes())
                self.assertEqual([r["slide_id"] for r in decoded["rows"]], ids.tolist())
                self.assertEqual(
                    report["ledger_sha256"], sha256(ledger.read_bytes()).hexdigest()
                )
                self.assertEqual(report["selected_pairs"], 2)
                self.assertEqual(
                    [row["operator_slot"] for row in decoded["rows"]], list("ABCD")
                )
                self.assertTrue(
                    all(
                        v not in json.dumps(report)
                        for v in [*ids, *families, "mrxs", "/private/"]
                    )
                )
                self.assertTrue(
                    all(
                        "target" not in row and "score" not in row
                        for row in decoded["rows"]
                    )
                )
                with self.assertRaisesRegex(
                    selector.SelectionError, "new_private_ledger_required"
                ):
                    selector.run(root, root, root)

    def test_public_failure_does_not_expose_detail_and_no_joint_panel_makes_no_file(
        self,
    ):
        with TemporaryDirectory() as work:
            root = Path(work).resolve()
            ids = np.array(["a", "b", "c", "d"])
            families = np.array(["f1", "f2", "f1", "f3"])
            folds = np.array([1, 1, 2, 2])
            target = np.array([-0.34, -0.32, 0.34, 0.32])
            score = np.array([0.1, -0.1, -0.1, 0.1])
            with (
                patch.object(selector, "bind_files", return_value={}),
                patch.object(
                    selector.geometry.original.binder, "load_lock", return_value={}
                ),
                patch.object(
                    selector,
                    "raw_l2_inputs",
                    return_value=(ids, families, folds, target, score),
                ),
                patch.object(
                    selector,
                    "metadata",
                    return_value=(
                        ["fixture"] * 4,
                        np.array(["mrxs"] * 4),
                        np.full(4, 100),
                    ),
                ),
            ):
                result = selector.run(root, root, root)
                self.assertEqual(
                    result["eligible_pair_counts"], {"negative": 1, "positive": 1}
                )
                self.assertEqual(result["reason"], "no_joint_four_family_panel")
                self.assertFalse((root / selector.LEDGER_NAME).exists())
            stream = StringIO()
            with (
                patch(
                    "sys.argv",
                    [
                        "worker",
                        "--e512-sources",
                        str(root),
                        "--e515-sources",
                        str(root),
                        "--ledger-dir",
                        str(root),
                    ],
                ),
                patch.object(
                    selector, "run", side_effect=ValueError("private sentinel")
                ),
                patch.object(selector.os, "umask"),
                redirect_stdout(stream),
            ):
                self.assertEqual(selector.main(), 1)
            self.assertNotIn("private sentinel", stream.getvalue())
            self.assertEqual(
                json.loads(stream.getvalue())["reason"],
                "private_source_or_ledger_failed",
            )

    def test_raw_loader_never_opens_other_model_vectors_and_checks_family_digest(self):
        with TemporaryDirectory() as work:
            root = Path(work).resolve()
            paths = {key: root / f"{key}.json" for key in selector.SCORES}
            paths.update(
                training=root / "training.npz", prediction=root / "prediction.npz"
            )
            ids = np.array([f"fixture-{i:04d}" for i in range(selector.TRAIN)])
            families = np.array(
                [
                    f"synthetic-{i % selector.FAMILIES:04d}"
                    for i in range(selector.TRAIN)
                ]
            )
            folds = np.arange(selector.TRAIN, dtype="<i8") % 5 + 1
            target = np.full(selector.TRAIN, -0.35, dtype="<f8")
            target[714:] = 0.35
            target[23:337] = -0.1
            score = target.copy()
            score[:337] *= -1
            score[714:730] *= -1
            private = np.array([None], dtype=object)
            digest = selector.geometry.original.binder.array_digest
            canonical = selector.geometry.original.canonical_sha
            lock = {
                "canonical_training_order_sha256": canonical(ids.tolist()),
                "canonical_family_order_sha256": canonical(families.tolist()),
                "canonical_folds_sha256": digest(folds),
            }
            paths["fit"].write_text(
                json.dumps(
                    {
                        "experiment": "E492",
                        "scope": "train_oof",
                        "train_rows": selector.TRAIN,
                        "folds": 5,
                        "raw_l2_alpha": 100,
                        "archive_inputs": [],
                        "test_inputs": [],
                        "inputs_manifest_sha256": selector.E492_RECEIPT_SHA,
                        "artifacts": {
                            "predictions.private.npz": selector.E492_PREDICTIONS_SHA
                        },
                    }
                )
            )
            paths["receipt"].write_text(
                json.dumps(
                    {
                        "scope": "train_only",
                        "source_lock_sha256": selector.geometry.original.binder.LOCK_SHA,
                        "canonical_training_order_sha256": lock[
                            "canonical_training_order_sha256"
                        ],
                        "arrays": {
                            "folds": {"sha256": digest(folds)},
                            "target": {"sha256": digest(target)},
                        },
                    }
                )
            )
            paths["witness_lock"].write_text(
                json.dumps(
                    {
                        "scope": "train_only",
                        "e503_source_manifest_sha256": selector.E503_MANIFEST_SHA,
                        "training_attestation_sha256": selector.E508_TRAINING_SHA,
                    }
                )
            )
            np.savez(
                paths["training"],
                ids=ids,
                families=families,
                folds=folds,
                target=target,
                scores=private,
            )
            predictions = {
                arm: (score if arm == selector.e512.INCUMBENT else private)
                for arm in selector.e512.E492_ARMS
            }
            np.savez(paths["prediction"], ids=ids, folds=folds, **predictions)
            _, _, _, _, actual = selector.raw_l2_inputs(paths, lock)
            np.testing.assert_array_equal(actual, score)
            lock["canonical_family_order_sha256"] = "wrong"
            with self.assertRaisesRegex(
                selector.SelectionError, "exact_training_order_family_fold_target"
            ):
                selector.raw_l2_inputs(paths, lock)

    def test_file_custody_rejects_bad_mode_symlink_and_digest(self):
        with TemporaryDirectory() as work:
            root = Path(work).resolve()
            source = root / "fixture"
            source.write_bytes(b"abc")
            definition = {"fixture": (source.name, 3, sha256(b"abc").hexdigest())}
            source.chmod(0o644)
            with self.assertRaisesRegex(
                selector.SelectionError, "exact_private_input_custody"
            ):
                selector.bind_files(root, definition)
            source.chmod(0o600)
            self.assertEqual(selector.bind_files(root, definition), {"fixture": source})
            source.write_bytes(b"abd")
            with self.assertRaisesRegex(
                selector.SelectionError, "exact_private_input_custody"
            ):
                selector.bind_files(root, definition)
            file_link = root / "file-link"
            file_link.symlink_to(source)
            with self.assertRaisesRegex(
                selector.SelectionError, "exact_private_input_custody"
            ):
                selector.bind_files(
                    root, {"fixture": (file_link.name, 3, sha256(b"abd").hexdigest())}
                )

    def test_exact_metadata_counts_from_training_ids_without_coordinates(self):
        with TemporaryDirectory() as work:
            root = Path(work).resolve()
            slides, tiles = root / "slides.parquet", root / "tiles.parquet"
            roster = {
                "a": {"split": "train", "record_num": "2025/0001", "fold": 1},
                "b": {"split": "train", "record_num": "2025/0002", "fold": 2},
                "x": {"split": "val", "record_num": "2025/0003", "fold": 0},
            }
            ids = np.array(["a", "b"])
            families = np.array(
                [
                    selector.canonical_family(roster[slide]["record_num"])
                    for slide in ids
                ]
            )
            folds = np.array([1, 2])
            formats = np.array(["mrxs", "tiff"], dtype="<U4")
            lock = {
                "original_roster_sha256": "synthetic",
                "format_array_sha256": selector.geometry.original.binder.array_digest(
                    formats
                ),
            }
            expected = np.asarray([0, 2, 5], dtype="<i8")
            receipt = {
                "training_coordinates": 5,
                "canonical_offsets_sha256": sha256(memoryview(expected)).hexdigest(),
            }
            paths = {"roster": root / "roster.csv", "slides": slides, "tiles": tiles}
            pq.write_table(
                pa.table(
                    {
                        "id": ["B", "A", "X"],
                        "path": ["/p/b.TIFF", "/p/a.mrxs", "/p/x.tiff"],
                        "level": [2] * 3,
                        "stride_x": [112] * 3,
                        "stride_y": [112] * 3,
                        "tile_extent_x": [224] * 3,
                        "tile_extent_y": [224] * 3,
                    }
                ),
                slides,
            )
            # Coordinates do not exist in this fixture. A decoder that requests x/y fails.
            pq.write_table(
                pa.table({"slide_id": ["X", "B", "A", "B", "X", "A", "B"]}), tiles
            )
            with (
                patch.object(
                    selector.geometry.original.binder,
                    "load_reference_roster",
                    return_value=roster,
                ),
                patch.object(selector.geometry, "verify_receipt", return_value=receipt),
            ):
                _, actual_formats, counts = selector.metadata(
                    paths, lock, ids, families, folds
                )
                np.testing.assert_array_equal(actual_formats, formats)
                np.testing.assert_array_equal(counts, [2, 3])
                pq.write_table(
                    pa.table({"slide_id": ["X", "B", "A", "A", "X", "A", "B"]}), tiles
                )
                with self.assertRaisesRegex(
                    selector.SelectionError, "exact_e537_training_tile_counts"
                ):
                    selector.metadata(paths, lock, ids, families, folds)
                lock["format_array_sha256"] = "wrong"
                with self.assertRaisesRegex(
                    selector.SelectionError, "exact_e492_training_format"
                ):
                    selector.metadata(paths, lock, ids, families, folds)


if __name__ == "__main__":
    unittest.main()
