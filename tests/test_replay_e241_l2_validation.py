import csv
import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

from ml.data.datasets.regional_scale import RegionalScaleDataset
from ml.data.datasets.single_scale import SingleScaleDataset
from ml.models.aggregators.attention import AttentionMIL
from ml.models.encoders.identity import IdentityEncoder
from ml.models.heads.linear import LinearHead
from ml.models.module import MammaprintModule
from scripts.ml import assemble_e253_l2_validation_bundle as assembler
from scripts.ml import replay_e241_l2_validation as engine


def pin(path):
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class TestE241Replay(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.stage = self.root / "val-only"
        self.stage.mkdir()
        options = patch.multiple(
            engine, EXPECTED_ROWS=6, EMBEDDING_WIDTH=4, ATTENTION_WIDTH=3
        )
        options.start()
        self.addCleanup(options.stop)
        self.mapping = self.root / "reference.csv"
        self.roster = self.root / "roster.csv"
        self.membership = self.root / "membership.json"
        self.bundle_path = self.root / "bundle.json"
        self.held = self.root / "never_read_test"
        self.held.mkdir()
        (self.held / "unopened-invalid.parquet").write_text("outside protocol")
        self.ids = [f"example{i}" for i in range(6)]
        self.y = [-0.7, -0.1, 0.0, 0.3, -0.55, 0.8]
        self.families = [
            "family0",
            "family0",
            "family1",
            "family2",
            "family2",
            "family3",
        ]
        gen = np.random.default_rng(411)
        coord = np.array([[112, 0], [0, 0], [0, 112], [112, 112], [336, 112], [224, 0]])
        for slide in self.ids:
            data = pd.DataFrame(
                {
                    "x": coord[:, 0],
                    "y": coord[:, 1],
                    "embedding": list(gen.normal(size=(6, 4))),
                }
            )
            data.to_parquet(self.stage / f"{slide}.parquet", index=False)
        with self.mapping.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("path", "mammaprint_index", "split"))
            writer.writerows(
                (f"{sid}.svs", y, "val")
                for sid, y in zip(self.ids, self.y, strict=True)
            )
        self.rows = [
            [sid, family, y, "val", pin(self.stage / f"{sid}.parquet")["sha256"]]
            for sid, family, y in zip(self.ids, self.families, self.y, strict=True)
        ]
        self.member_data = {
            "source_uri": engine.SOURCE_URI,
            "listed_slide_ids": [*self.ids, "excluded_extra"],
            "historical_eligible_slide_ids": self.ids,
            "archive_listing_sha256": engine.ARCHIVE_INVENTORY_SHA256,
            "historical_filter_receipt_sha256": "2" * 64,
        }
        self.bundle = {
            "schema_version": 1,
            "cohort": engine.COHORT,
            "val_bags": self.stage.name,
            "arms": {},
        }
        self.reference_scores = {}
        self.models = {}
        self.specs = {}
        for offset, (name, arm) in enumerate(engine.ARMS.items()):
            torch.manual_seed(40 + offset)
            self.make_arm(name, arm)
        arms = patch.object(engine, "ARMS", self.specs)
        arms.start()
        self.addCleanup(arms.stop)
        self.write_roster(self.rows)
        self.write_membership(self.member_data)

    def make_arm(self, name, arm):
        level = {
            "level": 2,
            "stride": 112,
            "mpp": 0.97,
            "tile_extent": 224,
            "name": "l2_cancer_mask_5_embed",
            "uris": {"val": engine.STAGED_RECIPE_URI, "test": str(self.held)},
        }
        val = {
            "split": "val",
            "label_mode": "index",
            "data_mapping": str(self.mapping),
            "levels": {"2": level},
        }
        if arm.region_mode is None:
            cls = SingleScaleDataset
            width = engine.EMBEDDING_WIDTH
            val_target = "ml.data.SingleScaleDataset"
        else:
            cls = RegionalScaleDataset
            width = engine.EMBEDDING_WIDTH * 4
            val_target = "ml.data.datasets.regional_scale.RegionalScaleDataset"
            val.update(
                region_mode=arm.region_mode,
                shuffle_seed=0,
                include_presence_flags=False,
            )
        runtime = {k: v for k, v in val.items() if k != "levels"}
        runtime["levels"] = {
            "2": {"level": 2, "stride": 112, "uris": {"val": str(self.stage)}}
        }
        dataset = cls(**runtime)
        model = MammaprintModule(
            IdentityEncoder(out_dim=width),
            AttentionMIL(feature_dim=width, attention_dim=engine.ATTENTION_WIDTH),
            LinearHead(in_dim=width, out_dim=1, dropout=0.5),
        ).eval()
        with torch.inference_mode():
            ref = [
                model(dataset.load_sample(i)[0])[0].item() for i in range(len(dataset))
            ]
        self.reference_scores[name] = ref
        y = torch.tensor(self.y, dtype=torch.float32)
        pred = torch.tensor(ref, dtype=torch.float32)
        mse = torch.nn.functional.mse_loss(pred, y)
        self.specs[name] = replace(
            arm,
            logged_auroc=float(roc_auc_score(y.numpy() >= 0, ref)),
            logged_mae=float((pred - y).abs().mean()),
            logged_mse=float(mse),
        )
        self.models[name] = {
            "mode": "fit",
            "seed": 0,
            "test_after_fit": False,
            "label_mode": "index",
            "feature_dim": width,
            "logger": {
                "run_name": f"synthetic-{arm.fit}",
                "tags": {
                    "training_run_id": arm.fit,
                    "embedding_source_val": engine.SOURCE_URI,
                    "training_source_commit": engine.SOURCE_COMMIT,
                    "training_overlay_sha256": engine.SOURCE_OVERLAY_SHA256,
                },
            },
            "datamodule": {
                "val": {"_target_": val_target, **val},
                "test": {"split": "test", "bogus": str(self.held)},
            },
            "ml": {
                "_target_": "ml.models.MammaprintModule",
                "encoder": {
                    "_target_": "ml.models.encoders.IdentityEncoder",
                    "out_dim": width,
                },
                "aggregator": {
                    "_target_": "ml.models.aggregators.AttentionMIL",
                    "feature_dim": width,
                    "attention_dim": engine.ATTENTION_WIDTH,
                },
                "head": {
                    "_target_": "ml.models.heads.LinearHead",
                    "in_dim": width,
                    "out_dim": 1,
                    "dropout": 0.5,
                },
                "output_activation": {"_target_": "torch.nn.Identity"},
                "loss": {"_target_": "torch.nn.MSELoss"},
            },
        }
        recipe = self.root / f"{name}.yaml"
        recipe.write_text(yaml.safe_dump(self.models[name]))
        checkpoint = self.root / f"{name}.ckpt"
        torch.save(
            {
                "global_step": arm.step + 1,
                "state_dict": model.state_dict(),
                "callbacks": {
                    "realistic": {"monitor": "valid/loss", "best_model_score": mse}
                },
            },
            checkpoint,
        )
        self.bundle["arms"][name] = {
            "run_id": arm.run_id,
            "recipe": pin(recipe),
            "checkpoint": pin(checkpoint),
        }

    def write_roster(self, rows):
        with self.roster.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ("slide_id", "normalized_family", "target", "split", "bag_sha256")
            )
            writer.writerows(rows)
        self.bundle["roster"] = pin(self.roster)

    def write_membership(self, evidence):
        self.membership.write_text(json.dumps(evidence))
        self.bundle["membership"] = pin(self.membership)

    def replay(self, name, **kwargs):
        self.bundle_path.write_text(json.dumps(self.bundle))
        return engine.replay(
            self.bundle_path,
            pin(self.bundle_path)["sha256"],
            self.root / name,
            **kwargs,
        )

    def stage_assembler_inputs(self, membership=None):
        bag_dir = self.root / assembler.BAGS
        self.stage.rename(bag_dir)
        seed = self.root / assembler.SEED
        with seed.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(assembler.SEED_FIELDS)
            rows = [r[:-1] for r in self.rows]
            rows[2][2] = "0.0000"
            writer.writerows(reversed(rows))
        member = self.root / assembler.MEMBERSHIP
        member.write_text(
            json.dumps(self.member_data if membership is None else membership)
        )
        arms = self.root / assembler.ARMS_PINS
        arms.write_text(json.dumps(self.bundle["arms"]))
        for path in (seed, member, arms):
            path.chmod(0o600)
        pins = patch.multiple(
            assembler,
            SEED_SHA256=pin(seed)["sha256"],
            MEMBERSHIP_SHA256=pin(member)["sha256"],
        )
        pins.start()
        self.addCleanup(pins.stop)
        return bag_dir, pin(arms)["sha256"]

    def test_e253_assembled_bundle_crosses_e241_dry_run_and_replay(self):
        _, arms_sha = self.stage_assembler_inputs()
        result = assembler.assemble(self.root, arms_sha)
        self.assertEqual(result, assembler.assemble(self.root, arms_sha))
        self.assertEqual(result["bundle_sha256"], pin(self.bundle_path)["sha256"])
        roster = self.root / assembler.ROSTER
        self.assertEqual(result["roster_sha256"], pin(roster)["sha256"])
        self.assertEqual(self.bundle_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(roster.stat().st_mode & 0o777, 0o600)
        with roster.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([r["slide_id"] for r in rows], self.ids)
        self.assertEqual(rows[2]["target"], "0.0000")
        for arm in (True, False):
            replay = engine.replay(
                self.bundle_path,
                result["bundle_sha256"],
                self.root / f"e253-e241-{arm}",
                dry_run=arm,
            )
            self.assertTrue(replay["historical_matches_locked_roster"])
            self.assertEqual(replay["scored_slide_forwards"], 0 if arm else 18)

    def test_e253_rejects_bad_inputs_before_publishing_bundle(self):
        bag_dir, arms_sha = self.stage_assembler_inputs()
        path = bag_dir / f"{self.ids[0]}.parquet"
        original_bag = path.read_bytes()
        extra = bag_dir / "excluded_extra.parquet"
        extra.write_bytes(original_bag)
        with self.assertRaisesRegex(ValueError, "extra archive member"):
            assembler.assemble(self.root, arms_sha)
        extra.unlink()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "extra archive member"):
            assembler.assemble(self.root, arms_sha)
        path.write_bytes(b"not parquet")
        with self.assertRaisesRegex(ValueError, "Parquet footer"):
            assembler.assemble(self.root, arms_sha)
        path.write_bytes(original_bag)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            assembler.assemble(self.root, "0" * 64)
        (self.root / self.bundle["arms"]["baseline"]["checkpoint"]["path"]).write_bytes(
            b"tampered"
        )
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            assembler.assemble(self.root, arms_sha)
        self.assertFalse((self.root / assembler.ROSTER).exists())
        self.assertFalse(self.bundle_path.exists())

    def test_e253_rejects_valid_but_different_historical_membership(self):
        _, arms_sha = self.stage_assembler_inputs(
            {**self.member_data, "historical_eligible_slide_ids": self.ids[:-1]}
        )
        with self.assertRaisesRegex(ValueError, "E243 membership differs"):
            assembler.assemble(self.root, arms_sha)
        self.assertFalse(self.bundle_path.exists())

    def test_exact_val_only_predictions_parity_and_shared_family_bootstrap(self):
        first = self.replay("first")
        expected = self.root / "first" / "validation-predictions.private.csv"
        with expected.open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), len(self.ids))
        self.assertEqual([row["slide_id"] for row in rows], self.ids)
        self.assertEqual(first["dataset_split_opened"], "val")
        for name in engine.ARMS:
            self.assertEqual(
                first["arms"][name]["historical_metric_parity_status"], "passed"
            )
            np.testing.assert_array_equal(
                [float(row[name]) for row in rows], self.reference_scores[name]
            )
        self.assertEqual(first["scored_slide_forwards"], 18)
        draws = engine.stratified_record_draws(
            np.array(self.y) >= 0, np.array(self.families), 2000, 241
        )
        first_dual_family = np.array(
            [np.sum(draw == 0) == np.sum(draw == 1) for draw in draws]
        )
        self.assertTrue(first_dual_family.all())
        y = np.array(self.y)
        real = np.array(self.reference_scores["bare_real"])
        ref = np.array(self.reference_scores["baseline"])
        expected_ci = np.quantile(
            [np.mean(np.abs(real[d] - y[d]) - np.abs(ref[d] - y[d])) for d in draws],
            [0.025, 0.975],
        )
        np.testing.assert_allclose(
            first["contrasts"]["bare_real_minus_baseline"]["mae"]["percentile_95"],
            expected_ci,
            atol=1e-8,
            rtol=0,
        )
        self.write_roster(list(reversed(self.rows)))
        second = self.replay("second")
        self.assertEqual(first["contrasts"], second["contrasts"])
        self.assertEqual(
            expected.read_bytes(), (self.root / "second" / expected.name).read_bytes()
        )

    def test_dry_run_does_not_decode_and_historical_drift_needs_separate_metrics(self):
        self.write_membership(
            {
                **self.member_data,
                "historical_eligible_slide_ids": [*self.ids, "excluded_extra"],
            }
        )
        with patch.object(
            engine.pd, "read_parquet", side_effect=AssertionError("decoded a bag")
        ):
            dry = self.replay("dry", dry_run=True)
        self.assertFalse(dry["historical_matches_locked_roster"])
        self.assertFalse(
            (self.root / "dry" / "validation-predictions.private.csv").exists()
        )
        full = self.replay("different")
        self.assertEqual(
            full["arms"]["baseline"]["historical_metric_parity_status"],
            "different_row_set",
        )

    def test_reject_duplicate_roster_wrong_split_extra_and_unrelated_ledger(self):
        with self.assertRaisesRegex(ValueError, "Duplicated roster"):
            self.write_roster([self.rows[0], *self.rows[:-1]])
            self.replay("duplicate")
        modified = [r.copy() for r in self.rows]
        modified[0][3] = "test"
        with self.assertRaisesRegex(ValueError, "non-validation"):
            self.write_roster(modified)
            self.replay("test")
        self.write_roster(self.rows)
        extra = self.stage / "excluded_extra.parquet"
        extra.write_text("A payload that must never be opened.")
        with self.assertRaisesRegex(ValueError, "extra archive member"):
            self.replay("extra")
        extra.unlink()
        with self.assertRaisesRegex(ValueError, "archive inventory digest"):
            self.write_membership(
                {**self.member_data, "archive_listing_sha256": "1" * 64}
            )
            self.replay("unknown-inventory")
        with self.assertRaisesRegex(ValueError, "unrelated IDs"):
            self.write_membership(
                {
                    **self.member_data,
                    "historical_eligible_slide_ids": [*self.ids, "unrelated"],
                }
            )
            self.replay("unrelated")

    def test_reject_wrong_recipe_step_and_wrong_logged_metric(self):
        item = self.bundle["arms"]["baseline"]
        with self.assertRaisesRegex(ValueError, "Wrong original fit mode"):
            recipe = self.root / item["recipe"]["path"]
            original = recipe.read_bytes()
            recipe.write_text(
                yaml.safe_dump({**self.models["baseline"], "mode": "predict"})
            )
            item["recipe"] = pin(recipe)
            self.replay("predict")
        recipe.write_bytes(original)
        item["recipe"] = pin(recipe)
        with self.assertRaisesRegex(ValueError, "step differs"):
            ckpt = self.root / item["checkpoint"]["path"]
            original = ckpt.read_bytes()
            payload = torch.load(ckpt, weights_only=True)
            payload["global_step"] += 1
            torch.save(payload, ckpt)
            item["checkpoint"] = pin(ckpt)
            self.replay("step")
        ckpt.write_bytes(original)
        item["checkpoint"] = pin(ckpt)
        altered = replace(self.specs["baseline"], logged_mae=17.0)
        with (
            patch.dict(engine.ARMS, {"baseline": altered}),
            self.assertRaisesRegex(ValueError, "parity"),
        ):
            self.replay("parity")
        self.assertFalse((self.root / "parity").exists())

    def test_reject_bag_bytes_changed_and_symlink_stage(self):
        staged = self.stage / f"{self.ids[0]}.parquet"
        original = staged.read_bytes()
        # A harmless content change preserves the Parquet footer while changing a pinned byte.
        staged.write_bytes(b"DIFF" + original[4:])
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.replay("wrong-bytes")
        staged.write_bytes(original)
        outside = self.root / "same-bytes.parquet"
        outside.write_bytes(original)
        staged.unlink()
        staged.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "Symlinks"):
            self.replay("symlink")
