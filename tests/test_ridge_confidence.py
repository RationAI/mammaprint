"""Confidence labels, precomputed training reference and prediction parity."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlflow
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from PIL import Image

from ml.explainability.confidence import (
    check_parity,
    confidence_settings,
    confidence_tier,
    load_precomputed_baseline,
)
from ml.explainability.data import EmbeddingSlide, SlideGeometry
from ml.explainability.reporting import write_rationai_report
from ml.explainability.runner import run_cohort
from ml.models.aggregators.mean import MeanPool
from ml.models.encoders.identity import IdentityEncoder
from ml.models.heads.linear import LinearHead
from ml.models.module import MammaprintModule


def model():
    head = LinearHead(2, out_dim=1, dropout=0.5)
    with torch.no_grad():
        head.linear.weight.copy_(torch.tensor([[0.5, -0.25]]))
        head.linear.bias.fill_(0.3)
    return MammaprintModule(IdentityEncoder(2), MeanPool(2), head).eval()


def config(baseline: Path, reference: Path | None):
    settings = OmegaConf.load(Path(__file__).parents[1] / "configs/explain.yaml").explain
    settings.exact_mean.enabled = True
    settings.single.enabled = True
    settings.leave_one_out.enabled = True
    settings.patch_flipping.enabled = False
    settings.attention.enabled = False
    settings.confidence.enabled = True
    settings.ig.baseline_path = str(baseline)
    settings.ig.baseline_sha256 = hashlib.sha256(baseline.read_bytes()).hexdigest()
    settings.parity.reference_predictions = str(reference) if reference else None
    return OmegaConf.create({"feature_dim": 2, "label_mode": "index", "explain": settings})


class TierTest(unittest.TestCase):
    def test_tiers_follow_frozen_thresholds(self):
        settings = confidence_settings(
            OmegaConf.create(
                {"explain": OmegaConf.load(Path(__file__).parents[1] / "configs/explain.yaml").explain}
            )
        )
        self.assertIsNone(settings)  # disabled by default
        cfg = OmegaConf.load(Path(__file__).parents[1] / "configs/explain.yaml")
        cfg.explain.confidence.enabled = True
        settings = confidence_settings(cfg)
        cases = {
            0.30: ("Very confident (95% tier)", True),
            -0.245: ("Very confident (95% tier)", True),
            0.20: ("Confident (90% tier)", True),
            -0.155: ("Confident (90% tier)", True),
            0.10: ("Moderate (85% tier)", False),
            -0.05: ("Unconfident", False),
        }
        for value, (label, confident) in cases.items():
            margin, tier, flag = confidence_tier(value, settings)
            self.assertAlmostEqual(margin, abs(value))
            self.assertEqual((tier, flag), (label, confident), value)

    def test_baseline_checksum_and_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.npz"
            np.savez(path, mean=np.array([0.4, -0.8]), tile_count=10)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            mean, count, _ = load_precomputed_baseline(path, digest, 2)
            self.assertEqual(count, 10)
            torch.testing.assert_close(mean, torch.tensor([0.4, -0.8]))
            with self.assertRaises(ValueError):
                load_precomputed_baseline(path, "0" * 64, 2)
            with self.assertRaises(ValueError):
                load_precomputed_baseline(path, digest, 3)


class CohortTest(unittest.TestCase):
    def run_fixture(self, root: Path, reference_offset: float | None):
        rows = pd.DataFrame(
            {
                "name": ["slide-a", "slide-b"],
                "record_num": ["case-1", "case-2"],
                "mammaprint_index": [0.1, -0.2],
                "type": ["a luminal", "b luminal"],
                "type_label": [1, 0],
            }
        )
        bag = torch.tensor([[1.0, -1.0], [-2.0, 1.0], [0.1, 0.0]])
        slides = [
            EmbeddingSlide(
                name,
                bag if i == 0 else bag[:1],
                np.array([0, 16, 32]) if i == 0 else np.array([0]),
                np.array([0, 16, 32]) if i == 0 else np.array([0]),
                torch.tensor([0.1]),
                Path("/mnt/data/missing.svs"),
                3,
            )
            for i, name in enumerate(rows.name)
        ]
        root.mkdir(parents=True, exist_ok=True)
        baseline = root / "baseline.npz"
        np.savez(baseline, mean=np.array([0.4, -0.8]), tile_count=10)
        reference = None
        if reference_offset is not None:
            # Model predictions: slide-a mean (-0.3, 0) -> 0.15; slide-b (1, -1) -> 1.05.
            reference = root / "reference.csv"
            pd.DataFrame(
                {"slide_id": ["slide-a", "slide-b"], "predicted_index": [0.15 + reference_offset, 1.05]}
            ).to_csv(reference, index=False)

        class WSI:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def read_region_relative(self, xy, level, size):
                return Image.new("RGB", size, (120, 40, 170))

        with (
            patch(
                "ml.explainability.runner.instantiate_embedding_dataset",
                return_value=SimpleNamespace(slides=rows, level=3),
            ),
            patch(
                "ml.explainability.runner.streaming_mean_embedding",
                side_effect=AssertionError("the precomputed baseline must be used"),
            ),
            patch(
                "ml.explainability.runner.selected_level_spec",
                return_value=(3, {"tile_extent": 16, "stride": 16, "mpp": 0.5}),
            ),
            patch("ml.explainability.runner.read_embedding_slide", side_effect=lambda _, i: slides[i]),
            patch(
                "ml.explainability.runner._read_thumbnail",
                return_value=np.zeros((48, 48, 3), dtype=np.uint8),
            ),
            patch(
                "ml.explainability.runner.read_slide_geometry",
                return_value=SlideGeometry(64, 64, 8, 0.5, 0.5),
            ),
            patch("ml.explainability.exact_mean._open_slide", side_effect=lambda _: WSI()),
        ):
            return run_cohort(
                config=config(baseline, reference),
                module=model(),
                output_dir=root / "cohort",
                provenance={"explanation_run_id": "abc", "explanation_experiment_id": "3"},
                device="cpu",
            )

    def test_labels_columns_parity_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self.run_fixture(root, reference_offset=0.0)
            keys = pd.read_csv(result.slide_keys_path).set_index("slide_id")
            self.assertEqual(keys.loc["slide-a", "confidence_tier"], "Moderate (85% tier)")
            self.assertFalse(keys.loc["slide-a", "prediction_confident"])
            self.assertEqual(keys.loc["slide-b", "confidence_tier"], "Very confident (95% tier)")
            self.assertTrue(keys.loc["slide-b", "prediction_confident"])
            review = pd.read_csv(result.output_dir / "pathologist_review.csv")
            self.assertIn("confidence_tier", review.columns)
            manifest = json.loads(result.manifest_path.read_text())
            self.assertEqual(manifest["parity"]["compared"], 2)
            self.assertLessEqual(manifest["parity"]["max_abs_difference"], 1e-5)
            self.assertEqual(manifest["baseline"]["tile_count"], 10)
            self.assertIsNotNone(manifest["baseline"]["precomputed_sha256"])
            evidence = json.loads((result.output_dir / "mean_evidence.json").read_text())
            self.assertEqual(evidence["reference_kind"], "precomputed_training_tile_mean")

            old_uri = mlflow.get_tracking_uri()
            try:
                mlflow.set_tracking_uri((root / "mlruns").as_uri())
                experiment = mlflow.create_experiment("confidence labels")
                with mlflow.start_run(experiment_id=experiment) as run:
                    mlflow.log_metric("explanations/successful_slides", 2)
                    mlflow.log_table(pd.read_csv(result.slide_keys_path), "slide_keys.json")
                    path = write_rationai_report(
                        root / "report.html",
                        slides_path=result.slides_path,
                        manifest_path=result.manifest_path,
                        run_id=run.info.run_id,
                        experiment_id=experiment,
                        artifact_root="explanations",
                        slide_key_artifact="slide_keys.json",
                        xopat_ui_uri="https://example.org/",
                        mlflow_ui_uri="https://mlflow.example.org/",
                        confidence=manifest["confidence"],
                        mask_artifact_paths={
                            "explanations/" + p.relative_to(result.output_dir).as_posix()
                            for p in (result.output_dir / "masks").rglob("*.tif")
                        },
                    )
                document = path.read_text()
                self.assertIn(
                    "MammaPrint index: 0.1000 · predicted +0.1500 · Moderate (85% tier) (send to assay)",
                    document,
                )
                self.assertIn(
                    "MammaPrint index: -0.2000 · predicted +1.0500 · Very confident (95% tier)",
                    document,
                )
                self.assertIn("confidence_tier", document)
            finally:
                mlflow.set_tracking_uri(old_uri)

    def test_parity_mismatch_fails_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "parity failed"):
                self.run_fixture(Path(directory), reference_offset=0.01)

    def test_parity_requires_full_coverage_when_unrestricted(self):
        keys = pd.DataFrame(
            {"slide_id": ["a"], "status": ["ok"], "prediction_mammaprint_index": [0.2]}
        )
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.csv"
            pd.DataFrame({"slide_id": ["a", "b"], "predicted_index": [0.2, 0.3]}).to_csv(
                reference, index=False
            )
            with self.assertRaisesRegex(ValueError, "does not cover"):
                check_parity(keys, reference, 1e-5, restricted=False, settings=None)
            result = check_parity(keys, reference, 1e-5, restricted=True, settings=None)
            self.assertEqual(result["compared"], 1)


if __name__ == "__main__":
    unittest.main()
