"""Integration tests for one slide's complete attribution pass."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from ml.explainability.data import EmbeddingSlide
from ml.explainability.runner import (
    PATHOLOGIST_REVIEW_COLUMNS,
    SLIDE_KEY_COLUMNS,
    RenderSlide,
    _attach_viewer_url,
    _build_pathologist_review_table,
    _build_slide_key_table,
    _cohort_metrics,
    _explain_slide,
    _source_label_fields,
    _validate_record_numbers,
    _viewer_layers,
)
from ml.models.aggregators.attention import AttentionMIL
from ml.models.encoders.identity import IdentityEncoder
from ml.models.heads.mlp import MLPHead
from ml.models.module import MammaprintModule


class SlideRunnerTest(unittest.TestCase):
    def test_viewer_layers_are_target_honest_and_attention_is_not_duplicated(
        self,
    ) -> None:
        render = RenderSlide(
            slide_id="slide-a",
            x=np.array([0]),
            y=np.array([0]),
            slide_path=Path("/mnt/data/slide-a.svs"),
            level=2,
            scores={
                "luminal_a_logit": {
                    "integrated_gradients": np.array([0.2]),
                    "leave_one_out": np.array([0.1]),
                    "single": np.array([1.1]),
                    "attention": np.array([0.8]),
                },
                "mammaprint_index": {
                    "integrated_gradients": np.array([-0.2]),
                    "leave_one_out": np.array([-0.1]),
                    "single": np.array([-1.1]),
                    "attention": np.array([0.8]),
                },
            },
            predictions={"luminal_a_logit": 1.0, "mammaprint_index": -0.2},
            labels={"luminal_a_logit": 1.0, "mammaprint_index": -0.3},
        )

        layers = _viewer_layers(render)
        self.assertEqual(
            sum("Attention weight" in layer.name for layer in layers),
            1,
        )
        single_names = [
            layer.name for layer in layers if "Single-tile output" in layer.name
        ]
        self.assertTrue(single_names)
        self.assertTrue(all("raises" not in name for name in single_names))

        row = {"record_num": "REC-001"}
        _attach_viewer_url(
            row=row,
            slide=render,
            provenance={
                "explanation_experiment_id": "3",
                "explanation_run_id": "abc123",
            },
            artifact_root="explanations",
            xopat_ui_uri="https://xopat.example/",
        )
        self.assertEqual(row["viewer_status"], "ok")
        self.assertIn("xopat/redirect.php#", row["viewer_url"])

    def test_slide_key_table_contains_record_num_labels_and_predictions(self) -> None:
        source = _source_label_fields(
            pd.Series(
                {
                    "record_num": np.int64(1234),
                    "type": "a luminal",
                    "type_label": 1,
                    "mammaprint_index": -0.42,
                }
            ),
            "both",
        )
        table = _build_slide_key_table(
            [
                {
                    **source,
                    "slide_id": "slide-a",
                    "status": "ok",
                    "prediction_raw/luminal_a_logit": 1.25,
                    "prediction_probability/luminal_a_logit": 0.7773,
                    "prediction_raw/mammaprint_index": -0.31,
                },
                {
                    "record_num": "case-2",
                    "slide_id": "slide-b",
                    "task": "class",
                    "status": "failed",
                    "class": "b luminal",
                    "class_label": 0,
                    "mammaprint_index": None,
                },
            ]
        )

        self.assertEqual(tuple(table.columns), SLIDE_KEY_COLUMNS)
        self.assertEqual(table.loc[0, "record_num"], 1234)
        self.assertEqual(table.loc[0, "task"], "both")
        self.assertEqual(table.loc[0, "prediction_class"], "a luminal")
        self.assertEqual(table.loc[0, "prediction_class_label"], 1)
        self.assertAlmostEqual(table.loc[0, "prediction_mammaprint_index"], -0.31)
        self.assertEqual(table.loc[1, "status"], "failed")
        self.assertTrue(pd.isna(table.loc[1, "prediction_class"]))

        review = _build_pathologist_review_table(table)
        self.assertEqual(tuple(review.columns), PATHOLOGIST_REVIEW_COLUMNS)
        self.assertEqual(review.loc[0, "record_num"], 1234)
        self.assertEqual(review.loc[0, "prediction_class"], "a luminal")
        self.assertEqual(review.loc[0, "prediction_makes_sense"], "")
        self.assertEqual(review.loc[0, "highlighted_regions_make_sense"], "")
        self.assertEqual(review.loc[0, "missed_relevant_regions"], "")
        self.assertEqual(review.loc[0, "reviewer"], "")
        self.assertEqual(review.loc[0, "review_comment"], "")

        metrics = _cohort_metrics(
            pd.DataFrame(
                {
                    "ig_completeness_warning/luminal_a_logit": [False, True],
                    "faithfulness_srg/luminal_a_logit/integrated_gradients": [
                        0.4,
                        0.2,
                    ],
                }
            ),
            table,
        )
        self.assertEqual(metrics["classification_accuracy"], 1.0)
        self.assertAlmostEqual(metrics["regression_mae"], 0.11)
        self.assertEqual(metrics["ig_completeness_warning_count"], 1.0)
        self.assertAlmostEqual(
            metrics["mean_faithfulness_srg/luminal_a_logit/integrated_gradients"],
            0.3,
        )

        class_only = _source_label_fields(
            pd.Series(
                {
                    "record_num": 1,
                    "type": "b luminal",
                    "type_label": 0,
                    "mammaprint_index": 0.2,
                }
            ),
            "type",
        )
        index_only = _source_label_fields(
            pd.Series(
                {
                    "record_num": 2,
                    "type": "a luminal",
                    "type_label": 1,
                    "mammaprint_index": 0.2,
                }
            ),
            "index",
        )
        self.assertEqual(class_only["task"], "class")
        self.assertIsNone(class_only["mammaprint_index"])
        self.assertEqual(index_only["task"], "index")
        self.assertIsNone(index_only["class"])

    def test_record_num_is_required_for_every_selected_slide(self) -> None:
        slides = pd.DataFrame({"name": ["one", "two"], "record_num": [101, None]})
        _validate_record_numbers(slides, {"one"})
        with self.assertRaisesRegex(ValueError, "two"):
            _validate_record_numbers(slides, set())
        with self.assertRaisesRegex(KeyError, "record_num"):
            _validate_record_numbers(pd.DataFrame({"name": ["one"]}), set())

    def test_joint_attention_mlp_writes_complete_wide_table(self) -> None:
        torch.manual_seed(7)
        module = MammaprintModule(
            encoder=IdentityEncoder(out_dim=4),
            aggregator=AttentionMIL(feature_dim=4, attention_dim=3),
            head=MLPHead(in_dim=4, out_dim=2, hidden_dim=5, dropout=0.0),
        )
        module.eval()
        slide = EmbeddingSlide(
            slide_id="synthetic",
            embeddings=torch.randn(5, 4),
            x=np.array([0, 2, 4, 0, 2]),
            y=np.array([0, 0, 0, 2, 2]),
            label=torch.tensor([1.0, -0.4]),
            slide_path=Path("synthetic.svs"),
            level=3,
        )
        config = OmegaConf.create(
            {
                "seed": 42,
                "counterfactual_batch_size": 4,
                "leave_one_out": {"enabled": True},
                "single": {"enabled": True},
                "ig": {
                    "enabled": True,
                    "steps": 32,
                    "completeness_tolerance": 0.05,
                },
                "attention": {"enabled": True},
                "patch_flipping": {
                    "enabled": True,
                    "step_percent": 50,
                    "random_repeats": 1,
                },
            }
        )

        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            (output_dir / "tiles").mkdir()
            render, summary, patch_rows = _explain_slide(
                slide=slide,
                module=module,
                baseline=torch.tensor([0.1, -0.2, 0.3, -0.4]),
                targets=["luminal_a_logit", "mammaprint_index"],
                config=config,
                output_dir=output_dir,
                device=torch.device("cpu"),
            )
            table = pd.read_parquet(output_dir / "tiles" / "synthetic.parquet")

        self.assertEqual(summary["status"], "ok")
        self.assertEqual(summary["tile_count"], 5)
        self.assertEqual(
            set(render.scores["luminal_a_logit"]),
            {"leave_one_out", "single", "integrated_gradients", "attention"},
        )
        self.assertEqual(len(table), 5 * 2)
        self.assertEqual(len(patch_rows), 4 * 2 * 3 * 3)
        for method in (
            "leave_one_out",
            "single",
            "integrated_gradients",
            "attention",
        ):
            self.assertTrue(np.isfinite(table[method]).all())
        self.assertIn(
            "faithfulness_descending_auc/luminal_a_logit/integrated_gradients",
            summary,
        )
        self.assertIn(
            "faithfulness_random_auc_mean/mammaprint_index/attention",
            summary,
        )


if __name__ == "__main__":
    unittest.main()
