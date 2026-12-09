import json
import math
import unittest
from types import SimpleNamespace

from scripts.ml.compare_compact_transformer_mil import (
    ARMS,
    CHILDREN,
    METRICS,
    compare,
    receipt_tags,
)


class FakeClient:
    def __init__(self, receipt):
        self.runs = []
        self.histories = {}
        self.tags = receipt_tags(receipt)
        for (arm, seed), child in CHILDREN.items():
            shift = 0.01 * (ARMS.index(arm) + seed)
            self.runs.append(
                SimpleNamespace(
                    info=SimpleNamespace(run_id=child, status="FINISHED"),
                    data=SimpleNamespace(
                        tags={
                            **self.tags,
                            "training_run_id": child,
                            "training_source_commit": "a" * 40,
                            "training_recipe_commit": "b" * 40,
                        }
                    ),
                )
            )
            self.histories[child] = {
                key: [
                    SimpleNamespace(step=step, value=value + shift)
                    for step, value in ((10, 0.25), (30, 0.20), (20, 0.15))
                ]
                for key in METRICS
            }
            self.histories[child]["valid/mae"][1].value = 0.15 + shift

    def search_runs(self, experiment_ids, filters, max_results):
        assert experiment_ids == ["3"]
        assert filters == " AND ".join(
            f"tags.{key} = '{value}'" for key, value in self.tags.items()
        )
        assert max_results > len(self.runs)
        return self.runs

    def get_metric_history(self, run_id, key):
        assert key.startswith(("train/", "valid/"))
        return self.histories[run_id][key]


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.receipt = {
            "batch_id": "compact",
            "attempt_id": "attempt-1",
            "execution_id": "pod-1",
            "ended_at": "2026-12-07T12:00:00+00:00",
            "runs": [
                {"id": child, "state": "succeeded", "exit_code": 0}
                for child in CHILDREN.values()
            ],
        }
        self.client = FakeClient(self.receipt)

    def test_selects_first_minimum_and_compares_paired_seeds(self):
        result = compare(self.client, self.receipt)
        self.assertEqual(result["status"], "complete")
        self.assertFalse(result["historical_reference"]["paired"])
        self.assertEqual({row["selected_step"] for row in result["runs"]}, {20})
        mean = result["arm_summaries"]["mean"]
        self.assertAlmostEqual(mean["metrics"]["valid/mae"]["mean"], 0.16)
        self.assertAlmostEqual(mean["metrics"]["valid/mae"]["sample_sd"], 0.01)
        self.assertAlmostEqual(
            mean["delta_vs_historical_unpaired"]["valid/mae"], 0.16 - 0.18882
        )
        comparison = result["seed_paired_deltas_candidate_minus_control"][-1]
        self.assertEqual(
            (comparison["candidate"], comparison["control"]), ("contextual", "query")
        )
        deltas = comparison["metrics"]["valid/mae"]
        self.assertAlmostEqual(deltas["mean"], 0.01)
        self.assertAlmostEqual(deltas["sample_sd"], 0)
        self.assertEqual(list(deltas["by_seed"]), [0, 1, 2])
        self.assertIn("valid/strong_high_risk_misses", comparison["metrics"])

    def test_rejects_failed_child_and_duplicate_mlflow_runs(self):
        self.receipt["runs"][0].update(state="failed", exit_code=1)
        self.client.runs.append(self.client.runs[-1])

        result = compare(self.client, self.receipt)

        self.assertEqual(result["status"], "incomplete")
        self.assertNotIn("mean", result["arm_summaries"])
        self.assertNotIn("contextual", result["arm_summaries"])
        self.assertEqual(result["seed_paired_deltas_candidate_minus_control"], [])
        self.assertIn("successful exit", result["runs"][0]["issue"])
        self.assertIn("found 2", result["runs"][-1]["issue"])

    def test_a40_replacement_uses_h1_reference(self):
        self.receipt["batch_id"] = "mp-h1-l1-cm5-compact-transformer-a40-20261208"

        result = compare(FakeClient(self.receipt), self.receipt)

        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["historical_reference"]["id"], "E503")

    def test_rejects_missing_metric_at_selected_step(self):
        history = self.client.histories["mean-seed-0"]["train/mae"]
        history.pop(2)

        result = compare(self.client, self.receipt)

        self.assertEqual(result["status"], "incomplete")
        self.assertIn(
            "Missing train/mae at selected step 20", result["runs"][0]["issue"]
        )

    def test_records_undefined_spearman_and_constant_prediction(self):
        histories = self.client.histories["mean-seed-0"]
        histories["valid/spearman"][2].value = math.nan
        histories["valid/mae"][0].value = math.nan
        histories["valid/prediction_sd"][2].value = 0.0
        histories["valid/r2"][2].value = -0.02

        result = compare(self.client, self.receipt)
        row = result["runs"][0]

        self.assertEqual(result["status"], "complete")
        self.assertIsNone(row["metrics"]["valid/spearman"])
        self.assertIn("nonfinite_validation_mae_history", row["flags"])
        self.assertIn("constant_validation_predictions", row["flags"])
        self.assertIn("validation_mse_at_or_above_validation_target_mean", row["flags"])
        self.assertIsNone(result["arm_summaries"]["mean"]["metrics"]["valid/spearman"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
