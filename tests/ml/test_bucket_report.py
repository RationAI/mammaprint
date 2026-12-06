"""Semantic and failure-path tests; synthetic data only, no network or images."""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import yaml

from scripts.ml.bucket_report.builder import (
    build_report,
    load_config,
    make_groups,
    prepare_cases,
)
from scripts.ml.build_bucket_report import main


CONFIG = Path(__file__).resolve().parents[2] / "configs/reports/regression_buckets.yaml"
CLASSIFICATION_CONFIG = CONFIG.with_name("classification_buckets.yaml")


def row(slide="a", recorded=-0.5, predicted=-0.1, **extra):
    return {
        "slide_id": slide,
        "record_num": "same-record",
        "mammaprint_index": recorded,
        "prediction_raw/mammaprint_index": predicted,
        "status": "ok",
        "viewer_url": f"https://example.org/view#%7B%22slide%22%3A%22{slide}%22%7D",
        "viewer_status": "ok",
        "overlay_status": "ok",
        **extra,
    }


class BucketReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.input = self.root / "input"
        self.input.mkdir()
        self.output = self.root / "review"
        self.config = load_config(CONFIG)

    def save(self, rows, manifest=None):
        pd.DataFrame(rows).to_parquet(self.input / "slides.parquet", index=False)
        if manifest is not None:
            (self.input / "manifest.json").write_text(json.dumps(manifest))

    def build(self, **kwargs):
        return build_report(self.input, CONFIG, self.output, **kwargs)

    def test_boundary_values_go_into_lower_inclusive_bins_and_zero_is_positive(self):
        values = [-0.3, -0.1, 0, 0.1, 0.3]
        cases, excluded = prepare_cases(
            pd.DataFrame([row(str(i), x, x) for i, x in enumerate(values)]), self.config
        )
        groups = make_groups(cases, self.config)
        self.assertEqual(excluded, [])
        for i, case in enumerate(cases):
            self.assertEqual(case["index_bucket"], f"index-{i + 1}-{i + 1}")
            self.assertEqual(case["same_class"], True)
        self.assertTrue(cases[2]["recorded_positive"])
        for spec in groups.values():
            self.assertEqual(sum(cell["count"] for cell in spec["cells"]), 5)

    def test_custom_threshold_controls_class_and_grid(self):
        config = copy.deepcopy(self.config)
        config["class_threshold"] = 0.1
        cases, _ = prepare_cases(
            pd.DataFrame([row(recorded=0.09, predicted=0.1)]), config
        )
        make_groups(cases, config)
        self.assertFalse(cases[0]["same_class"])
        self.assertEqual(cases[0]["class_bucket"], "class-0-1")

    def test_classification_groups_binary_labels_and_probability_endpoints(self):
        config = load_config(CLASSIFICATION_CONFIG)
        columns = config["columns"]
        frame = pd.DataFrame(
            [
                {
                    columns["slide_id"]: slide,
                    columns["recorded"]: recorded,
                    columns["predicted"]: score,
                }
                for slide, recorded, score in [
                    ("b-at-zero", 0, 0),
                    ("a-at-one", 1, 1),
                    ("b-at-cutoff", 0, 0.5),
                    ("a-at-zero", 1, 0),
                    ("logit-instead-of-probability", 1, 1.5),
                    ("invalid-label", 0.75, 0.9),
                ]
            ]
        )
        cases, excluded = prepare_cases(frame, config)
        groups = make_groups(cases, config)
        by_id = {case["slide_id"]: case for case in cases}
        self.assertEqual(groups["index"]["y"], ["Luminal B", "Luminal A"])
        self.assertEqual(len(groups["index"]["cells"]), 12)
        self.assertEqual(by_id["b-at-zero"]["index_bucket"], "index-0-0")
        self.assertEqual(by_id["a-at-one"]["index_bucket"], "index-1-5")
        self.assertEqual(by_id["b-at-cutoff"]["class_bucket"], "class-0-1")
        self.assertEqual(by_id["a-at-zero"]["absolute_error"], 1)
        self.assertEqual(by_id["a-at-zero"]["error_bucket"], "error-9-1")
        self.assertEqual(groups["error"]["y"][-1], "[0.9, 1]")
        self.assertEqual(
            [case["reasons"] for case in excluded],
            [
                ["predicted_probability_out_of_range"],
                ["recorded_label_not_binary"],
            ],
        )

    def test_same_class_large_error_and_small_flip_are_distinguished(self):
        self.save(
            [row("large", -0.9, -0.01), row("small", -0.02, 0.03), row("tail", -5, 5)]
        )
        result = self.build()
        data = json.loads((self.output / "bucket-data.json").read_text())
        lookup = {item["slide_id"]: item for item in data["cases"]}
        self.assertTrue(lookup["large"]["same_class"])
        self.assertFalse(lookup["small"]["same_class"])
        self.assertEqual(lookup["tail"]["error_bucket"], "error-9-1")
        self.assertEqual(result["included_slides"], 3)
        self.assertAlmostEqual(result["overall_mae"], (0.89 + 0.05 + 10) / 3)
        self.assertTrue(result["weighted_mae_matches_each_grouping"])

    def test_failed_missing_and_nonfinite_rows_are_explicitly_excluded(self):
        self.save(
            [
                row(),
                row("failed", status="failed"),
                row("missing", recorded=None),
                row("infinite", predicted=math.inf),
            ]
        )
        result = self.build()
        self.assertEqual((result["included_slides"], result["excluded_slides"]), (1, 3))
        exclusions = json.loads((self.output / "excluded-slides.json").read_text())
        self.assertEqual(
            {item["slide_id"] for item in exclusions}, {"failed", "missing", "infinite"}
        )

    def test_missing_heatmaps_do_not_remove_valid_predictions(self):
        original = row()["viewer_url"]
        self.save(
            [
                row(),
                row("unsafe", viewer_url="javascript:alert(1)"),
                row("broken", overlay_status="failed"),
                row("no-link", viewer_url=None),
            ]
        )
        result = self.build()
        cases = json.loads((self.output / "bucket-data.json").read_text())["cases"]
        self.assertEqual(result["included_slides"], 4)
        self.assertEqual(result["slides_without_heatmap_link"], 3)
        self.assertEqual(
            next(item for item in cases if item["slide_id"] == "a")["viewer_url"],
            original,
        )

    def test_duplicate_ids_rejected_even_on_failed_rows(self):
        self.save([row(), row(status="failed")])
        with self.assertRaisesRegex(ValueError, "unique"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_shared_record_ids_are_valid_separate_slides(self):
        self.save([row("a"), row("b")])
        self.assertEqual(self.build()["included_slides"], 2)

    def test_no_eligible_rows_and_missing_columns_fail(self):
        self.save([row(status="failed")])
        with self.assertRaisesRegex(ValueError, "No eligible"):
            self.build()
        pd.DataFrame([{"slide_id": "a"}]).to_parquet(self.input / "slides.parquet")
        with self.assertRaisesRegex(ValueError, "Missing required"):
            self.build()

    def test_config_rejects_ambiguous_threshold_and_incomplete_intervals(self):
        original = yaml.safe_load(CONFIG.read_text())
        changes = [
            {"class_threshold": 0.05},
            {"index_edges": [-1, 0, 1]},
            {"error_edges": [0, 0.1, 0.1, math.inf]},
            {"task": "bce"},
            {"index_labels": ["N"] * 6},
            {"clas_threshold": 0},
        ]
        for update in changes:
            with self.subTest(update=update):
                path = self.root / "bad.yaml"
                path.write_text(yaml.safe_dump({**original, **update}))
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_manifest_mae_and_remote_provenance_are_checked(self):
        self.save(
            [row()],
            {
                "explanation_run_id": "right",
                "explanation_experiment_id": "7",
                "cohort_metrics": {"regression_mae": 0.9},
            },
        )
        with self.assertRaisesRegex(ValueError, "differs from manifest"):
            self.build()
        with self.assertRaisesRegex(ValueError, "requested explanation run"):
            self.build(expected_run_id="wrong")
        with self.assertRaisesRegex(ValueError, "requested experiment"):
            self.build(expected_experiment_id="8")

    def test_manifest_mae_not_compared_to_reduced_numeric_cohort(self):
        self.save(
            [row(), row("missing", recorded=None)],
            {"cohort_metrics": {"regression_mae": 0.9}},
        )
        self.assertEqual(self.build()["manifest_mae_check"], "different_cohort")

    def test_selected_list_preserves_notes_and_rejects_unknown_or_excluded_ids(self):
        self.save([row(), row("failed", status="failed")])
        picks = self.root / "picks.json"
        note = '</script><script>window.injected = true</script> & "notes"'
        picks.write_text(json.dumps([{"slide_id": "a", "note": note}]))
        self.build(selected_path=picks)
        document = (self.output / "index.html").read_text()
        self.assertNotIn(note, document)
        self.assertIn("\\u003c/script>", document)
        self.assertEqual(
            json.loads((self.output / "bucket-data.json").read_text())[
                "selected_cases"
            ][0]["note"],
            note,
        )
        for slide in ("unknown", "failed"):
            picks.write_text(json.dumps([{"slide_id": slide, "note": "review"}]))
            with self.assertRaisesRegex(ValueError, "Unknown, excluded"):
                self.build(selected_path=picks, force=True)

    def test_existing_output_requires_force_and_unrelated_files_are_preserved(self):
        self.save([row()])
        self.build()
        sentinel = self.output / "unrelated.txt"
        sentinel.write_text("keep")
        with self.assertRaisesRegex(ValueError, "--force"):
            self.build()
        self.build(force=True)
        self.assertEqual(sentinel.read_text(), "keep")
        with self.assertRaisesRegex(ValueError, "differ from"):
            build_report(self.input, CONFIG, self.input, force=True)

    def test_remote_mode_downloads_only_two_metadata_artifacts_and_never_writes_mlflow(
        self,
    ):
        self.save(
            [row()], {"explanation_run_id": "run", "explanation_experiment_id": "7"}
        )
        calls = []
        input_dir = self.input

        class Client:
            def __init__(self, *, tracking_uri):
                self.uri = tracking_uri

            def get_run(self, run_id):
                calls.append(("get", run_id))
                return SimpleNamespace(
                    info=SimpleNamespace(run_id=run_id, experiment_id="7")
                )

            def download_artifacts(self, run_id, path, destination):
                calls.append(("download", run_id, path))
                return str(input_dir / path.rsplit("/", 1)[-1])

        with patch.dict(
            "sys.modules", {"mlflow": SimpleNamespace(MlflowClient=Client)}
        ):
            self.assertEqual(
                main(
                    [
                        "--run-id",
                        "run",
                        "--tracking-uri",
                        "https://example.org",
                        "--output",
                        str(self.output),
                    ]
                ),
                0,
            )
        self.assertEqual(
            calls,
            [
                ("get", "run"),
                ("download", "run", "explanations/slides.parquet"),
                ("download", "run", "explanations/manifest.json"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
