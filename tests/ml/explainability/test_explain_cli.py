"""Small, offline tests for the explanation command interface."""

import argparse
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mlflow import MlflowClient
from rationai.mlkit.stream import StreamCapture

from ml.explain import (
    MLFLOW_CONSOLE_LOG,
    _effective_caller_overrides,
    _explanation_run_name,
    _log_slide_key_table,
    _mlflow_run_url,
    _MlflowConsoleLogger,
    build_parser,
)


class ExplainCliTest(unittest.TestCase):
    def test_console_logger_uses_standard_mlflow_artifact(self) -> None:
        client = Mock()
        logger = _MlflowConsoleLogger(client, "explanation-run")

        logger.log_stream("one line\n")

        client.log_text.assert_called_once_with(
            "explanation-run",
            "one line\n",
            MLFLOW_CONSOLE_LOG,
        )

    def test_console_logger_file_backed_mlflow_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            client = MlflowClient(tracking_uri=(root / "mlruns").as_uri())
            experiment_id = client.create_experiment("console-log-test")
            run = client.create_run(experiment_id)

            stream = io.StringIO()
            with StreamCapture(
                _MlflowConsoleLogger(client, run.info.run_id),
                streams=(stream,),
            ):
                stream.write("explanation started\n")

            downloaded = client.download_artifacts(
                run.info.run_id,
                MLFLOW_CONSOLE_LOG,
                str(root / "download"),
            )
            client.set_terminated(run.info.run_id)

            self.assertEqual(
                Path(downloaded).read_text(encoding="utf-8"),
                "explanation started\n",
            )

    def test_defaults_and_repeatable_filters(self) -> None:
        args = build_parser().parse_args(
            [
                "--checkpoint-uri",
                "model.ckpt",
                "--slide-id",
                "one",
                "--slide-id",
                "two",
                "--override",
                "explain.ig.steps=8",
            ]
        )
        self.assertEqual(args.split, "test")
        self.assertEqual(args.slide_id, ["one", "two"])
        self.assertEqual(
            args.xopat_ui_uri,
            "https://xopat.rationai.cloud.trusted.e-infra.cz/",
        )
        self.assertEqual(
            _effective_caller_overrides(args),
            ["explain.ig.steps=8", "explain.split=test"],
        )

    def test_split_is_always_an_effective_override(self) -> None:
        args = argparse.Namespace(override=[], split="val")
        self.assertEqual(_effective_caller_overrides(args), ["explain.split=val"])

    def test_builds_browser_url_independently_from_tracking_uri(self) -> None:
        self.assertEqual(
            _mlflow_run_url(
                "https://mlflow.example.org/base/#/old-route",
                "3",
                "run-id",
            ),
            "https://mlflow.example.org/base/#/experiments/3/runs/run-id",
        )
        self.assertIsNone(_mlflow_run_url(None, "3", "run-id"))
        with self.assertRaisesRegex(ValueError, "absolute HTTP"):
            _mlflow_run_url("mlflow.internal", "3", "run-id")

    def test_default_run_name_matches_pathologist_explanation_convention(self) -> None:
        bootstrap = SimpleNamespace(source_run_id="run-id", source_hash="abc")
        source_run = SimpleNamespace(
            data=SimpleNamespace(tags={"mlflow.runName": "MammaPrint MLP"})
        )
        self.assertEqual(
            _explanation_run_name(None, bootstrap, source_run),
            "🗣️ Explaining: MammaPrint MLP",
        )

    def test_logs_slide_key_csv_as_mlflow_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slide_keys.csv"
            path.write_text(
                "record_num,task,prediction_class\n0042,class,Luminal A\n",
                encoding="utf-8",
            )
            with patch("ml.explain.mlflow.log_table") as log_table:
                artifact = _log_slide_key_table(path, "explanations")

        self.assertEqual(artifact, "explanations/slide_keys.json")
        frame = log_table.call_args.args[0]
        self.assertEqual(frame.loc[0, "record_num"], "0042")
        self.assertEqual(
            log_table.call_args.kwargs["artifact_file"],
            "explanations/slide_keys.json",
        )


if __name__ == "__main__":
    unittest.main()
