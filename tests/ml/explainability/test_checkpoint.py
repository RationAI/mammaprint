"""Offline tests for checkpoint/config recovery and explanation submission."""

from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch


if TYPE_CHECKING:
    import argparse

import torch
from mlflow import MlflowClient
from omegaconf import OmegaConf
from torch import nn

from ml.explainability.checkpoint import (
    CheckpointLoadError,
    CheckpointResolutionError,
    SourceConfigMismatchError,
    bootstrap_checkpoint,
    compose_training_config,
    filter_training_overrides,
    load_lightning_checkpoint,
    merge_overrides,
    parse_mlflow_artifact_uri,
    recover_hydra_overrides,
    resolve_checkpoint,
    stable_config_hash,
    validate_replayed_source_config,
)
from scripts.ml.submit_explain import (
    MLFLOW_UI_URI,
    MLFLOW_URI,
    XOPAT_UI_URI,
    build_job_spec,
    build_parser,
    kubernetes_job_name,
)
from scripts.ml.submit_explain import (
    main as submit_main,
)


RUN_ID = "0fe1255e52144bcebe13e1eb43c4072a"
REMOTE_URI = f"mlflow-artifacts:/3/{RUN_ID}/artifacts/checkpoints/best"


class FakeArtifactClient:
    """Copy pre-arranged artifacts to MLflow-style download destinations."""

    def __init__(self, artifacts: dict[str, Path]) -> None:
        self.artifacts = artifacts
        self.calls: list[tuple[str, str, str | None]] = []

    def download_artifacts(
        self, run_id: str, path: str, dst_path: str | None = None
    ) -> str:
        self.calls.append((run_id, path, dst_path))
        source = self.artifacts[path]
        destination = Path(dst_path or ".")
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / source.name
        shutil.copy2(source, target)
        return str(target)


class MlflowArtifactUriTest(unittest.TestCase):
    def test_parses_directory_and_checkpoint_uris(self) -> None:
        directory = parse_mlflow_artifact_uri(REMOTE_URI)
        self.assertEqual(directory.experiment_id, "3")
        self.assertEqual(directory.run_id, RUN_ID)
        self.assertEqual(directory.artifact_path, "checkpoints/best")

        checkpoint = parse_mlflow_artifact_uri(
            f"mlflow-artifacts:///{directory.experiment_id}/{RUN_ID}/"
            "artifacts/checkpoints/best/checkpoint.ckpt"
        )
        self.assertEqual(checkpoint.artifact_path, "checkpoints/best/checkpoint.ckpt")

    def test_rejects_malformed_or_unsafe_uri(self) -> None:
        invalid = (
            "https://server/checkpoint.ckpt",
            f"mlflow-artifacts://server/3/{RUN_ID}/artifacts/checkpoint.ckpt",
            f"mlflow-artifacts:/3/{RUN_ID}/models/checkpoint.ckpt",
            f"mlflow-artifacts:/3/{RUN_ID}/artifacts/../checkpoint.ckpt",
        )
        for uri in invalid:
            with self.subTest(uri=uri), self.assertRaises(ValueError):
                parse_mlflow_artifact_uri(uri)


class OverrideRecoveryTest(unittest.TestCase):
    def test_filters_runtime_values_and_caller_replaces_source_key(self) -> None:
        recovered = filter_training_overrides(
            (
                "+experiment=ml/train_mil_embeddings",
                "data/embedded=tissue_only/l3",
                "ml/head=linear",
                "mode=fit",
                "checkpoint=null",
                "test_after_fit=true",
                "+logger.run_id=source",
                "metadata.run_name=training",
                "hydra.run.dir=/tmp/source",
            )
        )
        self.assertEqual(
            recovered,
            (
                "+experiment=ml/train_mil_embeddings",
                "data/embedded=tissue_only/l3",
                "ml/head=linear",
            ),
        )
        self.assertEqual(
            merge_overrides(
                recovered,
                ("ml/head=mlp", "+explain.ig.steps=32", "ml/head=linear"),
            ),
            (
                "+experiment=ml/train_mil_embeddings",
                "data/embedded=tissue_only/l3",
                "+explain.ig.steps=32",
                "ml/head=linear",
            ),
        )

    def test_downloads_both_supported_hydra_shapes(self) -> None:
        for nested in (False, True):
            with self.subTest(nested=nested), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                hydra = root / "source.yaml"
                prefix = "hydra:\n  " if nested else ""
                hydra.write_text(
                    f"{prefix}overrides:\n"
                    f"{'    ' if nested else '  '}task:\n"
                    f"{'      ' if nested else '    '}- +experiment=demo\n"
                    f"{'      ' if nested else '    '}- mode=fit\n",
                    encoding="utf-8",
                )
                client = FakeArtifactClient({"configs/hydra.yaml": hydra})
                overrides, local_path = recover_hydra_overrides(
                    client, RUN_ID, root / "download"
                )
                self.assertEqual(overrides, ("+experiment=demo",))
                self.assertTrue(local_path.is_file())


class CheckpointBootstrapTest(unittest.TestCase):
    def _checkpoint(self, path: Path) -> None:
        torch.save(
            {
                "state_dict": nn.Linear(2, 1).state_dict(),
                "epoch": 4,
                "global_step": 19,
            },
            path,
        )

    def test_resolves_local_file_directory_and_file_uri(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            best = root / "best"
            best.mkdir()
            checkpoint = best / "checkpoint.ckpt"
            self._checkpoint(checkpoint)

            for source in (checkpoint, best, checkpoint.as_uri()):
                with self.subTest(source=source):
                    resolved = resolve_checkpoint(source, root / "unused")
                    self.assertEqual(resolved.path, checkpoint.resolve())
                    self.assertIsNone(resolved.source_run_id)

    def test_remote_directory_downloads_exact_file_and_recovers_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_checkpoint = root / "checkpoint.ckpt"
            self._checkpoint(source_checkpoint)
            source_hydra = root / "hydra.yaml"
            source_hydra.write_text(
                "overrides:\n"
                "  task:\n"
                "    - +experiment=ml/train_mil_embeddings\n"
                "    - ml/head=linear\n"
                "    - mode=fit\n",
                encoding="utf-8",
            )
            source_config = root / "config-resolved.yaml"
            source_config.write_text("feature_dim: 2\n", encoding="utf-8")
            client = FakeArtifactClient(
                {
                    "checkpoints/best/checkpoint.ckpt": source_checkpoint,
                    "configs/hydra.yaml": source_hydra,
                    "configs/config-resolved.yaml": source_config,
                }
            )

            bootstrap = bootstrap_checkpoint(
                REMOTE_URI,
                root / "bootstrap",
                caller_overrides=("ml/head=mlp",),
                client=client,
            )

            self.assertEqual(bootstrap.source_run_id, RUN_ID)
            self.assertEqual(bootstrap.caller_overrides, ("ml/head=mlp",))
            self.assertEqual(
                bootstrap.effective_overrides,
                ("+experiment=ml/train_mil_embeddings", "ml/head=mlp"),
            )
            self.assertEqual(len(bootstrap.checkpoint_sha256), 64)
            self.assertEqual(len(bootstrap.override_hash), 64)
            self.assertEqual(len(bootstrap.source_hash), 64)
            self.assertEqual(
                [call[1] for call in client.calls],
                [
                    "checkpoints/best/checkpoint.ckpt",
                    "configs/hydra.yaml",
                    "configs/config-resolved.yaml",
                ],
            )
            self.assertEqual(bootstrap.provenance()["source_run_id"], RUN_ID)
            self.assertEqual(
                bootstrap.provenance()["caller_overrides"], ["ml/head=mlp"]
            )

    def test_remote_uri_must_point_to_supported_checkpoint_location(self) -> None:
        uri = f"mlflow-artifacts:/3/{RUN_ID}/artifacts/checkpoints/epoch-4"
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaises(CheckpointResolutionError),
        ):
            resolve_checkpoint(uri, tmp, client=FakeArtifactClient({}))

    def test_local_bootstrap_uses_only_caller_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model.ckpt"
            self._checkpoint(checkpoint)
            bootstrap = bootstrap_checkpoint(
                checkpoint,
                root / "bootstrap",
                caller_overrides=("+experiment=demo",),
            )
            self.assertEqual(bootstrap.logged_overrides, ())
            self.assertEqual(bootstrap.caller_overrides, ("+experiment=demo",))
            self.assertEqual(bootstrap.effective_overrides, ("+experiment=demo",))
            self.assertIsNone(bootstrap.hydra_config_path)

    def test_file_backed_mlflow_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            client = MlflowClient(tracking_uri=(root / "mlruns").as_uri())
            experiment_id = client.create_experiment("explainability-test")
            run = client.create_run(experiment_id)
            source = root / "source"
            source.mkdir()
            checkpoint = source / "checkpoint.ckpt"
            hydra = source / "hydra.yaml"
            resolved = source / "config-resolved.yaml"
            self._checkpoint(checkpoint)
            hydra.write_text(
                "overrides:\n  task:\n    - +experiment=demo\n",
                encoding="utf-8",
            )
            resolved.write_text("seed: 7\nfeature_dim: 2\n", encoding="utf-8")
            client.log_artifact(
                run.info.run_id, checkpoint, artifact_path="checkpoints/best"
            )
            client.log_artifact(run.info.run_id, hydra, artifact_path="configs")
            client.log_artifact(run.info.run_id, resolved, artifact_path="configs")
            client.set_terminated(run.info.run_id)

            uri = (
                f"mlflow-artifacts:/{experiment_id}/{run.info.run_id}/artifacts/"
                "checkpoints/best"
            )
            bootstrap = bootstrap_checkpoint(
                uri,
                root / "download",
                caller_overrides=("explain.ig.steps=8",),
                client=client,
            )
            self.assertTrue(bootstrap.checkpoint_path.is_file())
            self.assertEqual(bootstrap.source_run_id, run.info.run_id)
            self.assertEqual(
                bootstrap.logged_overrides,
                ("+experiment=demo",),
            )
            self.assertEqual(
                bootstrap.caller_overrides,
                ("explain.ig.steps=8",),
            )
            self.assertEqual(len(bootstrap.source_config_sha256 or ""), 64)


class StrictCheckpointLoadTest(unittest.TestCase):
    def test_loads_exact_state_and_sets_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.ckpt"
            source = nn.Linear(2, 1)
            torch.save(
                {"state_dict": source.state_dict(), "epoch": 7, "global_step": 31},
                path,
            )
            target = nn.Linear(2, 1)
            target.train()

            info = load_lightning_checkpoint(target, path)

            self.assertFalse(target.training)
            self.assertEqual(info.state_dict_keys, 2)
            self.assertEqual(info.epoch, 7)
            self.assertEqual(info.global_step, 31)
            for expected, actual in zip(
                source.parameters(), target.parameters(), strict=True
            ):
                torch.testing.assert_close(expected, actual)

    def test_rejects_graph_mismatch_and_missing_state_dict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mismatch = root / "mismatch.ckpt"
            empty = root / "empty.ckpt"
            torch.save({"state_dict": nn.Linear(3, 1).state_dict()}, mismatch)
            torch.save({"epoch": 1}, empty)

            with self.assertRaisesRegex(CheckpointLoadError, "exactly match"):
                load_lightning_checkpoint(nn.Linear(2, 1), mismatch)
            with self.assertRaisesRegex(CheckpointLoadError, "state_dict"):
                load_lightning_checkpoint(nn.Linear(2, 1), empty)


class ConfigHashAndComposeTest(unittest.TestCase):
    def test_config_hash_is_mapping_order_independent(self) -> None:
        self.assertEqual(
            stable_config_hash({"b": 2, "a": [1]}),
            stable_config_hash({"a": [1], "b": 2}),
        )

    def test_compose_registers_training_random_seed_resolver(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            (config_dir / "minimal.yaml").write_text(
                "seed: ${random_seed:}\nvalue: 3\n", encoding="utf-8"
            )
            config = compose_training_config(
                (), config_dir=config_dir, config_name="minimal"
            )
            self.assertIsInstance(config.seed, int)
            self.assertEqual(config.value, 3)

    def test_source_config_validation_rejects_data_or_model_drift(self) -> None:
        critical = {
            "seed": 7,
            "label_mode": "type",
            "feature_dim": 4,
            "dataset": {"levels": {"3": {"uris": {"test": "source"}}}},
            "datamodule": {"test": {"split": "test"}},
            "ml": {
                "_target_": "ml.models.module.MammaprintModule",
                "encoder": {"_target_": "IdentityEncoder", "out_dim": 4},
                "aggregator": {"_target_": "MeanPool", "feature_dim": 4},
                "head": {"_target_": "LinearHead", "in_dim": 4, "out_dim": 1},
                "output_activation": {"_target_": "torch.nn.Identity"},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config-resolved.yaml"
            source = OmegaConf.create(critical)
            OmegaConf.save(source, path, resolve=True)
            self.assertEqual(len(validate_replayed_source_config(source, path)), 64)

            drifted = OmegaConf.create(critical)
            drifted.dataset.levels["3"].uris.test = "different"
            with self.assertRaisesRegex(SourceConfigMismatchError, "dataset"):
                validate_replayed_source_config(drifted, path)


class SubmitExplainTest(unittest.TestCase):
    def _args(self, *extra: str) -> argparse.Namespace:
        return build_parser().parse_args(("--checkpoint-uri", REMOTE_URI, *extra))

    def test_job_name_is_rfc1123_and_bounded(self) -> None:
        name = kubernetes_job_name(REMOTE_URI, "Pathologist Review / Cohort #1" * 5)
        self.assertLessEqual(len(name), 63)
        self.assertRegex(name, r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")

    def test_spec_uses_expected_resources_and_quotes_dynamic_arguments(self) -> None:
        spec = build_job_spec(
            self._args(
                "--slide-id",
                "slide with spaces",
                "--override",
                "explain.note=$(do-not-execute)",
                "--run-name",
                "Review run",
            )
        )
        self.assertEqual(spec.cpu, 16)
        self.assertEqual(spec.memory, "48Gi")
        self.assertEqual(spec.gpu, "H100")
        self.assertEqual(spec.storage, ("secure.DATA", "secure.PROJECTS"))
        command = spec.script[-1]
        self.assertIn("'slide with spaces'", command)
        self.assertIn("'explain.note=$(do-not-execute)'", command)
        self.assertIn(f"--tracking-uri {MLFLOW_URI}", command)
        self.assertIn(f"--mlflow-ui-uri {MLFLOW_UI_URI}", command)
        self.assertIn(f"--xopat-ui-uri {XOPAT_UI_URI}", command)
        self.assertIn(
            f"export MLFLOW_UI_URI={MLFLOW_UI_URI}",
            spec.script,
        )
        self.assertIn(
            f"export XOPAT_UI_URI={XOPAT_UI_URI}",
            spec.script,
        )

    def test_dry_run_does_not_submit(self) -> None:
        output = io.StringIO()
        with (
            patch("scripts.ml.submit_explain.submit") as submit_mock,
            redirect_stdout(output),
        ):
            return_code = submit_main(("--checkpoint-uri", REMOTE_URI, "--dry-run"))
        self.assertEqual(return_code, 0)
        self.assertIn('"job_name"', output.getvalue())
        submit_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
