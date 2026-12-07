import base64
import gzip
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

from scripts.ml import e529_l3_readiness as inventory
from scripts.ml import l3_a40_efficacy as fit
from scripts.ml import l3_a40_pilot_configs as config
from scripts.ml import l3_a40_pilot_stage as stage
from scripts.ml import l3_a40_pilot_telemetry as telemetry
from scripts.ml import render_e530_l3_a40_pilot_job as pilot
from scripts.ml import render_l3_a40_efficacy_job as renderer
from scripts.ml.l3_a40_pilot_inputs import PilotInputError


ROOT = Path(__file__).resolve().parents[1]


def test_six_resolved_configs_fixed_order_timeout_and_scope():
    paths = (Path("/stage"), Path("/admitted"), "f" * 64, Path("/out"))
    config_dir = ROOT / "configs"
    commands = fit.commands_for(
        config_dir, paths, lambda argv: config.resolve(config_dir, argv[2:])
    )
    expected_order = [
        "seed-0-pe-zero",
        "seed-0-pe-point-one",
        "seed-1-pe-point-one",
        "seed-1-pe-zero",
        "seed-2-pe-zero",
        "seed-2-pe-point-one",
    ]
    assert list(commands) == expected_order
    spec = fit.batch_spec(commands)
    assert spec["max_parallel"] == 1
    assert [run["id"] for run in spec["runs"]] == expected_order
    for run in spec["runs"]:
        assert run["argv"][:4] == [
            "timeout",
            "--signal=TERM",
            "--kill-after=30s",
            "17100s",
        ]
        cfg = config.resolve(config_dir, commands[run["id"]][2:])
        assert cfg["logger"]["artifact_location"] == (
            "file:///training-scratch/pilot-work/mlflow-artifacts"
        )
        assert cfg["logger"]["tracking_uri"] == config.TRACKING_URI
        assert cfg["trainer"]["max_epochs"] == 30
        assert cfg["seed"] == int(run["id"][5])
        assert cfg["seed"] == cfg["datamodule"]["train_seed"]

    def drift(argv):
        cfg = config.resolve(config_dir, argv[2:])
        cfg["ml"]["optimizer"]["lr"] = 0.02
        return cfg

    with pytest.raises(PilotInputError, match="resolved efficacy fit differs"):
        fit.commands_for(config_dir, paths, drift)


def test_stage_requires_e530_whole_file_fingerprint():
    receipt = {
        "status": "verified_staged_metadata",
        "staged_bytes": 48_687_409_957,
        "whole_file_fingerprints_sha256": fit.FINGERPRINT,
    }
    assert fit.verified_stage(receipt) == receipt
    with pytest.raises(PilotInputError, match="staged L3 bytes"):
        fit.verified_stage(receipt | {"whole_file_fingerprints_sha256": "0" * 64})
    with pytest.raises(PilotInputError, match="staged L3 bytes"):
        fit.verified_stage(receipt | {"staged_bytes": stage.EXPECTED_BYTES - 1})


class Tiny(LightningModule):
    def __init__(self, losses, mses):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)
        self.losses = losses
        self.mses = mses

    def training_step(self, batch, idx):
        x, y = batch
        return (self.layer(x) - y).square().mean()

    def validation_step(self, batch, idx):
        self.log(
            "valid/loss", self.losses[min(self.current_epoch, len(self.losses) - 1)]
        )
        self.log("valid/mse", self.mses[min(self.current_epoch, len(self.mses) - 1)])
        self.log("valid/mae", float(self.current_epoch) + 0.25)
        self.log("valid/spearman", float("nan"))

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters())


@pytest.fixture
def locked_run(tmp_path, monkeypatch):
    previous = (
        torch.get_default_dtype(),
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    monkeypatch.setenv("TRAIN_RUN_DIR", str(tmp_path))
    monkeypatch.setitem(inventory.SPLITS, "train", ("fixture", 2))
    monkeypatch.setitem(inventory.SPLITS, "val", ("fixture", 1))
    monkeypatch.setattr(
        telemetry, "ACTIVE", SimpleNamespace(set_phase=lambda phase: None)
    )
    telemetry.configure_pure_fp32()
    yield tmp_path
    dtype, precision, matmul_tf32, cudnn_tf32 = previous
    torch.set_default_dtype(dtype)
    torch.set_float32_matmul_precision(precision)
    torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
    torch.backends.cudnn.allow_tf32 = cudnn_tf32


def run_tiny_fit(
    run_dir, losses, *, mses=(1.0,), val_batches=1, checkpoint_type=ModelCheckpoint
):
    def loader(count):
        return DataLoader(
            TensorDataset(torch.zeros(count, 1), torch.ones(count, 1)), batch_size=1
        )

    checkpoint = checkpoint_type(
        dirpath=run_dir / "checkpoints",
        monitor="valid/loss",
        mode="min",
        save_top_k=1,
        filename="best",
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=fit.MAX_EPOCHS,
        num_sanity_val_steps=0,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[
            fit.ComparisonCallback(),
            EarlyStopping(monitor="valid/loss", mode="min", patience=10),
            checkpoint,
        ],
    )
    trainer.fit(Tiny(losses, mses), loader(2), loader(val_batches))
    receipt = json.loads((run_dir / "epoch-receipt.json").read_bytes())
    ckpt = run_dir / "checkpoints/best.ckpt"
    assert sorted(ckpt.parent.glob("*.ckpt")) == [ckpt]
    assert receipt["checkpoint_sha256"] == sha256(ckpt.read_bytes()).hexdigest()
    # A test fixture owns this file. The production worker verifies the fit's
    # selected step while the callback is available and hashes the file.
    saved = torch.load(ckpt, weights_only=False)
    assert saved["global_step"] == receipt["selected"]["global_step"]
    assert saved["epoch"] + 1 == receipt["selected"]["epoch"]
    assert all(
        row["optimizer_updates"] == 2 and row["validation_batches"] == 1
        for row in receipt["epochs"]
    )
    return receipt


def test_native_first_tied_checkpoint_matches_its_metrics_at_cap(
    locked_run, monkeypatch
):
    monkeypatch.setattr(fit, "MAX_EPOCHS", 4)
    receipt = run_tiny_fit(
        locked_run, [3.0, 1.0, 1.0, 2.0], mses=[3.0, 2.0, 2.5, 0.125]
    )
    assert receipt["completed_epochs"] == 4
    assert receipt["reached_epoch_cap"] and not receipt["selected_epoch_at_cap"]
    assert not receipt["patience_exhausted"]
    assert receipt["selected"]["epoch"] == 2
    assert receipt["selected"]["global_step"] == 4
    assert receipt["selected"]["validation_loss"] == 1.0
    assert receipt["selected"]["validation_mse"] == 2.0
    assert min(receipt["epochs"], key=lambda row: row["validation_mse"])["epoch"] == 4
    assert receipt["selected"]["validation_mae"] == 1.25
    assert receipt["selected"]["validation_spearman"] is None


def test_native_early_stopping_reaches_the_fixed_patience(locked_run):
    receipt = run_tiny_fit(locked_run, [1.0])
    assert receipt["completed_epochs"] == 11
    assert receipt["patience_exhausted"] and not receipt["reached_epoch_cap"]
    assert receipt["selected"]["epoch"] == 1


def test_short_epoch_fails_closed(locked_run):
    with pytest.raises(PilotInputError, match="exact train and validation counts"):
        run_tiny_fit(locked_run, [1.0], val_batches=2)
    assert not (locked_run / "epoch-receipt.json").exists()


@pytest.mark.parametrize(
    ("losses", "mses"), [([float("nan")], [1.0]), ([1.0], [float("inf")])]
)
def test_nonfinite_loss_or_logged_mse_fails_closed(locked_run, losses, mses):
    with pytest.raises(PilotInputError, match="nonfinite L3 loss"):
        run_tiny_fit(locked_run, losses, mses=mses)
    assert not (locked_run / "epoch-receipt.json").exists()


def test_checkpoint_step_mismatch_fails_closed(locked_run, monkeypatch):
    class WrongStep(ModelCheckpoint):
        def _save_checkpoint(self, trainer, filepath):
            super()._save_checkpoint(trainer, filepath)
            self._last_global_step_saved += 1

    monkeypatch.setattr(fit, "MAX_EPOCHS", 1)
    with pytest.raises(PilotInputError, match="checkpoint disagrees"):
        run_tiny_fit(locked_run, [1.0], checkpoint_type=WrongStep)
    assert not (locked_run / "epoch-receipt.json").exists()


def test_paired_aggregate_requires_every_fit_same_runtime_and_gpu_gate():
    runtime = dict.fromkeys(telemetry.RUNTIME_FIELDS)
    runtime["fp32_policy"] = telemetry.FP32_POLICY
    runtime["device_uuid_sha256"] = "a" * 64
    receipts = {
        fit.fit_id(seed, arm): {
            "runtime": runtime,
            "within_80_percent": True,
            "precision_boundary_checks": sorted(telemetry.PRECISION_BOUNDARIES),
            "selected": {
                "validation_mae": 0.2 - config.ARMS[arm] * seed / 10,
                "validation_mse": 0.1 - config.ARMS[arm] * seed / 10,
            },
        }
        for seed, arm in fit.FIT_ORDER
    }
    key = "seed-2-pe-zero"
    results = fit.paired_results(receipts, 0)
    assert results["validation_mae"]["by_seed"] == pytest.approx([0, -0.01, -0.02])
    assert results["validation_mse"]["mean"] == pytest.approx(-0.01)
    assert fit.paired_results(receipts, 124) is None
    assert fit.paired_results(receipts | {key: {"status": "incomplete"}}, 0) is None
    assert (
        fit.paired_results(
            receipts | {key: receipts[key] | {"within_80_percent": False}}, 0
        )
        is None
    )
    assert (
        fit.paired_results(
            receipts | {key: receipts[key] | {"runtime": runtime | {"cudnn": 0}}}, 0
        )
        is None
    )


def test_new_manifest_embeds_only_runner_beyond_the_exact_e530_files():
    original = pilot.render()
    original_file = (
        ROOT / "outputs/experiment-overview/evidence/e530-l3-a40-pilot.job.json"
    )
    assert renderer.rendered_bytes(original) == original_file.read_bytes()
    manifest, scope = renderer.render()
    assert (
        sha256(renderer.rendered_bytes(manifest)).hexdigest()
        == scope["manifest_sha256"]
    )
    assert manifest["spec"]["activeDeadlineSeconds"] == 115_200
    assert manifest["spec"]["backoffLimit"] == 0
    pod = manifest["spec"]["template"]["spec"]
    original_pod = original["spec"]["template"]["spec"]
    assert pod["volumes"] == original_pod["volumes"]
    assert pod["automountServiceAccountToken"] is False
    for kind in ("initContainers", "containers"):
        (container,) = pod[kind]
        (base_container,) = original_pod[kind]
        for fixed in ("image", "resources", "volumeMounts", "securityContext"):
            assert container[fixed] == base_container[fixed]
        assert {"name": "MLFLOW_DISABLE_TELEMETRY", "value": "true"} in container["env"]
        subprocess.run(
            ["bash", "-n"], input=container["args"][0], text=True, check=True
        )
    assert not any("valueFrom" in env for env in pod["containers"][0]["env"])

    def unpack(spec):
        env = next(
            env
            for env in spec["initContainers"][0]["env"]
            if env["name"] == renderer.PAYLOAD_KEY
        )
        raw = base64.b64decode(env["value"], validate=True)
        return raw, json.loads(gzip.decompress(raw))

    raw, decoded = unpack(pod)
    _, originals = unpack(original_pod)
    added_path = "scripts/ml/l3_a40_efficacy.py"
    assert decoded == originals | {added_path: (ROOT / added_path).read_text()}
    assert (
        scope["provenance"][pilot.PREFIX + "payload-sha256"] == sha256(raw).hexdigest()
    )
    assert f"{fit.MODULE} stage" in pod["initContainers"][0]["args"][0]
    assert f"-m {fit.MODULE}" in pod["containers"][0]["args"][0]
    assert scope["whole_file_fingerprints_sha256"] == fit.FINGERPRINT
    assert scope["mlflow_usage_telemetry"] is False
    assert scope["epoch_metrics"] == [
        "valid/loss",
        "valid/mse",
        "valid/mae",
        "valid/spearman",
    ]
    assert (
        scope["checkpoint_rule"] == "first minimum valid/loss, one checkpoint per fit"
    )
