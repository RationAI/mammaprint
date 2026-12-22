"""The stale-checkpoint guard of ``ml.resume_test``."""

import sys
from types import SimpleNamespace

import pytest
import torch
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from ml import resume_test


SCORES = [0.3, 0.2, 0.1, 0.4]


class Module(LightningModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def training_step(self, batch, batch_idx):
        return self.weight.square()

    def validation_step(self, batch, batch_idx):
        self.log("valid/score", SCORES[self.current_epoch], batch_size=1)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


@pytest.fixture(scope="module", params=["min", "max"])
def fit(request, tmp_path_factory):
    """Keep every epoch's checkpoint, as Lightning writes it."""
    root = tmp_path_factory.mktemp(request.param)
    callback = ModelCheckpoint(
        dirpath=root,
        filename="{epoch}",
        monitor="valid/score",
        mode=request.param,
        save_top_k=-1,
    )
    data = DataLoader(torch.ones(1, 1))
    Trainer(
        accelerator="cpu",
        max_epochs=len(SCORES),
        logger=False,
        callbacks=[callback],
        num_sanity_val_steps=0,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).fit(Module(), data, data)
    best = SCORES.index(min(SCORES) if request.param == "min" else max(SCORES))
    return root, best


class Client:
    """An MLflow run whose ``best`` artifact is the given file."""

    def __init__(self, checkpoint, scores=SCORES):
        self.checkpoint = checkpoint
        self.scores = scores
        self.logged = []

    def get_metric_history(self, run_id, key):
        assert key == "valid/score"
        # MLflow returns the float32 value that Lightning logged.
        return [SimpleNamespace(value=torch.tensor(s).item()) for s in self.scores]

    def list_artifacts(self, run_id, path=None):
        names = [resume_test.BEST_CKPT_ARTIFACT] if path else ["console.log"]
        return [SimpleNamespace(path=name) for name in names]

    def download_artifacts(self, run_id, path, dst):
        if path == resume_test.BEST_CKPT_ARTIFACT:
            return str(self.checkpoint)
        return __file__

    def log_text(self, run_id, text, path):
        self.logged.append(path)


def test_only_the_best_epoch_passes(fit):
    root, best = fit
    for epoch in range(len(SCORES)):
        checkpoint = root / f"epoch={epoch}.ckpt"
        client = Client(checkpoint)
        if epoch == best:
            resume_test.verify_best_checkpoint(client, "run", str(checkpoint))
        else:
            with pytest.raises(SystemExit, match=f"stale. It holds epoch {epoch} "):
                resume_test.verify_best_checkpoint(client, "run", str(checkpoint))


def test_unverifiable_checkpoint_stops(fit, tmp_path):
    root, best = fit
    checkpoint = root / f"epoch={best}.ckpt"
    for scores in ([], [float("nan")]):
        with pytest.raises(SystemExit, match="cannot verify"):
            resume_test.verify_best_checkpoint(
                Client(checkpoint, scores), "run", str(checkpoint)
            )
    bare = tmp_path / "bare.ckpt"
    torch.save({"epoch": 0, "state_dict": {}}, bare)
    with pytest.raises(SystemExit, match="cannot verify"):
        resume_test.verify_best_checkpoint(Client(bare), "run", str(bare))


def test_main_replays_the_best_and_leaves_a_stale_run_untouched(fit, monkeypatch):
    root, best = fit
    commands = []

    def run(command):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(resume_test.subprocess, "run", run)
    monkeypatch.setattr(
        sys, "argv", ["resume_test", "--run-id", "run", "--override", "a=b"]
    )

    stale = Client(root / "epoch=0.ckpt")
    monkeypatch.setattr(resume_test, "_client", lambda uri: stale)
    with pytest.raises(SystemExit, match="stale"):
        resume_test.main()
    assert commands == [] and stale.logged == []

    good = Client(root / f"epoch={best}.ckpt")
    monkeypatch.setattr(resume_test, "_client", lambda uri: good)
    assert resume_test.main() == 0
    assert f"checkpoint={good.checkpoint}" in commands[0]
    assert good.logged == [resume_test.CONSOLE_LOG_BACKUP]
