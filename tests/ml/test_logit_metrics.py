"""Classification metrics must not depend on how slides are split into batches."""

from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from sklearn import metrics as sk
from torch.utils.data import DataLoader
from torchmetrics.classification import BinaryAUROC, BinaryF1Score

from ml.data.datamodule import mil_collate
from ml.metrics import thresholded_f1


CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SIGN_AUROC = "+ml.metrics.sign_auroc._target_=ml.metrics.regression.IndexSignAUROC"
CASES = {
    "type": ("ml/train_mil_embeddings", ()),
    "both": ("ml/train_mil_embeddings_joint", ()),
    "index": ("ml/train_mil_embeddings_regression", (SIGN_AUROC,)),
}


def cohort():
    """Logits on both sides of [0, 1], where torchmetrics changes its reading."""
    rng = np.random.default_rng(0)
    index = rng.uniform(-1, 1, 60).astype(np.float32)
    logits = (index + rng.normal(0.2, 0.9, 60)).astype(np.float32)
    inside = (logits >= 0) & (logits <= 1)
    assert 10 < inside.sum() < 50 and (logits < 0).any() and (logits > 1).any()
    return logits, index


def expected_metrics(logits, index):
    labels, called = index >= 0, logits >= 0
    classes = {
        "accuracy": sk.accuracy_score(labels, called),
        "auroc": sk.roc_auc_score(labels, logits),
        "f1": sk.f1_score(labels, called),
        "precision": sk.precision_score(labels, called),
        "recall": sk.recall_score(labels, called),
        "specificity": sk.recall_score(~labels, ~called),
    }
    errors = {
        "mae": np.abs(logits - index).mean(),
        "mse": ((logits - index) ** 2).mean(),
    }
    named = {
        f"{prefix}{name}": value
        for prefix in ("", "joint_", "thresholded_", "sign_")
        for name, value in classes.items()
    }
    return named | errors | {"joint_mse": errors["mse"]}


def compose_config(experiment, *overrides):
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        return compose(
            config_name="ml",
            overrides=[f"+experiment={experiment}", "seed=0", *overrides],
        )


@pytest.mark.parametrize("stage", ["valid", "test"])
@pytest.mark.parametrize("mode", CASES)
def test_logged_metrics_match_the_full_batch(mode, stage):
    experiment, overrides = CASES[mode]
    config = compose_config(experiment, "feature_dim=1", *overrides)
    assert config.datamodule.batch_size == 1
    module = instantiate(config.ml)
    with torch.no_grad():
        module.head.linear.weight.fill_(1)

    logits, index = cohort()
    targets = {"type": [index >= 0], "index": [index], "both": [index >= 0, index]}
    labels = torch.tensor(np.stack(targets[mode], axis=1), dtype=torch.float32)
    samples = [
        (torch.tensor([[logit]]), label, {"slide_id": str(i)})
        for i, (logit, label) in enumerate(zip(logits, labels, strict=True))
    ]
    trainer = pl.Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    run = trainer.validate if stage == "valid" else trainer.test
    expected = expected_metrics(logits, index)
    scores = torch.tensor(logits)[:, None].expand(-1, labels.shape[1])
    expected["loss"] = float(module.loss(scores, labels))
    for batch_size in (1, len(samples)):
        loader = DataLoader(samples, batch_size=batch_size, collate_fn=mil_collate)
        (logged,) = run(module, loader, verbose=False)
        names = {name.removeprefix(f"{stage}/") for name in logged}
        assert names == {*config.ml.metrics, "loss"}
        for name in names:
            assert logged[f"{stage}/{name}"] == pytest.approx(
                expected[name], abs=1e-5
            ), name


@pytest.mark.parametrize("mode", CASES)
def test_epoch_selection_uses_the_loss_only(mode):
    config = compose_config(CASES[mode][0])
    callbacks = config.trainer.callbacks
    assert callbacks.model_checkpoint.monitor == "valid/loss"
    assert callbacks.early_stopping.monitor == "valid/loss"
    assert config.ml.lr_scheduler.monitor == "valid/loss"


def test_july_metrics_were_wrong_at_batch_size_one():
    logits, index = map(torch.tensor, cohort())
    labels = (index >= 0).long()
    for metric in (BinaryF1Score(), BinaryAUROC()):
        full = metric(logits, labels)
        metric.reset()
        for logit, label in zip(logits, labels, strict=True):
            metric.update(logit[None], label[None])
        assert metric.compute() < full - 0.01

    # The July joint F1 also thresholded the 0/1 labels at 0, so all were positive.
    called = float((logits >= 0).float().mean())
    july_joint = thresholded_f1(threshold=0.0)
    july_joint.update(logits, labels.float())
    assert float(july_joint.compute()) == pytest.approx(2 * called / (1 + called))
