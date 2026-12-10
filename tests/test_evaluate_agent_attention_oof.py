import csv
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.ml import evaluate_agent_attention_oof as oof


def test_common_capped_pass_keeps_full_predictions(tmp_path, monkeypatch):
    class MeanRegressor(torch.nn.Module):
        def forward(self, bag):
            return bag.mean().reshape(1), None

    marks = []
    for attempt in ("first", "second"):
        output = tmp_path / attempt
        output.mkdir()
        monkeypatch.setenv("TRAIN_RUN_DIR", str(output))
        checkpoint = str(output / "best.ckpt")
        trainer = SimpleNamespace(
            checkpoint_callback=SimpleNamespace(best_model_path=checkpoint),
            ckpt_path=checkpoint,
        )
        model = MeanRegressor()
        callback = oof.OuterPredictions(capped_tiles=3)
        callback.on_test_start(trainer, model)
        batch = [
            (
                torch.arange(20, dtype=torch.float32).reshape(-1, 1),
                None,
                {"slide_id": "big"},
            ),
            (torch.tensor([[2.0], [4.0]]), None, {"slide_id": "small"}),
        ]
        for bag, _, _ in batch:
            model(bag)
        callback.on_test_batch_end(trainer, model, None, batch, 0)
        callback.on_test_end(trainer, model)
        expected = {"big", "small"}
        full = oof.load_predictions(output / oof.FILENAME, expected)
        capped = oof.load_predictions(output / oof.CAPPED_FILENAME, expected)
        assert full == {"big": 9.5, "small": 3.0}
        assert capped["small"] == full["small"]
        marks.append(capped)
    assert marks[0] == marks[1]


def test_pooled_oof_binds_folds_and_rejects_duplicate_rows(tmp_path, monkeypatch):
    rows = [
        {"slide_id": f"slide-{fold}-{i}", "family": f"family-{fold}-{i}", "fold": fold}
        for fold in oof.FOLDS
        for i in range(4)
    ]
    target = np.tile([-0.7, -0.3, 0.3, 0.7], len(oof.FOLDS))
    folds = tmp_path / "folds"
    runs = tmp_path / "runs"
    for fold in oof.FOLDS:
        inner = oof.FOLDS[fold % len(oof.FOLDS)]
        for split in ("train", "val", "held"):
            (folds / f"fold-{fold}" / split).mkdir(parents=True)
        for row in rows:
            split = (
                "held"
                if row["fold"] == fold
                else "val"
                if row["fold"] == inner
                else "train"
            )
            (folds / f"fold-{fold}" / split / f"{row['slide_id']}.parquet").touch()
        for arm in oof.ARMS:
            directory = runs / f"{arm}-fold-{fold}"
            directory.mkdir(parents=True)
            with (directory / oof.FILENAME).open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("slide_id", "prediction"))
                writer.writerows(
                    (row["slide_id"], score)
                    for row, score in zip(rows, target, strict=True)
                    if row["fold"] == fold
                )
    coordinates = {
        row["slide_id"]: value for row, value in zip(rows, target, strict=True)
    }
    monkeypatch.setattr(
        oof, "slide_mean", lambda p, width: np.array([coordinates[p.stem], 1.0])
    )
    scores, selected, held = oof.held_predictions(folds, runs, rows, target)
    report = oof.summarize(rows, target, scores, held)
    assert len(selected) == 5
    assert report["slides"] == 20
    assert report["metrics"]["agent"]["index_mae"] == 0
    assert not report["primary_gate_passed"]
    path = runs / "agent-fold-1" / oof.FILENAME
    with path.open("a") as stream:
        stream.write("slide-1-0,-0.7\n")
    with pytest.raises(ValueError, match="sealed fold"):
        oof.held_predictions(folds, runs, rows, target)
