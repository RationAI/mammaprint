import csv

import numpy as np
import pytest

from scripts.ml import evaluate_agent_attention_oof as oof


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
        oof, "slide_mean", lambda p: np.array([coordinates[p.stem], 1.0])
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
