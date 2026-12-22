"""Offline tests for the scaled E661 aggregate. No encoder is trained here."""

import json

import numpy as np
import pytest

from scripts.ml import run_e661_encoder_delta as e661
from scripts.ml import run_e661_scaled_aggregate as scaled
from tests.e563_fixtures import SLIDE_PREFIX, development


TRAIN, VAL = 400, 100


@pytest.fixture
def folds(tmp_path, monkeypatch):
    """Write five fold files whose change is ``strength * hidden signal + noise``."""
    hidden = 0.25 * np.random.default_rng(3).choice([-1.0, 1.0], TRAIN + VAL)
    dev = development(train=TRAIN, val=VAL, extra=hidden)
    for module in (e661, scaled):
        monkeypatch.setattr(module, "load_development", lambda config: dev)

    def write(strength, noise=0.002, seed=0):
        rng = np.random.default_rng(seed)
        change = strength * hidden + noise * rng.normal(size=TRAIN + VAL)
        for fold in e661.FOLDS:
            held = np.flatnonzero(dev.folds == fold)
            np.savez(
                tmp_path / f"lora-fold{fold}.private.npz",
                held_ids=dev.ids[held], held=change[held],
                val_ids=dev.ids[dev.val], val=change[dev.val],
            )  # fmt: skip
            run = {"fold": fold, "best_epoch": 1, "held_residual_correlation": {}}
            (tmp_path / f"lora-fold{fold}.json").write_text(json.dumps(run))
        return change

    return dev, write, tmp_path


def test_scaling_recovers_a_change_that_is_too_small(folds):
    dev, write, out = folds
    change = write(strength=0.01)
    result = scaled.run({}, out)
    train = result["scaled"]["grouped_oof_1428"]
    plain = result["unscaled"]["grouped_oof_1428"]
    assert train["go"]
    assert train["contrast"]["delta_auroc"] > 5 * plain["contrast"]["delta_auroc"]
    later = result["scaled_without_pilot_fold"]
    assert later["go"] and later["candidate"] != train["candidate"]
    # The unscaled part is still the originally planned aggregate.
    assert plain == json.loads((out / "aggregate.json").read_text())["grouped_oof_1428"]
    assert SLIDE_PREFIX not in (out / "scaled-aggregate.json").read_text()
    # Fold 1's factor is the least-squares slope over the other folds only.
    rows = np.flatnonzero(dev.folds > 1)
    residual = (dev.target[dev.train] - dev.scores["grouped_oof_1428"])[rows]
    slope = np.linalg.lstsq(change[rows, None], residual, rcond=None)[0][0]
    assert np.isclose(result["scale_factors"]["1"], slope)


def test_noise_does_not_pass(folds):
    _, write, out = folds
    for seed in range(3):
        write(strength=0.0, seed=seed)
        assert not scaled.run({}, out)["scaled"]["grouped_oof_1428"]["go"]


def test_harmful_or_absent_change_returns_the_baseline(folds):
    _, write, out = folds
    for strength in (-0.01, 0.0):
        write(strength=strength, noise=0.0)
        result = scaled.run({}, out)
        assert set(result["scale_factors"].values()) == {0.0}
        assert result["scaled"]["grouped_oof_1428"]["contrast"]["delta_auroc"] == 0


def test_a_missing_fold_is_refused(folds):
    _, write, out = folds
    write(strength=0.01)
    (out / "lora-fold4.private.npz").unlink()
    with pytest.raises(FileNotFoundError):
        scaled.run({}, out)
