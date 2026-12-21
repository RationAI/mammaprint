"""Offline tests for the E663 within-slide disagreement study."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ml import e595_ridge_core as core
from scripts.ml import run_e663_spatial_disagreement as e663
from scripts.ml.render_e663_spatial_disagreement_job import ENTRY, STAGES
from scripts.ml.render_magnification_mask_screen_jobs import ROOT
from tests.e563_fixtures import SLIDE_PREFIX, development
from tests.test_residual_jobs import check_isolated_import, check_job


def grid(columns, rows):
    y, x = np.mgrid[:rows, :columns]
    return np.column_stack((x.ravel(), y.ravel())) * 224


# ------------------------------------------------------------------ one slide


def test_parts_are_contiguous_quarters_and_ignore_tile_order():
    xy = grid(12, 4)
    parts = e663.spatial_parts(xy)
    assert sorted(np.concatenate(parts).tolist()) == list(range(48))
    assert [len(p) for p in parts] == [12] * 4
    halves = [np.concatenate(parts[:2]), np.concatenate(parts[2:])]
    left, right = sorted(halves, key=lambda p: xy[p, 0].mean())
    assert xy[left, 0].max() < xy[right, 0].min()  # cut across the long axis
    order = np.random.default_rng(0).permutation(48)
    shuffled = e663.spatial_parts(xy[order])
    assert {frozenset(order[p]) for p in shuffled} == {frozenset(p) for p in parts}


def test_a_gradient_exceeds_chance_and_noise_matches_it():
    xy = grid(40, 25)
    gradient = e663.disagreement(xy[:, 0] / xy[:, 0].max(), xy)
    assert gradient["half"] > 50 * gradient["half_chance"]
    rng = np.random.default_rng(1)
    noise = [e663.disagreement(rng.normal(size=1000), xy) for _ in range(400)]
    for part in ("half", "quarter"):
        observed = np.mean([row[part] for row in noise])
        assert observed == pytest.approx(
            np.mean([row[f"{part}_chance"] for row in noise]), rel=0.15
        )


def test_a_slide_with_too_few_tiles_is_undefined():
    assert np.isnan(e663.disagreement(np.arange(4.0), grid(2, 2))["quarter"])


# ------------------------------------------------------------------ analysis


def test_error_model_recovers_the_variance_line_and_stays_nonnegative():
    rng = np.random.default_rng(0)
    spread = rng.exponential(size=20000)
    squared = (0.2 + 0.5 * spread) * rng.normal(size=20000) ** 2
    assert np.allclose(e663.error_model(squared, spread), (0.2, 0.5), atol=0.04)
    a, b = e663.error_model(1 / (1 + spread), spread)
    assert b == 0 and a > 0


def make_study(tmp_path, monkeypatch, informative):
    """Bags whose left-right contrast predicts the label noise, or does not."""
    rng = np.random.default_rng(4)
    n, train = 700, 600
    dev = development(train=train, val=n - train, seed=2)
    spread = rng.uniform(0, 1, n)
    weights, _ = e663.heads(dev)
    noise = 0.02 + 0.5 * (spread if informative else rng.permutation(spread))
    dev.target[:] = dev.target + noise * rng.normal(size=n)
    dev = development_from(dev)
    monkeypatch.setattr(e663, "load_development", lambda config: dev)
    monkeypatch.setattr(core, "refuse_unpublished", lambda arms: None)
    xy = grid(8, 4)
    side = np.where(xy[:, 0] < 4 * 224, 1.0, -1.0)
    roster = {}
    for i, slide in enumerate(dev.ids):
        split = "train" if i < train else "val"
        roster[str(slide)] = {"split": split}
        direction = weights[i] / np.square(weights[i]).sum()
        bag = dev.features[i] + 0.6 * spread[i] * side[:, None] * direction
        vectors = pa.FixedSizeListArray.from_arrays(
            pa.array(bag.astype(np.float32).ravel()), bag.shape[1]
        )
        folder = tmp_path / split
        folder.mkdir(exist_ok=True)
        pq.write_table(
            pa.table({"x": xy[:, 0], "y": xy[:, 1], "embedding": vectors}),
            folder / f"{slide}.parquet",
        )
    dev.counts[:] = len(xy)
    monkeypatch.setattr(e663, "load_reference_roster", lambda config: roster)
    uris = {split: str(tmp_path / split) for split in ("train", "val")}
    return dev, {"archive": {"uris": uris}}


def development_from(dev):
    """Refit the saved scores after the target changed."""
    oof = np.empty(len(dev.train))
    for _, fit, held in core.cross_validation(
        dev.train, dev.folds, dev.families, dev.target
    ):
        weight, intercept = e663.ridge_head(dev.features, dev.target, fit)
        oof[held] = dev.features[held] @ weight + intercept
    weight, intercept = e663.ridge_head(dev.features, dev.target, dev.train)
    dev.scores[core.COHORTS[0]] = oof
    dev.scores[core.COHORTS[1]] = dev.features[dev.val] @ weight + intercept
    return dev


def test_informative_disagreement_is_detected(tmp_path, monkeypatch):
    _, config = make_study(tmp_path, monkeypatch, informative=True)
    result = e663.run(config, tmp_path / "out", tmp_path / "scratch")
    train = result["cohorts"][core.COHORTS[0]]
    assert train["association"]["ci"][0] > 0.2
    assert result["decision"] == {
        "region_choice_can_matter": True,
        "disagreement_improves_deferral": True,
    }
    assert SLIDE_PREFIX not in (tmp_path / "out" / "aggregate.json").read_text()
    with pytest.raises(ValueError, match="already finished"):
        e663.run(config, tmp_path / "out", tmp_path / "scratch")


def test_uninformative_disagreement_does_not_change_deferral(tmp_path, monkeypatch):
    _, config = make_study(tmp_path, monkeypatch, informative=False)
    result = e663.run(config, tmp_path / "out", tmp_path / "scratch")
    assert not result["decision"]["disagreement_improves_deferral"]
    low, high = result["cohorts"][core.COHORTS[0]]["association"]["ci"]
    assert low < 0.1 and high > -0.1


def test_a_changed_bag_is_refused(tmp_path, monkeypatch):
    dev, config = make_study(tmp_path, monkeypatch, informative=True)
    dev.features[0] += 1e-3
    with pytest.raises(ValueError, match="does not reproduce its E563 mean"):
        e663.run(config, tmp_path / "out", tmp_path / "scratch")


# ------------------------------------------------------------------ job


def test_committed_manifest_is_current_and_follows_the_rules(tmp_path):
    ((path, render),) = STAGES.items()
    items = json.loads((ROOT / path).read_text())["items"]
    assert items == render(), "Re-run scripts.ml.render_e663_spatial_disagreement_job"
    check_isolated_import(ENTRY, check_job(items[0], gpu=False), tmp_path)
