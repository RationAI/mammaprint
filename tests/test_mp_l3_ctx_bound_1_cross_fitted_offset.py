"""MP-L3-CTX-BOUND-1: cross-fitted M3-S1 offsets and the rerun Job."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from scipy.special import expit

from preprocessing.slide_statistics import file_digest
from scripts.ml import render_cm5_followup_job as original_renderer
from scripts.ml import render_mp_l3_ctx_bound_1_cross_fitted_offset_job as renderer
from scripts.ml import run_mp_l3_ctx_bound_1_cross_fitted_offset as rerun
from scripts.ml import screen_l3_bounded_context as screen


MANIFEST = (
    renderer.ROOT
    / "outputs/experiment-overview/evidence/mp-l3-ctx-bound-1-cross-fitted-offset.job.json"
)


@pytest.fixture
def broad_only(monkeypatch):
    monkeypatch.setattr(screen, "ARMS", ("broad",))


@pytest.mark.parametrize("seed", [0, 1])
def test_in_sample_offset_hides_a_context_effect(broad_only, seed):
    """The base head overfits, so its own training logits leave no residual to learn."""
    rng = np.random.default_rng(seed)
    n_train, n_val = 200, 400
    n = n_train + n_val
    core = (10 * rng.normal(size=(n, 1000))).astype(np.float32)
    context = rng.normal(size=(n, 8)).astype(np.float32)
    y = (expit(core[:, 0] / 10 + 1.5 * context[:, 0]) > rng.random(n)).astype(int)
    fold_ids = np.r_[np.arange(n_train) % 5, np.full(n_val, -1)]
    train, val = np.arange(n_train), np.arange(n_train, n)

    head = rerun.fit_m3_s1(core, y, train, val)
    frozen = core.astype(np.float64) @ head["weight"] + head["bias"]
    logits, _ = rerun.cross_fitted_logits(core, y, np.arange(n).astype(str), fold_ids)
    offsets = {
        "in_sample": frozen,
        "cross_fitted": np.where(fold_ids >= 0, logits, frozen),
    }
    slope, gain = {}, {}
    baseline = rerun.offset_summary(y[val], frozen[val])["log_loss"]
    for arm, offset in offsets.items():
        model = rerun.fit_correction(
            context[:, None], np.ones((n, 1), int), y, offset, fold_ids, val
        )
        delta = model["delta"][val]
        slope[arm] = np.polyfit(context[val, 0], delta, 1)[0]
        corrected = rerun.offset_summary(y[val], frozen[val] + delta)
        gain[arm] = baseline - corrected["log_loss"]

    train_loss = rerun.offset_summary(y[train], frozen[train])["log_loss"]
    assert train_loss < 0.1 < 1 < baseline
    assert slope["in_sample"] < 0.1
    assert slope["cross_fitted"] > 0.25
    assert gain["cross_fitted"] > 0.05 > 2 * gain["in_sample"]


def test_held_out_labels_and_families_stay_out_of_the_offset(monkeypatch):
    monkeypatch.setattr(rerun, "EPOCHS", 5)
    rng = np.random.default_rng(3)
    fold_ids = np.r_[np.arange(60) % 5, np.full(10, -1)]
    # Rows 0 and 1 share a family across folds 0 and 1, rows 2 and 4 across 2 and 4.
    families = np.arange(70).astype(str)
    families[1], families[4] = families[0], families[2]
    core = rng.normal(size=(70, 12)).astype(np.float32)
    y = rng.integers(0, 2, 70)

    partitions = list(rerun.fold_partitions(families, fold_ids))
    for fold, (fit, monitor, held) in enumerate(partitions):
        np.testing.assert_array_equal(held, np.flatnonzero(fold_ids == fold))
        assert set(fold_ids[monitor]) == {(fold + 1) % 5}
        assert (fold_ids[fit] >= 0).all()
        groups = [set(families[rows]) for rows in (fit, monitor, held)]
        assert not groups[0] & groups[1]
        assert not groups[2] & (groups[0] | groups[1])

    logits, _ = rerun.cross_fitted_logits(core, y, families, fold_ids)
    # Relabel fold 0, its relatives and all validation slides.
    held = np.isin(families, families[fold_ids == 0])
    changed = np.where(held | (fold_ids < 0), 1 - y, y)
    other, _ = rerun.cross_fitted_logits(core, changed, families, fold_ids)
    np.testing.assert_array_equal(logits[fold_ids == 0], other[fold_ids == 0])
    assert not np.allclose(logits[fold_ids == 2], other[fold_ids == 2])
    assert np.isnan(logits[fold_ids < 0]).all()


@pytest.fixture
def published(tmp_path, monkeypatch):
    """Write a small context dataset and the outputs of the original three-arm fit."""
    monkeypatch.setattr(rerun, "EPOCHS", 4)
    rng = np.random.default_rng(5)
    n_train, n_val = 50, 20
    n = n_train + n_val
    index = np.where(rng.random(n) < 0.5, -1, 1) * rng.uniform(0.05, 0.6, n)
    y = (index >= 0).astype(np.int64)
    ids = [f"slide-{i}" for i in range(n)]
    records = [f"2019/{i}" for i in range(n)]
    records[:2] = ["2019/900-1", "2019/900-2"]
    fold_ids = np.r_[np.arange(n_train) % 5, np.full(n_val, -1)]
    tiles = np.full(n, 2)
    tiles[[3, n - 1]] = 0
    core, context = rng.normal(size=(2, n, screen.WIDTH)).astype(np.float32)
    context[:, 0] += 2 * y
    context[tiles == 0] = np.nan

    def vectors(values):
        return pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), screen.WIDTH)

    dataset, original = tmp_path / "context", tmp_path / "correction"
    dataset.mkdir()
    original.mkdir()
    split = ["train"] * n_train + ["val"] * n_val
    pq.write_table(
        pa.table(
            {
                "slide_id": ids,
                "split": split,
                "record_num": records,
                "label": y,
                "recorded_index": index,
                "cm5_tiles": np.full(n, 3),
                "tissue_tiles": np.full(n, 9),
                "context_tiles": tiles,
                "cm5_mean": vectors(core),
                "context_mean": vectors(context),
            }
        ),
        dataset / "slide_features.parquet",
    )
    rows = [
        (ids[i], split[i], j, 112 * j, 0, 0.5)
        for i in range(n)
        for j in range(tiles[i])
    ]
    pd.DataFrame(rows, columns=screen.TILE_COLUMNS).to_parquet(
        dataset / "context_tiles.parquet"
    )
    pd.DataFrame(
        {
            "slide_id": ids[:n_train],
            "record_num": records[:n_train],
            "fold": fold_ids[:n_train],
        }
    ).to_csv(dataset / "training_folds.csv", index=False)
    (dataset / "score_coverage.json").write_text("{}")
    inputs = tmp_path / "inputs.json"
    sources = {"train": {}, "val": {}}
    inputs.write_text(
        json.dumps(
            {
                "sources": sources,
                "reference_slide_counts": {"train": n_train, "val": n_val},
                "context_radius_l3": screen.RADIUS,
            }
        )
    )
    outputs = {path.name: file_digest(path) for path in dataset.iterdir()}
    (dataset / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "additional_mask_filter": None,
                "stride_l3": screen.STRIDE,
                "context_rule": {
                    "minimum_exclusive_l3": 0,
                    "maximum_inclusive_l3": screen.RADIUS,
                },
                "embedding_sources": sources,
                "outputs_sha256": outputs,
                "frozen_input_sha256": {
                    "inputs.json": file_digest(inputs),
                    "training_folds.csv": outputs["training_folds.csv"],
                },
            }
        )
    )

    train, val = np.arange(n_train), np.arange(n_train, n)
    head = rerun.fit_m3_s1(core, y, train, val)
    frozen = core.astype(np.float64) @ head["weight"] + head["bias"]
    # The other two arms are noise. They must not change the broad arm.
    pools = np.stack([context, *rng.normal(size=(2, n, screen.WIDTH))], axis=1)
    counts = np.repeat(tiles[:, None], 3, axis=1)
    _, selected, oof, _, delta_val = screen.train_comparison(
        pools.astype(np.float32), counts, y, frozen, fold_ids, val
    )
    roster = pd.DataFrame({"recorded_index": index, "record_num": records})
    _, validation, _, _ = screen.evaluate(roster, y, val, frozen, delta_val)
    correction = oof["broad"].copy()
    correction[val] = delta_val["broad"]
    pd.DataFrame(
        {
            "slide_id": ids,
            "fold": fold_ids,
            "frozen_logit": frozen,
            "broad_correction": correction,
        }
    ).sample(frac=1, random_state=0).to_csv(original / "predictions.csv", index=False)
    np.savez(
        original / "heads.npz", frozen_weight=head["weight"], frozen_bias=head["bias"]
    )
    (original / "results.json").write_text(
        json.dumps({"selected_l2": selected, "validation": validation})
    )
    config = {
        "dataset": str(dataset),
        "manifest_sha256": file_digest(dataset / "manifest.json"),
        "inputs": str(inputs),
        "original": str(original),
        "artifacts": {path.name: file_digest(path) for path in original.iterdir()},
    }
    return config, tmp_path / "rerun", correction, frozen


def test_run_replays_the_original_and_changes_only_the_training_offset(
    published, broad_only
):
    config, output, correction, frozen = published
    result = rerun.run(config, output)
    assert json.loads((output / "results.json").read_text()) == json.loads(
        json.dumps(result)
    )
    table = pd.read_csv(output / "predictions.csv")
    train = table.split.eq("train")
    np.testing.assert_allclose(table.in_sample_correction, correction, atol=1e-6)
    np.testing.assert_allclose(table.frozen_logit, frozen)
    assert table.cross_fitted_logit.notna().equals(train)
    assert not np.allclose(table.cross_fitted_correction, correction, atol=1e-3)
    for arm in ("in_sample", "cross_fitted"):
        assert result["arms"][arm]["validation"]["all"]["frozen"]["slides"] == 20
    assert set(result["paired_validation_family_bootstrap"]) == {
        "cross_fitted_minus_frozen",
        "in_sample_minus_frozen",
        "cross_fitted_minus_in_sample",
    }
    assert result["recipe_check"]["validation_logit_correlation"] == pytest.approx(1)
    assert result["decision"] in {"promote", "hold"}
    assert not any(
        name in json.dumps(result) for name in ("slide-", "2019/")
    )  # The result goes to the Job log.
    with pytest.raises(FileExistsError):
        rerun.run(config, output)


def test_run_refuses_changed_inputs_and_a_failed_replay(published, broad_only):
    config, output, _, _ = published
    path = Path(config["original"]) / "predictions.csv"
    table = pd.read_csv(path)
    table.loc[table.fold.eq(-1), "broad_correction"] += 0.01
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Input checksum mismatch"):
        rerun.run(config, output)
    config["artifacts"]["predictions.csv"] = file_digest(path)
    with pytest.raises(ValueError, match="in-sample arm does not replay"):
        rerun.run(config, output)
    assert not output.exists()


def test_decision_needs_every_check_and_a_positive_family_interval():
    passed = {"balanced_accuracy_up": True, "recall_within_tolerance": True}
    assert rerun.decide(passed, [0.001, 0.02], 0.99) == "promote"
    assert rerun.decide(passed, [0.0, 0.02], 0.99) == "hold"
    failed = passed | {"recall_within_tolerance": False}
    assert rerun.decide(failed, [0.001, 0.02], 0.99) == "hold"
    assert rerun.decide(passed, [0.001, 0.02], 0.9) == "inconclusive"


def test_committed_job_keeps_the_original_resources_and_job_policy(tmp_path):
    job = json.loads(MANIFEST.read_text())
    assert job == renderer.render()
    assert len(job["metadata"]["name"]) <= 61
    text = json.dumps(job)
    for forbidden in ("ephemeral-storage", "sizeLimit", "activeDeadlineSeconds"):
        assert forbidden not in text
    assert "<run_id>" not in text

    head = tmp_path / "head.json"
    head.write_text("{}")
    original = original_renderer.render_job(
        "correction",
        "original",
        dict.fromkeys(original_renderer.LOCK_FILES["correction"], "0" * 64),
        reference_head=head,
    )
    ours, theirs = (
        manifest["spec"]["template"]["spec"]["containers"][0]
        for manifest in (job, original)
    )
    for key in ("image", "volumeMounts", "securityContext"):
        assert ours[key] == theirs[key]
    for limits in ours["resources"].values():
        assert limits == {
            key: theirs["resources"]["limits"][key] for key in ("cpu", "memory")
        }


@pytest.mark.parametrize(
    ("card", "keys"),
    [
        (renderer.DATASET_CARD, ("manifest_sha256",)),
        (renderer.ORIGINAL_CARD, ("artifacts", "predictions", "sha256")),
    ],
)
def test_renderer_refuses_pending_or_missing_inputs(tmp_path, card, keys):
    for name in (renderer.DATASET_CARD, renderer.ORIGINAL_CARD):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(renderer.ROOT / name, tmp_path / name)
    document = yaml.safe_load((tmp_path / card).read_text())
    target = document
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = "<run_id>"
    (tmp_path / card).write_text(yaml.safe_dump(document))
    if keys == ("manifest_sha256",):
        other = tmp_path / renderer.ORIGINAL_CARD
        parent = yaml.safe_load(other.read_text())
        parent["parent_manifest_sha256"] = "<run_id>"
        other.write_text(yaml.safe_dump(parent))
    with pytest.raises(ValueError, match="is not published"):
        renderer.render(tmp_path)
    (tmp_path / card).unlink()
    with pytest.raises(FileNotFoundError):
        renderer.render(tmp_path)
