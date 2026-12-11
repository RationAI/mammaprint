"""Synthetic tests for the E586 H1 fold-ensemble worker and its offline Job."""

import base64
import gzip
import json

import numpy as np
import pytest

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml import run_e563_h1_residual90_ridge as e563
from scripts.ml import run_e586_h1_fold_ensemble as worker
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.render_e586_h1_fold_ensemble_job import (
    E563_INPUT,
    JOB,
    WITNESS,
    render,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)


WIDTH = 6
DRAWS = 40
PRIVATE = "synthetic-private"


def synthetic(n_families=40, per_family=3, n_val_families=10, seed=0):
    """Training families in five folds, validation families with one shared family."""
    rng = np.random.default_rng(seed)
    names = [f"2024/{i:03d}" for i in range(n_families)]
    families = np.repeat(names, per_family)
    n = len(families)
    val_rows = np.arange(n - n_val_families * per_family, n)
    splits = np.array(["train"] * n)
    splits[val_rows] = "val"
    # The first validation slide shares a family with training (fold 1 family 000).
    families[val_rows[0]] = names[0]
    fold_by_family = {f: 1 + i % 5 for i, f in enumerate(names)}
    folds = np.where(splits == "train", [fold_by_family[f] for f in families], 0)
    latent = rng.normal(size=n)
    target = np.where(latent > 0, 1, -1) * (0.05 + np.abs(latent)) * 0.3
    x = rng.normal(size=(n, WIDTH))
    x[:, 0] += 3 * latent
    ids = np.array([f"{PRIVATE}-{i:03d}" for i in range(n)])
    return ids, splits, families, folds, target, x.astype(np.float32)


def patch(monkeypatch, ids, splits, families, folds, target):
    roster = {
        s: {"split": sp, "record_num": f, "fold": int(k)}
        for s, sp, f, k in zip(ids, splits, families, folds, strict=True)
    }
    members = {
        s: type("M", (), {"split": sp, "record_num": f, "target": float(t)})()
        for s, sp, f, t in zip(ids, splits, families, target, strict=True)
    }
    counts = {"train": int((splits == "train").sum()), "val": int((splits == "val").sum())}
    monkeypatch.setattr(worker, "SPLIT_COUNTS", counts)
    monkeypatch.setattr(worker, "WIDTHS", {"h_optimus_1": WIDTH})
    monkeypatch.setattr(worker, "DRAWS", DRAWS)
    monkeypatch.setattr(worker, "load_reference_roster", lambda config: roster)
    monkeypatch.setattr(worker, "load_membership", lambda path, labels: members)
    monkeypatch.setattr(worker, "check_file", lambda spec: spec["path"])
    monkeypatch.setattr(worker, "canonical_family", lambda record: record)


def write_e563(directory, ids, splits, families, folds, target, x):
    """A saved E563 output directory with the real file layout and manifest."""
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    scores = e563.score_cohorts(x, target, families, folds, train, val)
    directory.mkdir()
    np.savez_compressed(
        directory / worker.POOLED,
        slide_ids=ids,
        counts=np.full(len(ids), 7, dtype=np.int64),
        features=x,
    )
    np.savez_compressed(
        directory / worker.PREDICTIONS,
        train_ids=ids[train],
        val_ids=ids[val],
        **{f"{worker.ARM}__{cohort}": s for cohort, s in scores.items()},
    )
    witnesses, cohorts = {}, {}
    for cohort, rows in zip(e563.COHORTS, (train, val), strict=True):
        metrics = e563.arm_metrics(target[rows], scores[cohort])
        draws = stratified_record_draws(
            target[rows] >= 0, families[rows], DRAWS, e563.SEED
        )
        witnesses[cohort] = {
            "auroc": metrics["auroc"],
            "index_mae": metrics["index_mae"],
            "bootstrap_draw_sha256": e563.draw_digest(draws),
        }
        cohorts[cohort] = {
            "arm_metrics": {worker.ARM: metrics},
            "bootstrap_draw_sha256": witnesses[cohort]["bootstrap_draw_sha256"],
        }
    head = "e" * 64
    write_json(
        directory / worker.AGGREGATE,
        {"experiment": "E563", "head_sha256": head, "cohorts": cohorts},
    )
    write_json(
        directory / worker.MANIFEST,
        {
            "experiment": "E563",
            "head_sha256": head,
            "roster_sha256": e563.ROSTER_SHA256,
            "mapping_sha256": worker.MAPPING_SHA256,
            "artifacts": {
                name: file_digest(directory / name) for name in worker.ARTIFACTS
            },
        },
    )
    return {
        "reference_roster": {"path": "roster", "sha256": e563.ROSTER_SHA256},
        "data_mapping": {"path": "mapping", "sha256": worker.MAPPING_SHA256},
        "e563": {
            "directory": str(directory),
            "manifest_sha256": file_digest(directory / worker.MANIFEST),
            "head_sha256": head,
        },
        "witnesses": witnesses,
    }


@pytest.fixture
def saved(tmp_path, monkeypatch):
    data = synthetic()
    patch(monkeypatch, *data[:5])
    return write_e563(tmp_path / "e563", *data), data


# ------------------------------------------------------------------ end to end


def test_run_replays_e563_and_reports_both_arms_without_slide_ids(saved):
    config, (ids, splits, families, folds, target, x) = saved
    aggregate = worker.run(config)
    text = json.dumps(aggregate, allow_nan=False)
    assert PRIVATE not in text
    assert aggregate["test_inputs"] == []
    for replay in aggregate["e563_replay"].values():
        assert replay["metric_max_abs_difference"] <= worker.TOL
        assert replay["score_max_abs_difference"] <= worker.TOL
    primary = aggregate["cohorts"]["grouped_oof_1428"]
    assert primary["slides"] == int((splits == "train").sum())
    assert len(primary["per_outer_fold"]) == 5
    assert all(len(f["inner_fit_slides"]) == 4 for f in primary["per_outer_fold"])
    assert primary["inner_heads_across_folds"]["heads"] == 20
    contrast = primary["fold_ensemble_minus_refit"]
    assert len(contrast["delta_auroc_ci"]) == 2
    assert set(primary["decision"]) >= {"adopt_fold_ensemble"}
    validation = aggregate["cohorts"]["validation_304"]
    assert validation["single_fold_heads"]["heads"] == 5
    assert validation["arm_metrics"]["refit"]["auroc"] == pytest.approx(
        config["witnesses"]["validation_304"]["auroc"], abs=worker.TOL
    )
    # The shared family has three training slides in fold 1; the four heads that
    # fit fold 1 each drop them, and the fold-1 head never held them.
    assert validation["fold_head_overlap_slides_dropped"] == [0, 3, 3, 3, 3]
    assert validation["refit_fit_slides"] == int((splits == "train").sum()) - 3
    agreement = validation["score_agreement"]
    assert 0.5 < agreement["pearson"] <= 1 and agreement["max_abs_difference"] > 0


def test_artifact_that_differs_from_the_manifest_is_refused(saved):
    config, _ = saved
    path = f"{config['e563']['directory']}/{worker.PREDICTIONS}"
    with open(path, "ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        worker.run(config)


def test_manifest_with_a_different_digest_is_refused(saved):
    config, _ = saved
    config["e563"]["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pinned digest"):
        worker.run(config)


def test_saved_aggregate_must_match_the_committed_witnesses(saved):
    config, _ = saved
    config["witnesses"]["grouped_oof_1428"]["auroc"] += 1e-6
    with pytest.raises(ValueError, match="differs from the grouped_oof_1428 witness"):
        worker.run(config)


def test_replay_gate_rejects_a_witness_off_by_more_than_the_tolerance(saved):
    config, (ids, splits, families, folds, target, x) = saved
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    with np.load(f"{config['e563']['directory']}/{worker.PREDICTIONS}") as data:
        predictions = dict(data)
    witnesses = json.loads(json.dumps(config["witnesses"]))
    worker.replay(x, target, families, folds, train, val, predictions, witnesses)
    witnesses["validation_304"]["index_mae"] += 1e-9
    with pytest.raises(ValueError, match="validation_304 replay failed"):
        worker.replay(x, target, families, folds, train, val, predictions, witnesses)


# ------------------------------------------------------------------ scoring


def gram_of(x):
    x = x.astype(np.float64)
    return x @ x.T


def test_nested_ensemble_is_the_mean_of_four_leak_free_inner_heads():
    ids, splits, families, folds, target, x = synthetic()
    train = np.flatnonzero(splits == "train")
    gram = gram_of(x)
    refit, ensemble, per_fold, _ = worker.nested_oof(gram, target, families, folds, train)
    reference = e563.grouped_oof(
        gram[np.ix_(train, train)], target[train], families[train], folds[train]
    )
    assert np.max(np.abs(refit - reference)) <= worker.TOL
    assert not np.allclose(ensemble, refit)
    # Moving the labels of fold 3 cannot move its own ensemble scores.
    changed = target.copy()
    held = train[folds[train] == 3]
    changed[held] = -7 * changed[held]
    _, again, _, _ = worker.nested_oof(gram, changed, families, folds, train)
    local = folds[train] == 3
    assert np.allclose(ensemble[local], again[local], atol=1e-10)
    assert not np.allclose(ensemble[~local], again[~local])
    # Manual inner heads for outer fold 2.
    outer_fit = train[folds[train] != 2]
    held = train[folds[train] == 2]
    heads = [
        worker.head_scores(gram, target, outer_fit[folds[outer_fit] != j], held)
        for j in (1, 3, 4, 5)
    ]
    assert np.allclose(np.mean(heads, axis=0), ensemble[folds[train] == 2], atol=1e-10)
    assert [f["fold"] for f in per_fold] == [1, 2, 3, 4, 5]


def test_inner_heads_purge_a_family_that_spans_two_folds():
    ids, splits, families, folds, target, x = synthetic()
    train = np.flatnonzero(splits == "train")
    families = families.copy()
    families[train[folds[train] == 2][0]] = families[train[folds[train] == 1][0]]
    gram = gram_of(x)
    _, ensemble, per_fold, _ = worker.nested_oof(gram, target, families, folds, train)
    assert np.isfinite(ensemble).all()
    fold1 = per_fold[0]
    # The spanning slide in fold 2 is purged from the outer fit of fold 1.
    assert fold1["outer_fit_slides"] == int((folds[train] != 1).sum()) - 1


def test_validation_heads_ignore_the_labels_of_the_shared_family():
    ids, splits, families, folds, target, x = synthetic()
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    gram = gram_of(x)
    heads, sizes, dropped = worker.fold_heads(gram, target, families, folds, train, val)
    assert heads.shape == (5, len(val)) and dropped == [0, 3, 3, 3, 3]
    changed = target.copy()
    shared = train[np.isin(families[train], families[val])]
    assert len(shared) == 3
    changed[shared] += 5
    again, _, _ = worker.fold_heads(gram, changed, families, folds, train, val)
    assert np.allclose(heads, again, atol=1e-9)


def test_decision_rule_needs_gain_ci_mae_bound_and_no_new_strong_miss():
    good = {
        "delta_auroc": 0.006,
        "delta_auroc_ci": [0.001, 0.011],
        "delta_index_mae_ci": [-0.002, 0.0],
        "delta_strong_high_risk_misses": 0,
    }
    assert worker.decision(good)["adopt_fold_ensemble"]
    for key, value in (
        ("delta_auroc", 0.0049),
        ("delta_auroc_ci", [0.0, 0.01]),
        ("delta_index_mae_ci", [-0.002, 0.0001]),
        ("delta_strong_high_risk_misses", 1),
    ):
        result = worker.decision(good | {key: value})
        assert not result["adopt_fold_ensemble"], key
    assert worker.decision(good | {"delta_strong_high_risk_misses": 1})[
        "strong_high_risk_net_increase_flag"
    ]


def test_miss_transitions_and_agreement():
    target = np.array([-0.4, -0.4, -0.4, 0.4])
    baseline = np.array([0.1, -0.1, 0.1, 0.2])
    candidate = np.array([-0.1, 0.1, 0.1, 0.3])
    result = worker.miss_transitions(target, candidate, baseline)
    assert result == {
        "strong_high_risk_misses_corrected": 1,
        "strong_high_risk_misses_introduced": 1,
        "sign_disagreements": 2,
    }
    same = worker.agreement(baseline, baseline)
    assert same["pearson"] == pytest.approx(1) and same["max_abs_difference"] == 0


# ------------------------------------------------------------------ manifest


def walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def test_offline_manifest_is_reproducible_and_follows_the_cluster_rules():
    file = ROOT / "outputs/experiment-overview/evidence/e586-h1-fold-ensemble.job.json"
    job = render()
    assert file.read_text() == json.dumps(job, indent=2) + "\n"
    assert job["metadata"]["name"] == JOB
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    keys = {key for key, _ in walk(job)}
    assert "activeDeadlineSeconds" not in keys
    assert "ephemeral-storage" not in keys
    assert "sizeLimit" not in keys
    assert not any("gpu" in key.lower() for key in keys)
    pod = job["spec"]["template"]["spec"]
    assert job["spec"]["backoffLimit"] == 0
    assert pod["volumes"][0]["persistentVolumeClaim"] == {
        "claimName": "projects-rw",
        "readOnly": True,
    }
    assert pod["volumes"][1]["emptyDir"] == {}
    container = pod["containers"][0]
    assert container["resources"] == {
        "requests": {"cpu": "4", "memory": "4Gi"},
        "limits": {"cpu": "4", "memory": "4Gi"},
    }
    mounts = container["volumeMounts"]
    results = [m for m in mounts if m["name"] == "results"]
    assert all(m["readOnly"] for m in results)
    e563_root = "mammaprint/magnification-mask-screen/mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210/"
    shared = {m["mountPath"]: m["subPath"] for m in results if m["mountPath"].startswith(E563_INPUT)}
    assert shared == {
        f"{E563_INPUT}/{name}": e563_root + name
        for name in (worker.MANIFEST, *worker.ARTIFACTS)
    }
    assert not any("test" in m["subPath"].split("/") for m in results)
    assert {m["mountPath"] for m in mounts if m["name"] == "scratch"} == {"/scratch"}
    env = {item["name"]: item["value"] for item in container["env"]}
    files = json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))
    config = json.loads(files[CONFIG_NAME])
    recorded = json.loads((ROOT / WITNESS).read_bytes())
    assert config["e563"]["manifest_sha256"] == recorded["manifest_sha256"]
    assert config["e563"]["head_sha256"] == recorded["head_sha256"]
    assert config["witnesses"]["grouped_oof_1428"]["auroc"] == 0.8579017264276227
    assert "scripts/ml/run_e586_h1_fold_ensemble.py" in files
