import csv
import hashlib
import json

import numpy as np
import pytest

from scripts.ml import run_e563_h1_residual90_ridge as e563
from scripts.ml import run_e590_h1_error_strata as worker
from scripts.ml.assemble_e492_train_inputs import FORMAT_ROOTS as E492_ROOTS
from scripts.ml.render_e590_h1_error_strata_job import JOB, RESOURCES, render
from scripts.ml.render_magnification_mask_screen_jobs import ROOT


EVIDENCE = ROOT / "outputs/experiment-overview/evidence"


def test_metadata_locks_match_the_recorded_e492_lock():
    lock = json.loads(
        (EVIDENCE / "e492-training-source-lock-20261206.json").read_bytes()
    )
    assert lock["format_array_sha256"] == worker.FORMAT_SHA
    assert lock["accession_year_array_sha256"] == worker.YEAR_SHA
    assert lock["original_mapping_sha256"] == worker.MAPPING_SHA256
    assert lock["original_roster_sha256"] == worker.ROSTER_SHA256
    assert {k: str(v) for k, v in worker.FORMAT_ROOTS.items()} == {
        k: str(v) for k, v in E492_ROOTS.items()
    }
    assert sum(worker.FORMAT_COUNTS.values()) == sum(worker.YEAR_COUNTS.values())
    assert worker.DRAWS == worker.PERMUTATIONS == 2000
    assert worker.SEED == 20261205


def test_tertiles_use_training_counts_only():
    counts = np.arange(1, 31)
    cuts = worker.tertile_cuts(counts)
    labels = worker.tertile_labels(counts, cuts)
    assert [int((labels == t).sum()) for t in worker.TERTILES] == [10, 10, 10]
    held = worker.tertile_labels(np.array([1, 15, 3000]), cuts)
    assert held.tolist() == list(worker.TERTILES)
    with pytest.raises(ValueError, match="Degenerate"):
        worker.tertile_cuts(np.full(30, 7))


def test_holm_counts_untested_factors_in_the_family():
    adjusted = worker.holm({"a": 0.01, "b": 0.04}, 5)
    assert adjusted == pytest.approx({"a": 0.05, "b": 0.16})
    assert worker.holm({"a": 0.5, "b": 0.3}, 5) == pytest.approx({"b": 1.0, "a": 1.0})
    with pytest.raises(ValueError):
        worker.holm(dict.fromkeys("abcdef", 0.1), 5)


def test_permutations_move_families_together_within_blocks():
    families = np.array(["f1", "f1", "f2", "f3", "f3", "f4", "f5"])
    blocks = np.array(["m", "t", "m", "m", "t", "t", "m"])
    cells = worker.exchangeable_cells(families, blocks)
    labels = np.array(["a", "b", "c", "d", "e", "f", "g"])
    rng = np.random.default_rng(0)
    for _ in range(20):
        out = worker.permuted(labels, cells, rng)
        pairs = {(out[0], out[1]), (out[3], out[4])}
        assert pairs == {("a", "b"), ("d", "e")}
        assert out[5] == "f"
        assert sorted((out[2], out[6])) == ["c", "g"]


def test_permutation_test_detects_a_planted_stratum_and_not_a_null_one(monkeypatch):
    monkeypatch.setattr(worker, "PERMUTATIONS", 199)
    rng = np.random.default_rng(3)
    n = 300
    target = rng.normal(0, 0.4, n)
    families = np.array([f"fam-{i}" for i in range(n)])
    labels = np.resize(np.array(worker.TERTILES), n)
    noise = rng.normal(0, 0.05, n)
    noisy = np.where(labels == worker.TERTILES[0], rng.normal(0, 0.4, n), noise)
    score = target + noisy
    zeros = np.zeros(n, dtype=int)
    planted = worker.permutation_test(
        target, score, families, labels, worker.TERTILES, zeros, 1
    )
    assert planted["auroc"]["p"] < 0.01 and planted["index_mae"]["p"] < 0.01
    null = worker.permutation_test(
        target, target + noise, families, labels, worker.TERTILES, zeros, 1
    )
    assert null["index_mae"]["p"] > 0.05


def test_strata_are_suppressed_when_small_or_single_signed(monkeypatch):
    target = np.array([-0.4, 0.4] * 15)
    score = target * 0.5
    families = np.arange(30)
    draws = e563.stratified_record_draws(target >= 0, families, 10, 1)
    small = worker.summarize_stratum(target, score, families, np.arange(30) < 5, draws)
    assert small["suppressed"].startswith("fewer than")
    monkeypatch.setattr(worker, "MIN_STRATUM", 2)
    single = worker.summarize_stratum(target, score, families, target > 0, draws)
    assert single["suppressed"] == "single recorded sign"


def test_replay_comparison_is_exact_for_counts_and_tolerant_for_floats():
    expected = {"auroc": 0.8, "wrong_signs": 3, "role": "x", "ci": [0.1, 0.2]}
    close = {"auroc": 0.8 + 1e-12, "wrong_signs": 3, "role": "x", "ci": [0.1, 0.2]}
    assert worker.max_difference(close, expected) < 1e-10
    assert worker.max_difference(close | {"wrong_signs": 4}, expected) == np.inf
    assert worker.max_difference({"auroc": 0.8}, expected) == np.inf


# ------------------------------------------------------------------ synthetic run

TRAIN, VAL = 90, 40


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_inputs(tmp_path, monkeypatch, *, tamper=False):
    for module in (worker, e563):
        monkeypatch.setattr(module, "DRAWS", 40)
    monkeypatch.setattr(worker, "PERMUTATIONS", 39)
    monkeypatch.setattr(worker, "MIN_STRATUM", 10)
    rng = np.random.default_rng(11)
    ids = [f"synthetic-private-{i:03d}" for i in range(TRAIN + VAL)]
    splits = ["train"] * TRAIN + ["val"] * VAL
    years = np.resize([2023, 2024, 2025, 2026], TRAIN + VAL)
    records = [f"{y}/{100 + i}" for i, y in enumerate(years)]
    records[1] = records[0] + "-1"  # one two-slide training family
    records[0] = records[0] + "-2"
    folds = [1 + i % 5 if s == "train" else 0 for i, s in enumerate(splits)]
    if folds[1] != folds[0]:
        folds[1] = folds[0]
    formats = np.where(np.arange(TRAIN + VAL) % 4 == 0, ".tiff", ".mrxs")
    target = rng.normal(0, 0.4, TRAIN + VAL)
    roster = tmp_path / "roster.csv"
    with roster.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("slide_id", "split", "record_num", "fold"))
        writer.writerows(zip(ids, splits, records, folds, strict=True))
    mapping = tmp_path / "mapping.csv"
    with mapping.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path", "split", "record_num", "mammaprint_index"))
        for slide, split, record, fmt, y in zip(
            ids, splits, records, formats, target, strict=True
        ):
            writer.writerow(
                (f"{worker.FORMAT_ROOTS[fmt]}/{slide}{fmt}", split, record, y)
            )
        writer.writerow(("/elsewhere/hidden.mrxs", "test", "2099/1", "0.5"))
    order = np.argsort(ids)
    sorted_ids = np.array(ids)[order]
    train = np.flatnonzero(np.array(splits)[order] == "train")
    val = np.flatnonzero(np.array(splits)[order] == "val")
    counts = rng.integers(50, 3000, TRAIN + VAL)
    y = target[order]
    families = np.array([e563.canonical_family(r) for r in np.array(records)[order]])
    out = tmp_path / "e563"
    out.mkdir()
    arrays = {"train_ids": sorted_ids[train], "val_ids": sorted_ids[val]}
    for arm in worker.SCORED_ARMS:
        for cohort, rows in zip(worker.COHORTS, (train, val), strict=True):
            arrays[f"{arm}__{cohort}"] = y[rows] + rng.normal(0, 0.25, len(rows))
    np.savez_compressed(out / worker.PREDICTIONS_NAME, **arrays)
    np.savez_compressed(
        out / worker.POOL_NAME,
        slide_ids=sorted_ids,
        counts=counts,
        features=np.zeros((len(ids), 4), dtype=np.float32),
    )
    np.savez(out / "reference-head.npz", weights=np.zeros(4))
    head = sha(out / "reference-head.npz")
    manifest = out / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "experiment": "E563",
                "head_sha256": head,
                "roster_sha256": sha(roster),
                "mapping_sha256": sha(mapping),
                "artifacts": {
                    p.name: sha(p) for p in sorted(out.iterdir()) if p != manifest
                },
            }
        )
    )
    witness_cohorts = {
        cohort: e563.report(
            cohort,
            y[rows],
            families[rows],
            {arm: arrays[f"{arm}__{cohort}"] for arm in worker.SCORED_ARMS},
        )
        for cohort, rows in zip(worker.COHORTS, (train, val), strict=True)
    }
    witness_cohorts = json.loads(json.dumps(witness_cohorts))
    if tamper:
        baseline = witness_cohorts[worker.COHORTS[0]]["arm_metrics"][worker.BASELINE]
        baseline["auroc"] += 1e-6
    train_formats = np.array([f[1:] for f in formats[order][train]], dtype="<U4")
    train_years = worker.accession_years(families[train])
    monkeypatch.setattr(worker, "ROSTER_SHA256", sha(roster))
    monkeypatch.setattr(worker, "MAPPING_SHA256", sha(mapping))
    monkeypatch.setattr(worker, "SPLIT_COUNTS", {"train": TRAIN, "val": VAL})
    monkeypatch.setattr(worker, "FORMAT_SHA", worker.array_digest(train_formats))
    monkeypatch.setattr(worker, "YEAR_SHA", worker.array_digest(train_years))
    monkeypatch.setattr(
        worker,
        "FORMAT_COUNTS",
        {f: int((train_formats == f).sum()) for f in worker.FORMATS},
    )
    monkeypatch.setattr(
        worker,
        "YEAR_COUNTS",
        {
            int(k): int(v)
            for k, v in zip(*np.unique(train_years, return_counts=True), strict=True)
        },
    )
    return {
        "reference_roster": {"path": str(roster), "sha256": sha(roster)},
        "data_mapping": {"path": str(mapping), "sha256": sha(mapping)},
        "e563": {
            "manifest": {"path": str(manifest), "sha256": sha(manifest)},
            "predictions": {"path": str(out / worker.PREDICTIONS_NAME)},
            "pool": {"path": str(out / worker.POOL_NAME)},
        },
        "witness": {
            "manifest_sha256": sha(manifest),
            "head_sha256": head,
            "residual90_tiles": int(counts.sum()),
            "cohorts": witness_cohorts,
        },
    }


def test_synthetic_run_replays_e563_and_emits_no_slide_identifiers(
    tmp_path, monkeypatch
):
    result = worker.run(synthetic_inputs(tmp_path, monkeypatch))
    text = json.dumps(result, allow_nan=False)
    assert "synthetic-private" not in text and "hidden" not in text
    assert max(result["e563_replay"]["max_abs_difference"].values()) <= worker.TOL
    oof = result["cohorts"][worker.COHORTS[0]]
    assert set(oof["factors"]) == {worker.TILE, worker.FORMAT}
    assert sum(s["slides"] for s in oof["factors"][worker.TILE].values()) == TRAIN
    assert set(oof["heterogeneity"]) == {worker.TILE, worker.FORMAT}
    for test in oof["heterogeneity"].values():
        for metric in worker.METRICS:
            assert 0 < test[metric]["p"] <= test[metric]["holm_p"] <= 1
    val = result["cohorts"][worker.COHORTS[1]]
    assert "heterogeneity" not in val and set(val["factors"]) == {
        worker.TILE,
        worker.FORMAT,
    }
    assert set(result["blocked_factors"]) == set(worker.FACTORS) - {
        worker.TILE,
        worker.FORMAT,
    }
    coverage = result["join_coverage"][worker.COHORTS[0]]
    assert coverage["recorded_grade"] == {"available": 0, "total": TRAIN}
    assert result["test_inputs"] == []


def test_synthetic_run_refuses_a_witness_that_does_not_replay(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="did not replay"):
        worker.run(synthetic_inputs(tmp_path, monkeypatch, tamper=True))


def test_synthetic_run_refuses_a_changed_artifact(tmp_path, monkeypatch):
    config = synthetic_inputs(tmp_path, monkeypatch)
    with open(config["e563"]["pool"]["path"], "ab") as stream:
        stream.write(b"\0")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        worker.run(config)


# ------------------------------------------------------------------ manifest


def test_exact_offline_manifest_is_reproducible():
    file = EVIDENCE / "e590-h1-error-strata.job.json"
    job = render()
    assert file.read_text() == json.dumps(job, indent=2) + "\n"
    assert job["metadata"]["name"] == JOB
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    assert "activeDeadlineSeconds" not in job["spec"]
    pod = job["spec"]["template"]["spec"]
    assert "activeDeadlineSeconds" not in pod
    assert pod["volumes"][0]["persistentVolumeClaim"] == {
        "claimName": "projects-rw",
        "readOnly": True,
    }
    assert pod["volumes"][1]["emptyDir"] == {}
    container = pod["containers"][0]
    assert container["resources"] == {"requests": RESOURCES, "limits": RESOURCES}
    assert "ephemeral-storage" not in json.dumps(job)
    assert "sizeLimit" not in json.dumps(job)
    mounts = container["volumeMounts"]
    assert all(m.get("readOnly") for m in mounts if m["name"] == "results")
    assert not any("test" in m.get("subPath", "").split("/") for m in mounts)
    assert {
        m["subPath"].rsplit("/", 1)[1] for m in mounts if m["name"] == "results"
    } >= {"manifest.json", worker.PREDICTIONS_NAME, worker.POOL_NAME}
    annotations = job["metadata"]["annotations"]
    recorded = json.loads(
        (
            EVIDENCE / "e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
        ).read_bytes()
    )
    assert (
        annotations["mammaprint.rationai.org/e563-manifest-sha256"]
        == recorded["manifest_sha256"]
    )
