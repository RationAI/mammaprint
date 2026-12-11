"""Offline synthetic tests for the E587 metric panel worker and its Job renderer."""

import base64
import csv
import gzip
import inspect
import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
    r2_score,
    roc_auc_score,
)

from preprocessing.slide_statistics import file_digest
from scripts.ml import backfill_e311_tier_magnitude_intervals as e311
from scripts.ml import run_e587_h1_metric_panel as worker
from scripts.ml.backfill_e287_a2_reporting_intervals import correlation, measure
from scripts.ml.backfill_e311_tier_magnitude_intervals import tiers
from scripts.ml.fit_magnification_mask_screen import auc_draws, stratified_record_draws
from scripts.ml.render_e587_h1_metric_panel_job import JOB, render
from scripts.ml.render_magnification_mask_screen_jobs import PAYLOAD_ENV, ROOT
from scripts.ml.run_e563_h1_residual90_ridge import (
    arm_metrics,
    draw_digest,
    paired_contrast,
)


def cohort(n=400, seed=0):
    """Index-like targets and a shrunk noisy score, with ties in both."""
    rng = np.random.default_rng(seed)
    target = np.round(rng.normal(0.0, 0.35, n), 2)
    score = np.round(0.6 * target + rng.normal(0.0, 0.15, n), 2)
    return target, score


def test_copied_e311_and_e287_definitions_are_unchanged():
    for name in ("tiers", "kappa", "intervals"):
        assert inspect.getsource(getattr(worker, name)) == inspect.getsource(
            getattr(e311, name)
        )
    target, score = cohort()
    assert worker.correlation(target, score) == correlation(target, score)
    samples = np.r_[np.arange(98.0), np.nan, np.nan]
    assert worker.intervals(samples, 100) == e311.intervals(samples, 100)
    assert worker.intervals(samples[:94], 100)["ci95"] is None


def test_panel_matches_sklearn_scipy_and_e287():
    target, score = cohort()
    got = worker.panel(target, score)
    labels, calls = target >= 0, score >= 0
    slope, intercept = np.polyfit(score, target, 1)
    reference = {
        "auroc": roc_auc_score(labels, score),
        "index_mae": np.abs(target - score).mean(),
        "pearson": pearsonr(target, score).statistic,
        "spearman": spearmanr(target, score).statistic,
        "r_squared": r2_score(target, score),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "auprc_low_risk_positive": average_precision_score(labels, score),
        "auprc_high_risk_positive": average_precision_score(~labels, -score),
        "mcc": matthews_corrcoef(labels, calls),
        "balanced_accuracy": balanced_accuracy_score(labels, calls),
        "sign_kappa": cohen_kappa_score(labels, calls),
        "four_tier_exact_accuracy": np.mean(tiers(target) == tiers(score)),
        "four_tier_kappa": cohen_kappa_score(tiers(target), tiers(score)),
        "wrong_sign_rate": np.mean(labels != calls),
        "strong_high_risk_miss_rate": np.mean(calls[target <= -0.30]),
        "strong_low_risk_flag_rate": np.mean(~calls[target >= 0.30]),
    }
    recorded, predicted = np.abs(target) < 0.15, np.abs(score) < 0.155
    reference["auroc_recorded_band"] = roc_auc_score(labels[recorded], score[recorded])
    reference["auroc_predicted_band"] = roc_auc_score(
        labels[predicted], score[predicted]
    )
    for cutoff in worker.CUTOFFS:
        reference[worker.cutoff_name(cutoff)] = roc_auc_score(target >= cutoff, score)
    shared = measure(target, score)
    reference_e287 = {
        "index_mae": shared["mae"],
        "pearson": shared["pearson"],
        "spearman": shared["spearman"],
        "sign_kappa": shared["sign_kappa"],
        "wrong_sign_rate": 1 - shared["sign_accuracy"],
    }
    covariance = np.cov(target, score, bias=True)
    reference["lin_ccc"] = (
        2
        * covariance[0, 1]
        / (covariance[0, 0] + covariance[1, 1] + (target.mean() - score.mean()) ** 2)
    )
    assert set(got) == set(reference)
    for name, value in (reference | reference_e287).items():
        assert got[name] == pytest.approx(value, abs=1e-12), name
    assert got["auroc_cutoff_+0.0"] == got["auroc"]


def test_hand_computed_regression_metrics():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    score = target + 1
    # Population moments: both variances and the covariance are 1.25, mean shift 1.
    assert worker.concordance(target, score) == pytest.approx(2.5 / 3.5)
    assert worker.calibration(target, score) == pytest.approx((1.0, -1.0))
    assert worker.r_squared(target, score) == pytest.approx(1 - 4 / 5)
    assert worker.concordance(target, target) == pytest.approx(1.0)
    labels = np.array([True, False, True, False])
    ranked = np.array([0.9, 0.8, 0.7, 0.1])
    assert worker.average_precision(labels, ranked) == pytest.approx(0.5 + 0.5 * 2 / 3)
    tied = np.array([0.5, 0.5, 0.5, 0.1])
    assert worker.average_precision(labels, tied) == pytest.approx(
        average_precision_score(labels, tied)
    )
    calls = np.array([True, True, False, False])
    # 2x2 table tp=1, fp=1, fn=1, tn=1: kappa and MCC are both zero.
    assert worker.sign_kappa(labels, calls) == pytest.approx(0.0)
    assert worker.matthews(labels, calls) == pytest.approx(0.0)
    assert np.isnan(worker.auroc(np.ones(3, bool), np.arange(3.0)))


def test_bootstrap_auroc_runs_through_the_shared_paired_draws():
    target, score = cohort(240, seed=3)
    families = np.arange(240) // 2
    draws = stratified_record_draws(target >= 0, families, 50, worker.SEED)
    samples = worker.bootstrap(target, score, draws)
    np.testing.assert_allclose(
        samples["auroc"], auc_draws(target >= 0, score, draws), rtol=0, atol=1e-12
    )
    assert samples["lin_ccc"][0] == pytest.approx(
        worker.concordance(target[draws[0]], score[draws[0]])
    )


def test_class_minimum_skips_bands_and_cutoffs():
    target = np.arange(-70, 71) / 100
    score = target.copy()
    gates = worker.support(target, score, 30)
    assert gates["auroc_cutoff_-0.6"] == {
        "at_or_above": 131,
        "below": 10,
        "evaluable": False,
    }
    assert gates["auroc_cutoff_+0.0"]["evaluable"]
    band = gates["auroc_recorded_band"]
    assert (band["slides"], band["low_risk"], band["high_risk"]) == (29, 15, 14)
    assert not band["evaluable"]
    assert worker.support(target, score, 14)["auroc_recorded_band"]["evaluable"]
    described = worker.describe(
        worker.panel(target, score),
        worker.bootstrap(target, score, [np.arange(141)] * 20),
        gates,
    )
    assert described["auroc_cutoff_-0.6"] == {
        "estimate": None,
        "ci95": None,
        "skipped": "class minimum",
    }
    assert described["auroc"]["estimate"] == 1.0


def test_contrast_flags_opposite_direction_and_near_zero_subgroups():
    target, score = cohort(200, seed=5)
    names = list(worker.panel(target, score))
    gates = worker.support(target, score, 0)
    rng = np.random.default_rng(0)
    point = {arm: dict.fromkeys(names, 0.5) for arm in worker.ARMS}
    samples = {arm: {n: np.full(100, 0.5) for n in names} for arm in worker.ARMS}
    for arm in worker.ARMS:
        for n in ("calibration_slope", "calibration_intercept"):
            point[arm][n] = 1.0 if n == "calibration_slope" else 0.0
            samples[arm][n] = np.full(100, point[arm][n])
    up = 0.02 + rng.uniform(0, 0.01, 100)
    point[worker.H1]["auroc"] = 0.52
    samples[worker.H1]["auroc"] = 0.5 + up
    point[worker.H1]["index_mae"] = 0.52  # Worse, with a CI above zero.
    samples[worker.H1]["index_mae"] = 0.5 + up
    point[worker.H1]["calibration_slope"] = 1.2  # Unoriented raw; error grows.
    samples[worker.H1]["calibration_slope"] = 1.0 + 10 * up
    samples[worker.H1]["auroc_recorded_band"] = 0.5 + rng.normal(0, 0.01, 100)
    samples[worker.H1]["auroc_cutoff_+0.4"] = 0.5 + rng.normal(0, 0.01, 100)
    rows, flags = worker.contrast_panel(
        point, samples, dict.fromkeys(worker.ARMS, gates)
    )
    assert rows["auroc"]["delta"] == pytest.approx(0.02)
    assert flags["opposite_to_delta_auroc"] == [
        "calibration_slope_abs_error",
        "index_mae",
    ]
    assert flags["near_zero_while_whole_range_is_not"][:1] == ["auroc_recorded_band"]
    assert "auroc_cutoff_+0.4" in flags["near_zero_while_whole_range_is_not"]
    assert "auroc_cutoff_+0.1" not in flags["near_zero_while_whole_range_is_not"]


def test_strong_transitions_count_corrections_and_introductions():
    target = np.array([-0.5, -0.4, -0.35, 0.4, 0.5, 0.1])
    reference = np.array([0.1, 0.1, -0.1, -0.1, 0.2, 0.1])
    candidate = np.array([-0.1, 0.1, 0.1, 0.1, -0.2, 0.1])
    result = worker.strong_transitions(target, candidate, reference)
    assert result["strong_high_risk_misses"] == {
        "reference": 2,
        "candidate": 2,
        "corrected": 1,
        "introduced": 1,
    }
    assert result["strong_low_risk_flags"] == {
        "reference": 1,
        "candidate": 1,
        "corrected": 1,
        "introduced": 1,
    }


# ------------------------------------------------------------------ end to end


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


@pytest.fixture
def e563_outputs(tmp_path, monkeypatch):
    """A synthetic E563 output root, roster and mapping, with the pins patched."""
    counts = {"train": 120, "val": 60}
    monkeypatch.setattr(worker, "SPLIT_COUNTS", counts)
    monkeypatch.setattr(worker, "DRAWS", 40)
    monkeypatch.setattr(worker, "MIN_CLASS", dict.fromkeys(worker.COHORTS, 5))
    rng = np.random.default_rng(11)
    roster, mapping, ids, split = [], [], [], []
    for i in range(sum(counts.values())):
        scope = "train" if i < counts["train"] else "val"
        slide, record = f"synthetic-private-{i:03d}", f"2020/{i // 2}-{i % 2}"
        fold = 1 + (i // 2) % 5 if scope == "train" else 0
        roster.append((slide, scope, record, fold))
        mapping.append((f"/slides/{slide}.mrxs", scope, record, rng.normal(0, 0.35)))
        ids.append(slide)
        split.append(scope)
    mapping.append(("/slides/synthetic-test-0.mrxs", "test", "2099/1", "not-a-label"))
    write_csv(
        tmp_path / "roster.csv", ("slide_id", "split", "record_num", "fold"), roster
    )
    write_csv(
        tmp_path / "data_mapping.csv",
        ("path", "split", "record_num", "mammaprint_index"),
        mapping,
    )
    order = np.argsort(ids)
    ids, split = np.array(ids)[order], np.array(split)[order]
    target = np.array([row[3] for row in mapping[:-1]], dtype=float)[order]
    families = np.array([row[2].split("-")[0] for row in roster])[order]
    out = tmp_path / "e563"
    out.mkdir()
    saved, expected = {}, {}
    for cohort, scope in zip(worker.COHORTS, counts, strict=True):
        rows = split == scope
        y = target[rows]
        scores = {
            worker.H1: 0.6 * y + rng.normal(0, 0.12, len(y)),
            worker.VIRCHOW: 0.55 * y + rng.normal(0, 0.15, len(y)),
        }
        draws = stratified_record_draws(y >= 0, families[rows], 40, worker.SEED)
        contrast = paired_contrast(y, scores[worker.H1], scores[worker.VIRCHOW], draws)
        expected[cohort] = {
            "bootstrap_draw_sha256": draw_digest(draws),
            "arm_metrics": {arm: arm_metrics(y, s) for arm, s in scores.items()},
            "contrast": {k: contrast[k] for k in worker.REPLAY_CONTRAST},
        }
        saved |= {f"{arm}__{cohort}": s for arm, s in scores.items()}
    np.savez_compressed(
        out / "predictions.private.npz",
        train_ids=ids[split == "train"],
        val_ids=ids[split == "val"],
        **saved,
    )
    roster_sha = file_digest(tmp_path / "roster.csv")
    mapping_sha = file_digest(tmp_path / "data_mapping.csv")
    (out / "aggregate.json").write_text(
        json.dumps(
            {
                "experiment": "E563",
                "head_sha256": "0" * 64,
                "paired_family_bootstrap_draws": 40,
                "paired_family_bootstrap_seed": worker.SEED,
                "cohorts": expected,
            }
        )
    )
    manifest = {
        "experiment": "E563",
        "head_sha256": "0" * 64,
        "roster_sha256": roster_sha,
        "mapping_sha256": mapping_sha,
        "artifacts": {
            name: file_digest(out / name)
            for name in ("aggregate.json", "predictions.private.npz")
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest))
    manifest_sha = file_digest(out / "manifest.json")
    monkeypatch.setattr(worker, "ROSTER_SHA256", roster_sha)
    monkeypatch.setattr(worker, "MAPPING_SHA256", mapping_sha)
    monkeypatch.setattr(worker, "E563_MANIFEST_SHA256", manifest_sha)
    config = {
        "reference_roster": {
            "path": str(tmp_path / "roster.csv"),
            "sha256": roster_sha,
        },
        "data_mapping": {
            "path": str(tmp_path / "data_mapping.csv"),
            "sha256": mapping_sha,
        },
        "e563": {
            "manifest": {"path": str(out / "manifest.json"), "sha256": manifest_sha},
            "predictions": {"path": str(out / "predictions.private.npz")},
            "aggregate": {"path": str(out / "aggregate.json")},
        },
        "expected": expected,
    }
    return config, tmp_path


def test_end_to_end_replays_e563_and_emits_no_slide_identifiers(e563_outputs):
    config, root = e563_outputs
    aggregate = worker.run(config, root / "result")
    text = json.dumps(aggregate, allow_nan=False)
    assert "synthetic-private" not in text and "synthetic-test" not in text
    assert aggregate["test_inputs"] == []
    oof = aggregate["cohorts"]["grouped_oof_1428"]
    assert oof["slides"] == 120 and oof["families"] == 60
    assert max(oof["e563_replay"]["max_abs_difference"].values()) <= worker.TOL
    panel = oof["arms"][worker.H1]["panel"]
    assert panel["lin_ccc"]["valid_draws"] == 40
    assert panel["lin_ccc"]["ci95"][0] <= panel["lin_ccc"]["estimate"]
    assert "auroc" in oof["contrast"]["panel"]
    written = json.loads((root / "result" / "aggregate.json").read_text())
    assert written["cohorts"] == json.loads(json.dumps(aggregate["cohorts"]))
    manifest = json.loads((root / "result" / "manifest.json").read_text())
    assert manifest["artifacts"]["aggregate.json"] == file_digest(
        root / "result" / "aggregate.json"
    )


def test_replay_mismatch_stops_before_any_new_metric(e563_outputs, monkeypatch):
    config, root = e563_outputs
    config["expected"]["validation_304"]["arm_metrics"][worker.H1]["wrong_signs"] += 1
    called = []
    monkeypatch.setattr(worker, "bootstrap", lambda *a: called.append(a))
    with pytest.raises(ValueError, match="aggregate differs from the evidence"):
        worker.run(config, root / "result")
    assert not called and not (root / "result").exists()
    target = np.array([-0.4, -0.1, 0.2, 0.5])
    score = np.array([-0.3, 0.1, 0.1, 0.4])
    expected = {"arm": arm_metrics(target, score)}
    assert worker.replay(target, {"arm": score}, expected) == {"arm": 0.0}
    expected["arm"]["index_mae"] += 2e-10
    with pytest.raises(ValueError, match="did not replay"):
        worker.replay(target, {"arm": score}, expected)


def test_artifacts_are_checked_against_the_manifest(e563_outputs):
    config, root = e563_outputs
    with (root / "e563" / "aggregate.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        worker.run(config, root / "result")
    config["e563"]["manifest"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="pinned E563 manifest"):
        worker.run(config, root / "result")


# ------------------------------------------------------------------ manifest


def test_exact_offline_manifest_is_reproducible_and_unbounded():
    file = ROOT / "outputs/experiment-overview/evidence/e587-h1-metric-panel.job.json"
    job = render()
    assert file.read_text() == json.dumps(job, indent=2) + "\n"
    assert job["metadata"]["name"] == JOB
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    assert "ephemeral-storage" not in json.dumps(job)
    assert "activeDeadlineSeconds" not in job["spec"]
    pod = job["spec"]["template"]["spec"]
    assert "activeDeadlineSeconds" not in pod
    assert pod["volumes"][1]["emptyDir"] == {}
    container = pod["containers"][0]
    assert container["resources"] == {
        "requests": {"cpu": "2", "memory": "4Gi"},
        "limits": {"cpu": "2", "memory": "4Gi"},
    }
    inputs = [
        m for m in container["volumeMounts"] if m["mountPath"].startswith("/fit-input")
    ]
    assert all(m["readOnly"] for m in inputs)
    assert {m["subPath"].rsplit("/", 1)[-1] for m in inputs} == {
        "roster.csv",
        "data_mapping.csv",
        "manifest.json",
        "predictions.private.npz",
        "aggregate.json",
    }
    assert "test" not in json.dumps(container["volumeMounts"])


def test_payload_imports_the_worker_from_its_own_files(tmp_path):
    job = render()
    env = job["spec"]["template"]["spec"]["containers"][0]["env"]
    payload = next(item["value"] for item in env if item["name"] == PAYLOAD_ENV)
    files = json.loads(gzip.decompress(base64.b64decode(payload)))
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    config = json.loads(files["screen-config.json"])
    assert config["e563"]["manifest"]["sha256"] == worker.E563_MANIFEST_SHA256
    assert (
        config["expected"]["grouped_oof_1428"]["arm_metrics"][worker.H1]["wrong_signs"]
        == 333
    )
    probe = (
        "import sys, pathlib; import scripts.ml.run_e587_h1_metric_panel; "
        "root = pathlib.Path.cwd().resolve(); "
        "local = [m.__file__ for m in list(sys.modules.values()) "
        "if getattr(m, '__name__', '').split('.')[0] in ('scripts', 'ml', 'preprocessing') "
        "and getattr(m, '__file__', None)]; "
        "assert local and all(pathlib.Path(f).resolve().is_relative_to(root) for f in local), local"
    )
    subprocess.run(
        [sys.executable, "-c", probe], cwd=tmp_path, check=True, env={"PATH": ""}
    )
