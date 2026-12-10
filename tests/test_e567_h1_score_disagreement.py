import json

import numpy as np
import pytest

from scripts.ml import run_e567_h1_score_disagreement as worker
from scripts.ml.render_e567_h1_score_disagreement_job import JOB, render
from scripts.ml.render_magnification_mask_screen_jobs import ROOT


def test_frozen_budget_and_tie_break_are_stable():
    for size, budget in ((1428, 662), (304, 140)):
        slides = np.array([f"fixture-{i}" for i in range(size)])
        scores = np.resize([-0.5, 0.5, 1.0, -0.2], size)
        keep = worker.coverage_mask(scores, slides)
        assert keep.sum() == budget
        assert np.min(np.abs(scores[keep])) >= np.max(np.abs(scores[~keep]))
        shuffled = np.random.default_rng(42).permutation(size)
        np.testing.assert_array_equal(
            worker.coverage_mask(scores[shuffled], slides[shuffled]), keep[shuffled]
        )


def test_miss_transitions_keep_changed_calls_separate_from_deferrals():
    target = np.array([-0.4] * 4 + [0.4] * 2)
    reference = np.array([0.3, -0.3, 0.3, -0.3, 0.2, 0.2])
    candidate = np.array([-0.3, 0.3, -0.3, 0.3, 0.2, 0.2])
    before = np.array([True, True, True, False, True, False])
    after = np.array([True, True, False, True, True, False])
    result = worker.compare(target, reference, candidate, before, after, [np.arange(6)])
    assert result["shared_answers"] == 3
    assert result["newly_deferred"] == result["newly_answered"] == 1
    assert result["all_score_sign_disagreements"] == 4
    assert result["shared_answer_sign_disagreements"] == 2
    high = result["strong_directions"]["strong_high_risk"]
    for endpoint in (
        "misses_corrected_by_changed_call",
        "misses_introduced_by_changed_call",
        "misses_removed_by_deferral",
        "misses_introduced_by_new_answer",
        "newly_deferred",
        "newly_answered",
    ):
        assert high[endpoint] == 1
    assert high["baseline_misses"] == high["candidate_misses"] == 2
    assert high["paired_miss_fraction_of_all_strong_cases"] == {
        "delta": 0.0,
        "ci95": [0.0, 0.0],
    }


def test_aggregate_requires_replay_and_emits_no_slide_identifiers(monkeypatch):
    monkeypatch.setattr(worker, "DRAWS", 30)
    ids = np.array([f"synthetic-private-{i}" for i in range(24)])
    families = np.arange(24)
    target = np.resize([-0.4, 0.5, -0.2, 0.1], 24)
    base = np.linspace(-0.5, 0.5, len(ids))
    strict = np.roll(base, 4)
    scores = {
        worker.BASELINE: base,
        worker.AND: strict,
        worker.BLEND: (base + strict) / 2,
    }
    expected = {
        arm: {"auroc": worker.arm_metrics(target, score)["auroc"]}
        for arm, score in scores.items()
    }
    result = worker.summarize(ids, target, families, scores, expected)
    assert all(arm["answered"] == 11 for arm in result["matched_coverage"].values())
    assert "synthetic-private" not in json.dumps(result, allow_nan=False)
    expected[worker.AND]["auroc"] = -1
    with pytest.raises(ValueError, match="did not replay"):
        worker.summarize(ids, target, families, scores, expected)


def test_exact_offline_manifest_is_reproducible():
    file = (
        ROOT
        / "outputs/experiment-overview/evidence/e567-h1-score-disagreement.job.json"
    )
    job = render()
    assert file.read_text() == json.dumps(job, indent=2) + "\n"
    assert job["metadata"]["name"] == JOB
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    assert "activeDeadlineSeconds" not in job["spec"]
    pod = job["spec"]["template"]["spec"]
    assert "activeDeadlineSeconds" not in pod
    assert pod["volumes"][0]["persistentVolumeClaim"]["readOnly"]
    assert pod["volumes"][1]["emptyDir"] == {}
    assert pod["containers"][0]["resources"] == {
        "requests": {"cpu": "4", "memory": "8Gi"},
        "limits": {"cpu": "4", "memory": "8Gi"},
    }
