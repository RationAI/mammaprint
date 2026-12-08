import json
from dataclasses import replace

import numpy as np

from scripts.ml import render_e518_density_veto_job as e518_job
from scripts.ml import render_e541_h1_asymmetric_margins_job as job
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml import run_e541_h1_asymmetric_margins as e541


def test_frozen_proportional_quotas_and_tie_order():
    counts = (286, 286, 285, 285, 286)
    groups = list(enumerate((np.arange(n) for n in counts), 1))
    assert e541.coverage_quotas(groups) == {1: 133, 2: 133, 3: 132, 4: 132, 5: 132}
    inner = [
        (2, np.arange(285)),
        (3, np.arange(285)),
        (4, np.arange(285)),
        (5, np.arange(285)),
    ]
    assert e541.coverage_quotas(inner) == {2: 132, 3: 132, 4: 132, 5: 132}

    scores = np.array([0.2, -0.2, 0.2])
    ties = np.array(["b", "c", "a"])
    group = [(1, np.arange(3))]
    np.testing.assert_array_equal(
        e541.ranked_answers(scores, ties, group, {1: 1}, 0), [False, False, True]
    )
    np.testing.assert_array_equal(
        e541.ranked_answers(scores, ties, group, {1: 1}, 0.02), [False, True, False]
    )


def test_offset_prefers_smaller_move_and_requires_both_directional_guards():
    scores = np.array(
        [-0.40, -0.30, 0.22, 0.19, 0.16, -0.15, 0.01, 0.03, -0.02, 0.04, -0.06, 0.07]
    )
    y = np.array([-0.5, -0.5, 0.5, 0.2, 0.05, -0.50, 0.2, 0.4, -0.2, 0.4, -0.5, 0.25])
    ties = np.array([f"hash-{i}" for i in range(len(y))])
    groups = [(1, np.arange(len(y)))]
    assert e541.choose_offset(y, scores, ties, groups) == 0.02
    y[5] = 0.4
    assert e541.choose_offset(y, scores, ties, groups) == 0.0
    before = e541.outcomes(
        np.array([-0.4, -0.4, 0.4, 0.4]),
        np.array([0.4, 0.4, -0.4, -0.4]),
        np.array([1, 0, 1, 0], dtype=bool),
    )
    after = e541.outcomes(
        np.array([-0.4, -0.4, 0.4, 0.4]),
        np.array([0.4, 0.4, -0.4, -0.4]),
        np.array([0, 1, 0, 1], dtype=bool),
    )
    assert e541.guards(after, before) == {
        "preserves_total_correct": True,
        "preserves_strong_low_correct": True,
        "no_new_strong_high_misses": False,
        "no_new_strong_low_misses": False,
    }


def test_held_family_targets_cannot_change_sealed_scores_offsets_or_masks():
    rng = np.random.default_rng(42)
    n = 75
    records = np.array([f"2024/{i:04d}-1" for i in range(n)])
    records[[18, 38]] = ["2024/0002-2", "2024/0002-3"]
    data = e492.training_arrays(
        {
            "ids": np.array([f"synthetic-{i}" for i in range(n)]),
            "records": records,
            "folds": np.repeat(np.arange(1, 6), 15),
            "target": rng.uniform(0.1, 0.9, n) * np.where(np.arange(n) % 2, 1, -1),
            "format": np.where(np.arange(n) % 3, "mrxs", "tiff"),
            "years": np.resize(np.arange(2023, 2027), n),
            "density": rng.uniform(0, 3, n),
            **{key: rng.normal(size=(n, 8)).astype(np.float32) for key in e492.WIDTHS},
        },
        production=False,
    )
    scores, _ = e492.fit_nested_optimus_mitosis(data)
    masks, ledger = e541.answer_masks(data, scores)
    report = e541.evaluate(data, scores, masks, draws_count=50)
    json.dumps(report, allow_nan=False)
    assert {row["answered"] for row in report["matched_coverage"].values()} == {34}
    assert len(report["paired_contrasts"]) == 5
    for row in ledger:
        held = data.folds == row["fold"]
        family = np.isin(data.families, data.families[held])
        changed = replace(data, target=np.where(family, data.target * 11, data.target))
        new_scores, _ = e492.fit_nested_optimus_mitosis(changed)
        new_masks, new_ledger = e541.answer_masks(changed, new_scores)
        assert new_ledger[row["fold"] - 1] == row
        for key in (e492.INCUMBENT, e541.BASE, e541.DENSITY):
            np.testing.assert_array_equal(new_scores[key][held], scores[key][held])
        for arm, mask in masks.items():
            np.testing.assert_array_equal(new_masks[arm][held], mask[held])


def test_renderer_limits_e541_to_the_e518_read_scope():
    previous = e518_job.render()

    current = job.render()
    assert current["metadata"]["name"] == job.JOB
    assert current["metadata"]["namespace"] == previous["metadata"]["namespace"]
    pod = current["spec"]["template"]["spec"]
    original = previous["spec"]["template"]["spec"]
    assert not pod["automountServiceAccountToken"]
    assert pod["volumes"][0] == original["volumes"][0]
    assert pod["volumes"][1] == {"name": "scratch", "emptyDir": {}}
    assert (
        pod["containers"][0]["volumeMounts"]
        == original["containers"][0]["volumeMounts"]
    )
    resources = pod["containers"][0]["resources"]
    assert resources == {
        "requests": {"cpu": "4", "memory": "6Gi"},
        "limits": {"cpu": "4", "memory": "6Gi"},
    }
    assert "ephemeral-storage" not in json.dumps(current)
    assert "sizeLimit" not in json.dumps(pod["volumes"])
    assert "activeDeadlineSeconds" not in current["spec"]
    assert "activeDeadlineSeconds" not in pod
    assert job.ENTRY in pod["containers"][0]["args"][0]
