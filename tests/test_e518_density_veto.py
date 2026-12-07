import base64
import gzip
import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.ml import render_e518_density_veto_job as job
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml import run_e518_density_veto as e518


def test_stacker_parity_and_nested_calibration_exclude_held_families():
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
    original, _ = e492.fit_nested_optimus_mitosis(data)
    scores, veto = e518.fit(data)
    for arm, values in scores.items():
        np.testing.assert_array_equal(values, original[arm])
    for fold in range(1, 6):
        held = data.folds == fold
        excluded = np.isin(data.families, data.families[held])
        target = np.where(excluded, data.target * 11, data.target)
        changed_scores, changed_veto = e518.fit(replace(data, target=target))
        np.testing.assert_array_equal(changed_veto[held], veto[held])
        for arm, values in changed_scores.items():
            np.testing.assert_array_equal(values[held], scores[arm][held])


def test_veto_logit_requires_both_features_for_a_density_reordering():
    score = np.linspace(-1, 1, 20)
    target = np.r_[np.full(10, -0.5), np.full(10, 0.1)]
    constant = np.ones(20)
    logits = e518.veto_logit(score, constant, target, score, constant)
    assert (np.diff(logits) < 0).all()
    wrong_way = e518.veto_logit(-score, constant, target, score, constant)
    np.testing.assert_array_equal(wrong_way, np.full(20, wrong_way[0]))


@pytest.fixture
def selection():
    n = 1428
    ids = np.array([f"synthetic-{i}" for i in range(n)])
    folds = np.resize(np.arange(1, 6), n)
    base = np.linspace(0.01, 0.70, n)
    base[:400] = -np.linspace(0.001, 0.40, 400)
    masks, swaps = e518.matched_masks(ids, folds, base, base, base)
    return ids, folds, base, masks, swaps


def test_answer_budget_and_promotions_match_within_each_fold(selection):
    _, folds, base, masks, swaps = selection
    before, margin, density = (
        masks[a] for a in (e518.BASE, e518.MARGIN_VETO, e518.DENSITY_VETO)
    )
    assert before.sum() == margin.sum() == density.sum() == 662
    assert sum(value["swaps"] for value in swaps.values()) == 33
    for fold, value in swaps.items():
        rows = folds == int(fold)
        promoted_margin = rows & margin & ~before
        promoted_density = rows & density & ~before
        np.testing.assert_array_equal(promoted_margin, promoted_density)
        assert promoted_margin.sum() == value["swaps"]
        assert (base[promoted_margin] < 0).all()
        assert (base[rows & before & ~density] >= 0).all()
        assert (base[rows & before & ~margin] >= 0).all()
        assert (rows & margin).sum() == (rows & density).sum() == (rows & before).sum()


def test_ties_reproduce_the_margin_order(selection):
    ids, folds, base, _, _ = selection
    masks, _ = e518.matched_masks(ids, folds, base, base, np.zeros(len(ids)))
    np.testing.assert_array_equal(masks[e518.MARGIN_VETO], masks[e518.DENSITY_VETO])


def test_directional_guard_blocks_gain_with_a_new_strong_low_risk_miss(selection):
    ids, folds, base, masks, _ = selection
    target = np.where(base < 0, -0.4, 0.4)
    target[masks[e518.MARGIN_VETO] & ~masks[e518.DENSITY_VETO]] = -0.4
    corrected = int((masks[e518.MARGIN_VETO] & ~masks[e518.DENSITY_VETO]).sum())
    data = e492.Training(ids, ids, folds, target, None, None, None, {})
    scores = {e518.BASE: base, e518.DENSITY: base}
    result = e518.evaluate(data, scores, base, draws_count=101)
    primary = result["contrasts"][f"{e518.DENSITY_VETO}_vs_{e518.MARGIN_VETO}"]
    assert (
        primary["delta_correct_answers"]
        == result["distinct_vetoes_per_arm"]
        == corrected
    )
    assert result["passes_promotion"]
    promoted = np.flatnonzero(masks[e518.DENSITY_VETO] & ~masks[e518.BASE])
    target = target.copy()
    target[promoted[0]] = 0.4
    result = e518.evaluate(replace(data, target=target), scores, base, draws_count=101)
    gates = result["promotion_gates"]
    assert gates["delta_agreement_vs_original_at_least_one_pp"]
    assert gates["zero_cutoff_scores_and_calls_identical"]
    assert gates["no_introduced_strong_high_risk_misses"]
    assert not gates["no_introduced_strong_low_risk_misses"]
    assert not result["passes_promotion"]


def test_render_is_read_only_on_project_storage_and_pins_payload():
    manifest = job.render()
    pod = manifest["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert manifest["metadata"]["namespace"] == "rationai-jobs-ns"
    assert container["resources"]["limits"] == {"cpu": "4", "memory": "6Gi"}
    assert not pod["automountServiceAccountToken"]
    assert pod["volumes"][0]["persistentVolumeClaim"]["readOnly"]
    mounts = container["volumeMounts"]
    assert len(mounts) == 7
    assert all(mount["readOnly"] for mount in mounts if mount["name"] == "results")
    assert f"/scratch/{job.OUTPUT}" in container["args"][0]
    env = {item["name"]: item["value"] for item in container["env"]}
    payload = base64.b64decode(
        "".join(env[name] for name in sorted(env) if name.startswith(job.PAYLOAD_ENV))
    )
    assert (
        hashlib.sha256(payload).hexdigest()
        == manifest["metadata"]["annotations"][
            "mammaprint.rationai.org/source-payload-sha256"
        ]
    )
    files = json.loads(gzip.decompress(payload))
    assert files[job.ENTRY.replace(".", "/") + ".py"]
    assert hashlib.sha256(files[job.LOCK].encode()).hexdigest() == job.LOCK_SHA
