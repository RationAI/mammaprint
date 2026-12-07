import base64
import gzip
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from ml.ridge_screening import ridge_path
from scripts.ml import render_e535_h1_l4_context_job as renderer
from scripts.ml import run_e535_h1_l4_context as experiment
from scripts.ml.fit_optimus_l1_benchmark import cross_validation


def archive(
    path, *, compressed=False, policies=experiment.L4_POLICIES, ids=None, counts=None
):
    ids = np.array(["b", "c", "a"] if ids is None else ids)
    features = np.full((5, 3, 2), np.nan, dtype="<f4")
    features[1] = np.arange(6).reshape(3, 2)
    all_counts = np.full((5, 3), -1, dtype="<i8")
    all_counts[1] = [3, 4, 5] if counts is None else counts
    writer = np.savez_compressed if compressed else np.savez
    writer(
        path, slide_ids=ids, policy_ids=policies, features=features, counts=all_counts
    )
    return path


def test_e40_projection_matches_selected_slab_only(tmp_path, monkeypatch):
    path = archive(tmp_path / "pool.npz")
    read_array = np.lib.format.read_array
    touched = []

    def metadata_only(stream, *args, **kwargs):
        touched.append(stream.name)
        assert stream.name in ("slide_ids.npy", "policy_ids.npy")
        return read_array(stream, *args, **kwargs)

    monkeypatch.setattr(np.lib.format, "read_array", metadata_only)
    means = experiment.read_l4(path, np.array(["a", "b", "c"]), width=2, tiles=12)
    assert_array_equal(means, [[4, 5], [0, 1], [2, 3]])
    assert touched == ["slide_ids.npy", "policy_ids.npy"]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"compressed": True}, "e40_zip_layout"),
        ({"ids": ["b", "c", "c"]}, "e40_training_roster"),
        ({"policies": list(reversed(experiment.L4_POLICIES))}, "e40_policy_order"),
        ({"counts": [0, 4, 8]}, "e40_cm5_tile_counts"),
        ({"counts": [3, 4, 6]}, "e40_cm5_tile_counts"),
    ],
)
def test_e40_projection_fails_closed(tmp_path, kwargs, error):
    path = archive(tmp_path / "pool.npz", **kwargs)
    with pytest.raises(ValueError, match=error):
        experiment.read_l4(path, np.array(["a", "b", "c"]), width=2, tiles=12)


def test_e40_receipt_binds_named_pool_and_common_source():
    receipt = experiment.L4_RECEIPT_FIELDS | {
        "pooled_tile_counts": {"cm5": experiment.L4_TILES},
        "cm5_reference_comparison": {"mode": "common_source_descriptive"},
        "pooled_bytes": 100,
    }
    experiment.verify_l4_receipt(receipt, 100)
    with pytest.raises(ValueError, match="provenance"):
        experiment.verify_l4_receipt(receipt, 101)
    with pytest.raises(ValueError, match="provenance"):
        experiment.verify_l4_receipt(receipt | {"scope": "all"}, 100)


def training_fixture():
    rng = np.random.default_rng(535)
    h1 = rng.normal(size=(50, 8))
    l4 = rng.normal(size=(50, 12))
    target = np.tile((-0.60, -0.37, 0.18, 0.42, 0.55), 10)
    families = np.arange(50)
    families[[10, 23]] = [0, 17]
    folds = np.repeat(np.arange(1, 6), 10)
    return h1, l4, target, families, folds


def direct_heads(h1, l4, target, fit, held):
    normalized_alpha = np.square(h1[fit] - h1[fit].mean(axis=0)).sum(axis=1).mean()
    columns = []
    for x, alpha in ((h1, normalized_alpha), (l4, 100.0)):
        weight, intercept = ridge_path(x[fit], target[fit], (alpha,))
        columns.append((x[held] @ weight + intercept)[:, 0])
    return np.column_stack(columns)


def test_nested_fits_match_primal_and_do_not_learn_from_outer_hold():
    h1, l4, target, families, folds = training_fixture()
    scores, ledger = experiment.fit_nested(h1, l4, target, families, folds)
    _, fit, held = cross_validation(np.arange(50), folds, families, target)[0]
    column = direct_heads(h1, l4, target, fit, held)
    assert_allclose(scores[experiment.H1][held], column[:, 0], rtol=0, atol=1e-12)
    assert 10 not in fit
    training = np.empty((len(h1), 2))
    for _, fit2, held2 in cross_validation(fit, folds, families, target):
        assert set(families[fit2]).isdisjoint(families[held])
        training[held2] = direct_heads(h1, l4, target, fit2, held2)
    train_columns = training[fit]
    for name, width in ((experiment.CONTROL, 1), (experiment.CANDIDATE, 2)):
        fit_cols = train_columns[:, :width]
        fit_mean, fit_sd = fit_cols.mean(axis=0), fit_cols.std(axis=0)
        coef, intercept = ridge_path(
            (fit_cols - fit_mean) / fit_sd, target[fit], (10.0,)
        )
        expected = (((column[:, :width] - fit_mean) / fit_sd) @ coef + intercept)[:, 0]
        assert_allclose(scores[name][held], expected, rtol=0, atol=1e-12)
    changed = target.copy()
    changed[held] = -target[held] - 0.01
    again, other = experiment.fit_nested(h1, l4, changed, families, folds)
    assert ledger[0] == other[0]
    for arm in scores:
        assert_array_equal(scores[arm][held], again[arm][held])


def test_all_arms_identical_fails_development_gate():
    h1, l4, target, families, folds = training_fixture()
    scores, _ = experiment.fit_nested(h1, l4, target, families, folds)
    ids = np.array([f"p{i}" for i in range(len(target))])
    same = dict.fromkeys(scores, scores[experiment.H1])
    receipt = experiment.evaluate(target, ids, families, same, draws_count=31)
    assert not receipt["passes"]
    for result in receipt["gates"].values():
        assert not result["fewer_strong_high_risk_misses_both_policies"]
        assert not result["mae_95_upper_below_zero"]
        assert result["zero_introduced_strong_misses_both_policies"]
    assert (
        len({value["answer_mask_sha256"] for value in receipt["masks"].values()}) == 1
    )
    assert receipt == experiment.evaluate(target, ids, families, same, draws_count=31)


def test_common_answer_gate_distinguishes_correction_from_deferral():
    target = np.array([-0.5, -0.4, -0.6, 0.6, 0.7])
    before = np.array([0.3, -0.4, -0.1, 0.5, 0.4])
    after = np.array([-0.1, -0.4, -0.2, 0.5, 0.4])
    before_keep = np.array([True, True, False, True, True])
    after_keep = np.array([False, True, True, True, True])
    moved = experiment.endpoints(
        target, before, after, before_keep, after_keep, [np.arange(5)]
    )
    unchanged = experiment.endpoints(
        target, before, after, before_keep, before_keep, [np.arange(5)]
    )
    high = moved["strong_high_risk"]
    assert high["after_correct"] > high["before_correct"]
    assert high["removed_by_deferral"] == 1
    assert high["corrected_on_common_answers"] == 0
    assert unchanged["strong_high_risk"]["corrected_on_common_answers"] == 1


def test_synthetic_runner_writes_aggregate_only(tmp_path, monkeypatch, capsys):
    h1, l4, target, families, folds = training_fixture()
    ids = np.array([f"p{i}" for i in range(len(target))])
    reference = experiment.fit_nested(h1, l4, target, families, folds)[0][experiment.H1]
    keep = experiment.fixed_coverage_mask(reference, ids)
    monkeypatch.setattr(experiment, "ANSWERS", int(keep.sum()))
    monkeypatch.setattr(
        experiment,
        "E503_MATCHED_COUNTS",
        experiment.anchor_counts(target, reference, keep),
    )
    monkeypatch.setattr(
        experiment,
        "read_inputs",
        lambda paths: (ids, families, folds, target, reference, h1, l4),
    )
    config = tmp_path / "scope.json"
    config.write_text("{}")
    output = tmp_path / "aggregate.json"
    monkeypatch.setattr(
        sys, "argv", ["e535", "--config", str(config), "--output", str(output)]
    )
    experiment.main()
    receipt = json.loads(output.read_text())
    assert receipt == json.loads(capsys.readouterr().out)
    assert receipt["e503_parity_max_abs_delta"] < 1e-12
    assert len(receipt["original_training_folds"]) == 5
    assert receipt["archived_validation_values_decoded"] == []
    assert "p0" not in output.read_text()
    assert {path.name for path in tmp_path.iterdir()} == {"scope.json", "aggregate.json"}


def test_renderer_embeds_exact_worker_and_mounts_only_pinned_inputs():
    job = renderer.render()
    spec = job["spec"]
    host = spec["template"]["spec"]
    (container,) = host["containers"]
    assert (spec["activeDeadlineSeconds"], spec["backoffLimit"]) == (3600, 0)
    assert host["automountServiceAccountToken"] is False
    assert container["resources"]["requests"] == {
        "cpu": "4",
        "memory": "6Gi",
        "ephemeral-storage": "4Gi",
    }
    assert set(renderer.MOUNTS) == {
        "roster",
        "e508_lock",
        "e503_training",
        "cm5_manifest",
        "cm5_pool",
        "e492_receipt",
        "l4_manifest",
        "l4_pool",
    }
    assert container["volumeMounts"] == [
        {
            "name": "results",
            "mountPath": f"/inputs/{name}",
            "subPath": path,
            "readOnly": True,
        }
        for name, path in renderer.MOUNTS.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    segments = [
        e["value"]
        for e in container["env"]
        if e["name"].startswith(renderer.PAYLOAD_ENV)
    ]
    encoded = base64.b64decode("".join(segments), validate=True)
    assert (
        sha256(encoded).hexdigest()
        == job["metadata"]["annotations"][
            "mammaprint.rationai.org/source-payload-sha256"
        ]
    )
    package = json.loads(gzip.decompress(encoded))
    for name, source in package.items():
        if name == renderer.CONFIG_NAME:
            assert json.loads(source) == {k: f"/inputs/{k}" for k in renderer.MOUNTS}
        else:
            assert source.encode() == (Path(renderer.ROOT) / name).read_bytes()
