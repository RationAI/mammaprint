import hashlib
import json

import numpy as np
import pytest

from scripts.ml import render_e512_protected_density_job as job
from scripts.ml import run_e512_protected_density as replay
from scripts.ml.e147_cluster_feature_contract import canonical_sha


def test_density_cap_preserves_high_risk_calls_and_limits_only_risk_reduction():
    base = np.array([-0.2, -0.2, -0.2, -1e-10, 0, 0.1, 0.1])
    density = np.array([0.3, -0.15, -0.3, 0.3, 0.3, 0.4, -0.05])
    scores = replay.corrected_scores(base, density)
    np.testing.assert_allclose(
        scores[replay.CAPPED], [-0.1, -0.15, -0.3, -5e-11, 0, 0.15, -0.05]
    )
    np.testing.assert_array_equal(
        scores[replay.REVERT], [-0.2, -0.15, -0.3, -1e-10, 0.3, 0.4, -0.05]
    )
    for arm in scores.values():
        assert np.all(arm[base < 0] < 0)


def test_evaluate_reports_directional_misses_and_matched_coverage():
    ids = np.array(list("abcdef"))
    families = np.array(["a", "bf", "c", "d", "e", "bf"])
    target = np.array([-0.4, -0.35, -0.1, 0.2, 0.32, 0.4])
    base = np.array([-0.5, 0.3, -0.05, 0.2, 0.27, -0.15])
    density = np.array([0.15, -0.3, -0.4, 0.07, 0.45, 0.5])
    original = {replay.OPTIMUS: base, replay.DENSITY: density, replay.INCUMBENT: base}
    report = replay.evaluate(ids, families, target, original, draws_count=35)
    assert report["base_high_risk_calls_lost"] == 0
    expected = report["contrasts"][f"{replay.CAPPED}_vs_{replay.OPTIMUS}"]
    assert expected["strong_high_risk"]["introduced"] == 0
    assert expected["strong_high_risk"]["corrected"] == 1
    assert expected["strong_low_risk"]["introduced"] == 0
    old = report["contrasts"][f"{replay.DENSITY}_vs_{replay.OPTIMUS}"]
    assert old["strong_high_risk"]["introduced"] == 1
    assert {m["answered"] for m in report["matched_coverage"].values()} == {2}
    assert report["passes_promotion"] == all(report["promotion_gates"].values())


@pytest.mark.parametrize("target_drift", [False, True])
def test_replay_binds_e492_scores_and_labels_to_e508_training_lock(
    tmp_path, monkeypatch, target_drift
):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def store(directory, name, data):
        path = directory / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return digest(path)

    e492, e508 = (tmp_path / name for name in ("e492", "e508"))
    e492.mkdir()
    e508.mkdir()
    ids = np.array(list("abcdef"))
    folds = np.array([1, 2, 3, 4, 5, 5], dtype="<i8")
    target = np.linspace(-0.5, 0.5, len(ids), dtype="<f8")
    monkeypatch.setattr(replay, "TRAIN_ROWS", len(ids))
    monkeypatch.setattr(replay, "TRAIN_FAMILIES", len(ids))
    scores_path = e492 / "predictions.private.npz"
    np.savez(
        scores_path, ids=ids, folds=folds, **dict.fromkeys(replay.E492_ARMS, target)
    )
    receipt_sha = store(
        e492,
        "training-input-receipt.json",
        {
            "scope": "train_only",
            "canonical_training_order_sha256": canonical_sha(ids.tolist()),
            "arrays": {
                name: {"sha256": hashlib.sha256(array.tobytes()).hexdigest()}
                for name, array in (("folds", folds), ("target", target))
            },
        },
    )
    monkeypatch.setattr(
        replay,
        "E492_FIT_SHA",
        store(
            e492,
            "manifest.json",
            {
                "experiment": "E492",
                "scope": "train_oof",
                "train_rows": len(ids),
                "folds": 5,
                "test_inputs": [],
                "archive_inputs": [],
                "inputs_manifest_sha256": receipt_sha,
                "artifacts": {scores_path.name: digest(scores_path)},
            },
        ),
    )
    train_path = e508 / "e503-training.npz"
    np.savez(
        train_path,
        ids=ids,
        families=ids,
        folds=folds,
        scores=target,
        target=target + 0.1 if target_drift else target,
    )
    monkeypatch.setattr(
        replay,
        "E508_LOCK_SHA",
        store(
            e508, "fit-lock.json", {"training_attestation_sha256": digest(train_path)}
        ),
    )
    if target_drift:
        with pytest.raises(ValueError, match="Training target differs"):
            replay.load_inputs(e492, e508)
    else:
        loaded = replay.load_inputs(e492, e508)
        np.testing.assert_array_equal(loaded[2], target)
        assert loaded[-1]["e492_training_receipt_sha256"] == receipt_sha


def test_job_has_only_cpu_resources_and_read_only_training_source_mounts():
    rendered = job.render()
    pod = rendered["spec"]["template"]["spec"]
    (container,) = pod["containers"]
    for resources in container["resources"].values():
        assert set(resources) == {"cpu", "memory", "ephemeral-storage"}
    mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
    assert set(mounts) == {"/e492-fit", "/e508-inputs", "/fit-output", "/scratch"}
    assert mounts["/e492-fit"]["readOnly"] and mounts["/e508-inputs"]["readOnly"]
