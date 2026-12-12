"""Tests for E638 and E639 fold-honest cross-encoder stacking and manifest renderers."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.ml import (
    encoder_stacking_core as core,
    render_e638_published_encoder_stacking_job as render_e638,
    render_e639_new_encoder_stacking_job as render_e639,
    render_e640_h1_gigapath_stacking_job as render_e640,
    run_e638_published_encoder_stacking as run_e638,
    run_e639_new_encoder_stacking as run_e639,
    run_e640_h1_gigapath_stacking as run_e640,
)


def _synthetic_cohort(n_train: int = 80, n_val: int = 20, seed: int = 7):
    rng = np.random.default_rng(seed)
    n = n_train + n_val
    signal = rng.normal(0.0, 0.5, size=n)
    target = signal + rng.normal(0.0, 0.15, size=n)
    # Create 5 balanced folds with some repeated families inside train and 1 overlap with val
    folds = np.array([(i % 5) + 1 for i in range(n)], dtype=np.int64)
    families = np.array([f"2024/{i // 2:04d}" for i in range(n)], dtype=object)
    # Keep family IDs consistent within folds for train
    for i in range(n_train):
        families[i] = f"2024/{i // 2:04d}"
        folds[i] = ((i // 2) % 5) + 1
    # Make one val slide share a family with train to verify family purging
    families[n_train] = families[0]
    train_idx = np.arange(n_train)
    val_idx = np.arange(n_train, n)

    # Strong encoder A, complementary encoder B, noisy encoder C
    u1 = rng.normal(size=(1, 48))
    u2 = rng.normal(size=(1, 64))
    u3 = rng.normal(size=(1, 48))
    x_a = (signal[:, None] @ u1 + rng.normal(0.0, 0.35, size=(n, 48))).astype(np.float32)
    x_b = (signal[:, None] @ u2 + rng.normal(0.0, 0.60, size=(n, 64))).astype(np.float32)
    x_c = (signal[:, None] @ u3 + rng.normal(0.0, 0.50, size=(n, 48))).astype(np.float32)
    return target, folds, families, train_idx, val_idx, x_a, x_b, x_c


def test_pca_projection_is_strictly_fit_only():
    target, _, _, train_idx, val_idx, x_a, _, _ = _synthetic_cohort()
    kt1, kh1, e1 = core.fit_pca_projected_gram(x_a, train_idx, val_idx, dim=16)
    # Perturb a held row massively; fit kernel and energy must be bit-identical
    x_mod = x_a.copy()
    x_mod[val_idx[0]] += 1e4
    kt2, _, e2 = core.fit_pca_projected_gram(x_mod, train_idx, val_idx, dim=16)
    assert np.array_equal(kt1, kt2)
    assert e1 == e2


def test_error_overlap_table_exact_counts():
    target = np.array([0.4, 0.3, -0.4, -0.5, 0.2, -0.35])
    pred_a = np.array([0.1, -0.1, -0.2, 0.1, 0.1, 0.2])  # ok: 0,2,4; wrong: 1,3,5
    pred_b = np.array([0.2, 0.2, -0.1, 0.3, -0.2, -0.1])  # ok: 0,1,2,5; wrong: 3,4
    ov = core.error_overlap_table(target, pred_a, pred_b)
    assert ov["both_correct"] == 2  # 0, 2
    assert ov["only_a_correct"] == 1  # 4
    assert ov["only_b_correct"] == 2  # 1, 5
    assert ov["both_wrong"] == 1  # 3
    assert ov["oracle_union_correct"] == 5
    assert ov["strong_high_risk_eligible"] == 3  # indices 2,3,5
    assert ov["strong_high_risk_both_missed"] == 1  # index 3
    assert ov["strong_high_risk_only_a_missed"] == 1  # index 5
    assert ov["strong_high_risk_only_b_missed"] == 0


def test_e638_score_all_arms_synthetic():
    target, folds, families, train_idx, val_idx, h1, v2, h0 = _synthetic_cohort()
    preds, meta = run_e638.score_all_arms(
        {"h1_residual90": h1, "virchow2_residual90": v2, "h0_residual90": h0},
        target,
        folds,
        families,
        train_idx,
        val_idx,
    )
    assert set(preds) == {"grouped_oof_1428", "validation_304"}
    expected_arms = {
        "h1_residual90",
        "virchow2_residual90",
        "h0_residual90",
        "h1_pca256_only",
        "h1_pca512_only",
        "h1_v2_nested_kernel",
        "h1_v2_pca256_equal_concat",
        "h1_v2_pca512_equal_concat",
        "h1_v2_score_stack",
        "h1_h0_nested_kernel",
        "h1_h0_pca256_equal_concat",
        "h1_h0_v2_nested_simplex_kernel",
        "h1_h0_v2_score_stack",
    }
    assert set(preds["grouped_oof_1428"]) == expected_arms
    assert set(preds["validation_304"]) == expected_arms
    assert len(meta["h1_v2_nested_kernel"]["outer_fold_weights"]) == 5
    for arm, arr in preds["grouped_oof_1428"].items():
        assert arr.shape == (len(train_idx),)
        assert np.isfinite(arr).all(), arm


def test_e639_score_all_arms_synthetic():
    target, folds, families, train_idx, val_idx, h1, v2, giga = _synthetic_cohort()
    m1 = h1 + 0.05
    m2 = giga + 0.05
    preds, meta = run_e639.score_all_arms(
        {
            "h1_residual90": h1,
            "virchow2_residual90": v2,
            "prov_gigapath": giga,
            "midnight_12k": m1,
            "midnight_12k_spectra": m2,
        },
        target,
        folds,
        families,
        train_idx,
        val_idx,
    )
    assert "all4_h1_gigapath_midnights_nested_simplex_kernel" in preds["grouped_oof_1428"]
    assert "all4_h1_gigapath_midnights_pca256_concat" in preds["grouped_oof_1428"]
    assert "h1_plus_prov_gigapath_nested_kernel" in meta
    for arm, arr in preds["validation_304"].items():
        assert arr.shape == (len(val_idx),)
        assert np.isfinite(arr).all(), arm


def _assert_kubas_job_constraints(job: dict) -> None:
    assert job["kind"] == "Job"
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    spec = job["spec"]
    assert "activeDeadlineSeconds" not in spec
    pod = spec["template"]["spec"]
    assert "activeDeadlineSeconds" not in pod
    assert pod["nodeSelector"] == {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    for block in ("requests", "limits"):
        assert "ephemeral-storage" not in container["resources"][block]
    for vol in pod["volumes"]:
        if "emptyDir" in vol:
            assert "sizeLimit" not in vol["emptyDir"]


def test_e638_manifest_is_submission_ready():
    job = render_e638.render()
    _assert_kubas_job_constraints(job)
    ann = job["metadata"]["annotations"]
    assert ann["mammaprint.rationai.org/input-cards-published"] == "true"
    assert "mammaprint.rationai.org/submission-blocked" not in ann
    assert job["metadata"]["name"] == render_e638.JOB


def test_e638_refuses_test_and_placeholder_uris():
    with pytest.raises(ValueError):
        run_e638.refuse_test_or_placeholder(
            {
                "train": "mlflow-artifacts:/3/<run_id>/artifacts/embeddings_train",
                "val": "mlflow-artifacts:/3/c693c70835424cf08f45222a275441e7/artifacts/embeddings_val",
            }
        )
    with pytest.raises(ValueError):
        run_e638.refuse_test_or_placeholder(
            {
                "train": "mlflow-artifacts:/3/c693c70835424cf08f45222a275441e7/artifacts/embeddings_test",
                "val": "mlflow-artifacts:/3/c693c70835424cf08f45222a275441e7/artifacts/embeddings_val",
            }
        )


def test_e639_manifest_is_safe_blocked_draft():
    job = render_e639.render(require_published=False)
    _assert_kubas_job_constraints(job)
    ann = job["metadata"]["annotations"]
    assert ann["mammaprint.rationai.org/input-cards-published"] == "false"
    blocked = ann["mammaprint.rationai.org/submission-blocked"]
    assert "prov_gigapath" not in blocked
    assert "midnight_12k" in blocked
    assert "midnight_12k_spectra" in blocked
    with pytest.raises(ValueError, match="Unpublished dataset cards block E639"):
        render_e639.render(require_published=True)


def test_e639_worker_refuses_unpublished_config():
    cfg = {
        "new_encoders": {
            "prov_gigapath": {
                "shards": {
                    "0": "mlflow-artifacts:/3/7f2e49755da64adcbef0b8b3b0c021dc/artifacts",
                    "1": "mlflow-artifacts:/3/2bf196c6b5584e649a3145059ce3f928/artifacts",
                    "2": "mlflow-artifacts:/3/6992dc0af58648f7899376934c95f52c/artifacts",
                    "3": "mlflow-artifacts:/3/<run_id>/artifacts",
                }
            },
            "midnight_12k": {"uris": {"train": "mlflow-artifacts:/3/<run_id>/artifacts/t", "val": "mlflow-artifacts:/3/<run_id>/artifacts/v"}},
            "midnight_12k_spectra": {"uris": {"train": "mlflow-artifacts:/3/<run_id>/artifacts/t", "val": "mlflow-artifacts:/3/<run_id>/artifacts/v"}},
        }
    }
    with pytest.raises(ValueError):
        run_e639.refuse_unpublished_new_encoders(cfg)


def test_pool_residual90_archive_local_parquet(tmp_path):
    import hashlib
    import pyarrow as pa
    import pyarrow.parquet as pq

    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    train_dir.mkdir()
    val_dir.mkdir()

    def write_bag(path, xs, ys, res, embs):
        table = pa.table(
            {
                "x": pa.array(xs, type=pa.int64()),
                "y": pa.array(ys, type=pa.int64()),
                "residual_overlap": pa.array(res, type=pa.float64()),
                "embedding": pa.FixedSizeListArray.from_arrays(
                    pa.array(np.asarray(embs, dtype=np.float32).ravel(), type=pa.float32()),
                    4,
                ),
            }
        )
        pq.write_table(table, path)

    write_bag(train_dir / "s1.parquet", [224, 0, 448], [0, 0, 0], [0.95, 0.99, 0.50], [[2, 0, 0, 0], [4, 0, 0, 0], [99, 0, 0, 0]])
    write_bag(val_dir / "s2.parquet", [0], [224], [0.92], [[6, 2, 0, 0]])

    roster = {"s1": {"split": "train"}, "s2": {"split": "val"}}
    h_tr = hashlib.sha256()
    h_tr.update(np.asarray((2,), dtype="<i8").tobytes())
    h_tr.update(np.asarray([[0, 0], [224, 0]], dtype="<i8").tobytes())
    h_va = hashlib.sha256()
    h_va.update(np.asarray((1,), dtype="<i8").tobytes())
    h_va.update(np.asarray([[0, 224]], dtype="<i8").tobytes())
    witnesses = {
        "train": {"tiles": 2, "coordinate_sha256": h_tr.hexdigest()},
        "val": {"tiles": 1, "coordinate_sha256": h_va.hexdigest()},
    }
    means, receipts, digests = core.pool_residual90_archive(
        {"width": 4, "uris": {"train": str(train_dir), "val": str(val_dir)}},
        ["s1", "s2"],
        roster,
        np.array([2, 1]),
        witnesses,
        tmp_path / "scratch",
    )
    assert np.allclose(means[0], [3.0, 0.0, 0.0, 0.0])
    assert np.allclose(means[1], [6.0, 2.0, 0.0, 0.0])
    assert digests == witnesses
    assert receipts["train"]["members"] == 1


def test_evaluate_cohort_handles_variable_length_multislide_family_draws():
    """Reproduces the E638-r2 crash: multi-slide same-class families yield variable-length draws."""
    import json

    rng = np.random.default_rng(7)
    n = 40
    target = np.linspace(-0.8, 0.8, n)
    # Create 4 multi-slide same-class families (mirroring 1,428 slides in 1,413 families)
    families = np.array([f"2024/{i}" for i in range(n)], dtype=object)
    families[1] = families[0]
    families[2] = families[0]
    families[4] = families[3]
    families[-2] = families[-1]
    families[-4] = families[-3]
    target[1], target[2], target[4] = -0.7, -0.6, -0.5
    target[-2], target[-4] = 0.7, 0.6

    arm_preds = {
        "h1_residual90": target + rng.normal(0, 0.25, size=n),
        "virchow2_residual90": target + rng.normal(0, 0.28, size=n),
        "h0_residual90": target + rng.normal(0, 0.27, size=n),
        "h1_v2_nested_kernel": target + rng.normal(0, 0.24, size=n),
        "h1_v2_pca256_equal_concat": target + rng.normal(0, 0.24, size=n),
        "h1_v2_pca512_equal_concat": target + rng.normal(0, 0.24, size=n),
    }
    pairs = (("h1_residual90", "virchow2_residual90"), ("h1_residual90", "h0_residual90"))
    out_638 = run_e638.evaluate_cohort(
        "grouped_oof_1428", target, families, arm_preds, "h1_residual90", pairs
    )
    out_639 = run_e639.evaluate_cohort(
        "grouped_oof_1428", target, families, arm_preds, "h1_residual90", pairs
    )
    assert out_638["bootstrap_draw_sha256"] == out_639["bootstrap_draw_sha256"]
    assert len(out_638["bootstrap_draw_sha256"]) == 64
    # Must be strictly JSON-serializable with allow_nan=False
    serialized_638 = json.dumps(out_638, allow_nan=False, sort_keys=True)
    serialized_639 = json.dumps(out_639, allow_nan=False, sort_keys=True)
    assert "h1_v2_pca256_equal_concat_minus_h1_v2_nested_kernel" in serialized_638
    assert "delta_index_mae_ci" in serialized_639


def test_sha256_lock_constants_match_canonical_locks():
    """Guard against truncated/mismatched SHA-256 constants (E638-r2/r3 FIT_SHA typo)."""
    import re
    from scripts.ml import run_e551_midnight_encoder_swap as e551

    hex64 = re.compile(r"^[0-9a-f]{64}$")
    for name in ("FORMAT_SHA", "FIT_SHA", "HELD_SHA", "YEAR_SHA"):
        val = getattr(core, name)
        assert hex64.fullmatch(val), f"{name} is not a 64-char hex SHA-256: {val!r}"
        assert val == getattr(e551, name), f"{name} drifted from E551 canonical lock"
    assert hex64.fullmatch(run_e638.ROSTER_SHA256)
    assert run_e638.ROSTER_SHA256 == e551.ROSTER_SHA256
    assert run_e639.ROSTER_SHA256 == e551.ROSTER_SHA256
    assert run_e640.ROSTER_SHA256 == e551.ROSTER_SHA256


def test_pool_gigapath_shards_local_parquet(tmp_path):
    """End-to-end test of pool_gigapath_shards on local 4-shard Parquet bags + shard_manifest.json."""
    import hashlib
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq

    shards = {}
    slides_spec = [
        ("0", "s1", "train", [224, 0], [0, 0], [[2, 0, 0, 0], [4, 0, 0, 0]]),
        ("1", "s2", "train", [0], [0], [[1, 3, 0, 0]]),
        ("2", "s3", "val", [0], [224], [[6, 2, 0, 0]]),
        ("3", "s4", "val", [224], [224], [[8, 4, 0, 0]]),
    ]
    for sid, slide, split, xs, ys, embs in slides_spec:
        base = tmp_path / f"shard{sid}"
        (base / "embeddings").mkdir(parents=True)
        (base / "metadata").mkdir(parents=True)
        p = base / "embeddings" / f"{slide}.parquet"
        table = pa.table(
            {
                "x": pa.array(xs, type=pa.int64()),
                "y": pa.array(ys, type=pa.int64()),
                "embedding": pa.FixedSizeListArray.from_arrays(
                    pa.array(np.asarray(embs, dtype=np.float32).ravel(), type=pa.float32()),
                    4,
                ),
            }
        )
        pq.write_table(table, p)
        manifest = {
            "slides": [
                {
                    "slide_id": slide,
                    "split": split,
                    "tiles": len(xs),
                    "bytes": p.stat().st_size,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }
            ]
        }
        (base / "metadata" / "shard_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        shards[sid] = str(base)

    roster = {slide: {"split": split} for _, slide, split, *_ in slides_spec}
    h_tr = hashlib.sha256()
    for arr in ([[0, 0], [224, 0]], [[0, 0]]):
        a = np.asarray(arr, dtype="<i8")
        h_tr.update(np.asarray((len(a),), dtype="<i8").tobytes())
        h_tr.update(a.tobytes())
    h_va = hashlib.sha256()
    for arr in ([[0, 224]], [[224, 224]]):
        a = np.asarray(arr, dtype="<i8")
        h_va.update(np.asarray((len(a),), dtype="<i8").tobytes())
        h_va.update(a.tobytes())
    witnesses = {
        "train": {"tiles": 3, "sha256": h_tr.hexdigest()},
        "val": {"tiles": 2, "sha256": h_va.hexdigest()},
    }
    means, receipts = core.pool_gigapath_shards(
        shards,
        ["s1", "s2", "s3", "s4"],
        roster,
        np.array([2, 1, 1, 1]),
        witnesses,
        tmp_path / "scratch",
        width=4,
    )
    assert np.allclose(means[0], [3.0, 0.0, 0.0, 0.0])
    assert np.allclose(means[3], [8.0, 4.0, 0.0, 0.0])
    assert set(receipts) == {"0", "1", "2", "3"}


def test_e640_score_all_arms_and_manifest_gating():
    import json

    target, folds, families, train_idx, val_idx, x_a, x_b, x_c = _synthetic_cohort()
    preds, meta = run_e640.score_all_arms(
        {
            "h1_residual90": x_a,
            "virchow2_residual90": x_b,
            "prov_gigapath_residual90": x_c,
        },
        target,
        folds,
        families,
        train_idx,
        val_idx,
    )
    assert set(preds["grouped_oof_1428"]) == {
        "h1_residual90",
        "virchow2_residual90",
        "prov_gigapath_residual90",
        "h1_gigapath_nested_kernel",
        "h1_gigapath_score_stack",
        "h1_gigapath_v2_nested_simplex_kernel",
        "h1_gigapath_v2_score_stack",
    }
    assert "h1_gigapath_nested_kernel" in meta
    out = run_e640.evaluate_cohort(
        "grouped_oof_1428",
        target[train_idx],
        families[train_idx],
        preds["grouped_oof_1428"],
        "h1_residual90",
        (("h1_residual90", "prov_gigapath_residual90"),),
    )
    json.dumps(out, allow_nan=False, sort_keys=True)

    # All 4 E573 Prov-GigaPath shards are now published -> manifest must be submission-ready
    manifest = render_e640.render()
    _assert_kubas_job_constraints(manifest)
    ann = manifest["metadata"]["annotations"]
    assert manifest["metadata"]["name"] == "mammaprint-e640-h1-gigapath-stacking-20261212"
    assert ann["mammaprint.rationai.org/experiment"] == "E640"
    assert ann["mammaprint.rationai.org/test-split-accessed"] == "false"
    assert ann["mammaprint.rationai.org/submission-ready"] == "true"
    assert ann["mammaprint.rationai.org/pending-upstream"] == "none"
    with pytest.raises(ValueError, match="Unpublished placeholder"):
        run_e640.require_published_gigapath(
            {"shards": {"0": "mlflow-artifacts:/3/" + "a" * 32 + "/artifacts", "1": "mlflow-artifacts:/3/" + "b" * 32 + "/artifacts", "2": "mlflow-artifacts:/3/" + "c" * 32 + "/artifacts", "3": "mlflow-artifacts:/3/<run_id>/artifacts"}}
        )




