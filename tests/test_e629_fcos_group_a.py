"""Synthetic unit & end-to-end tests for E629 (Group A3, A4, A2-L1 FCOS analysis)."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml import e563_ridge_helpers as helpers
from scripts.ml import fit_optimus_l1_benchmark as ref_opt
from scripts.ml import run_e563_h1_residual90_ridge as ref_e563
from scripts.ml import run_e629_fcos_group_a_analysis as w
from scripts.ml.render_e629_fcos_group_a_job import JOB, MANIFEST, PREFIX
from scripts.ml.render_e629_fcos_group_a_job import render as render_job
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)


SLIDE_PREFIX = "q629slide"  # unique sentinel so any ID leak in aggregate.json is caught


# ------------------------------------------------------------------ parity with E563


def test_e563_ridge_helpers_match_reference_bit_for_bit():
    rng = np.random.default_rng(42)
    n = 30
    x = rng.normal(size=(n, 8)).astype(np.float64)
    gram = x @ x.T
    target = np.clip(rng.normal(0.0, 0.4, size=n), -0.9, 0.9)
    families = np.array([f"fam{i // 2:02d}" for i in range(n)])
    folds = np.array([(i // 2) % 5 + 1 for i in range(n)])
    rows = np.arange(n)

    cv_new = helpers.cross_validation(rows, folds, families, target)
    cv_ref = ref_opt.cross_validation(rows, folds, families, target)
    assert len(cv_new) == len(cv_ref) == 5
    for (k1, f1, a1), (k2, f2, a2) in zip(cv_new, cv_ref, strict=True):
        assert k1 == k2
        np.testing.assert_array_equal(f1, f2)
        np.testing.assert_array_equal(a1, a2)
        s1, c1, b1, v1 = helpers.dual_predictions(gram, target, f1, a1, (1.0,))
        s2, c2, b2, v2 = ref_opt.dual_predictions(gram, target, f2, a2, (1.0,))
        np.testing.assert_allclose(s1, s2, rtol=0, atol=1e-14)
        np.testing.assert_allclose(c1, c2, rtol=0, atol=1e-14)
        assert b1 == pytest.approx(b2, abs=1e-14)
        assert v1 == pytest.approx(v2, abs=1e-14)

    cand = target + rng.normal(0, 0.15, size=n)
    base = target + rng.normal(0, 0.25, size=n)
    assert helpers.arm_metrics(target, cand) == ref_e563.arm_metrics(target, cand)
    draws = helpers.stratified_record_draws(target >= 0, families, 50, 123)
    assert helpers.draw_digest(draws) == ref_e563.draw_digest(draws)
    assert helpers.paired_contrast(target, cand, base, draws) == ref_e563.paired_contrast(
        target, cand, base, draws
    )


# ------------------------------------------------------------------ spatial & math helpers


def test_map_l1_tiles_to_fcos_fields_exact_overlap():
    fx0 = np.array([0, 2048], dtype=np.int64)
    fy0 = np.array([0, 0], dtype=np.int64)
    txy = np.array([[0, 0], [448, 0], [512, 0], [1024, 0]], dtype=np.int64)
    vals = np.array([-2.0, 4.0, 99.0, 10.0], dtype=np.float64)
    flags = np.array([False, True, True, False])
    mean_v, med_v, flg = w.map_l1_tiles_to_fcos_fields(fx0, fy0, txy, vals, flags)
    assert mean_v[0] == pytest.approx(1.0)
    assert med_v[0] == pytest.approx(1.0)
    assert bool(flg[0]) is True
    assert mean_v[1] == pytest.approx(10.0)
    assert bool(flg[1]) is False


def test_area_budget_density_is_order_invariant_and_monotone():
    gx = np.arange(20, dtype=np.int64)
    gy = np.zeros(20, dtype=np.int64)
    pos = (gx % 3 == 0).astype(np.int64)
    area = np.full(20, 0.5, dtype=np.float64)
    mask = np.ones(20, dtype=bool)
    res1 = w.area_budget_density("s1", gx, gy, pos, area, mask, (2.5, 5.0, 15.0), (0, 1))
    perm = np.random.default_rng(7).permutation(20)
    res2 = w.area_budget_density(
        "s1", gx[perm], gy[perm], pos[perm], area[perm], mask[perm], (2.5, 5.0, 15.0), (0, 1)
    )
    assert res1 == res2
    assert res1[(2.5, 0)][1] == pytest.approx(2.5)
    assert res1[(5.0, 0)][1] == pytest.approx(5.0)
    assert res1[(15.0, 0)][1] == pytest.approx(10.0)
    assert res1[(15.0, 0)][0] == pytest.approx(pos.sum() / 10.0)


def test_asymmetric_stacker_designs_are_fit_only_and_protect_strong_h1():
    h1_fit = np.linspace(-0.6, 0.6, 20)
    h1_eval = np.array([-0.6, 0.0, 0.6])
    x_fit = np.linspace(0.0, 2.0, 20)
    x_eval_a = np.array([0.0, 1.0, 2.0])
    x_eval_b = np.array([0.0, 1.0, 99.0])

    for mode in ("linear", "interaction", "hinge_median", "hinge_q75", "uncertainty_gated", "gated_plus_hinge"):
        xf1, xe1 = w.stacker_design(mode, h1_fit, h1_eval, {"x": x_fit}, {"x": x_eval_a})
        xf2, _ = w.stacker_design(mode, h1_fit, h1_eval, {"x": x_fit}, {"x": x_eval_b})
        np.testing.assert_array_equal(xf1, xf2)
        assert np.isfinite(xf1).all() and np.isfinite(xe1).all()

    _, xe_gate = w.stacker_design(
        "uncertainty_gated", h1_fit, np.array([-0.6, 0.0]), {"x": x_fit}, {"x": np.array([2.0, 2.0])}
    )
    assert abs(xe_gate[0, 2]) < 1e-5 * abs(xe_gate[1, 2])

    _, xe_hinge = w.stacker_design(
        "hinge_q75", h1_fit, h1_eval, {"x": x_fit}, {"x": np.array([0.0, 0.5, 2.0])}
    )
    assert xe_hinge[0, 2] == pytest.approx(xe_hinge[1, 2])
    assert xe_hinge[2, 2] > xe_hinge[1, 2]


def test_refuse_test_and_placeholder_runs():
    valid = {
        "fcos": {
            "train_shard_runs": {"0": "a" * 32},
            "val_run_id": "b" * 32,
        },
        "e584_scores": {"shards": {"0": f"mlflow-artifacts:/3/{'c' * 32}/artifacts"}},
    }
    w.refuse_test_or_invalid_runs(valid)

    bad_test = json.loads(json.dumps(valid))
    bad_test["fcos"]["val_run_id"] = w.FORBIDDEN_TEST_FCOS_RUN
    with pytest.raises(ValueError, match="forbidden"):
        w.refuse_test_or_invalid_runs(bad_test)

    bad_ph = json.loads(json.dumps(valid))
    bad_ph["e584_scores"]["shards"]["0"] = "mlflow-artifacts:/3/<run_id>/artifacts"
    with pytest.raises(ValueError, match="placeholder"):
        w.refuse_test_or_invalid_runs(bad_ph)


# ------------------------------------------------------------------ synthetic end-to-end study


@pytest.fixture
def synthetic_e629_study(tmp_path, monkeypatch):
    rng = np.random.default_rng(2026)
    n_train, n_val, width = 20, 6, 6
    n_tot = n_train + n_val

    slides = [f"{SLIDE_PREFIX}{i:02d}" for i in range(n_tot)]
    splits = ["train"] * n_train + ["val"] * n_val
    records = [f"2026/{i + 1:03d}-1" for i in range(n_train)] + [
        "2026/001-2",
        *(f"2026/{100 + j:03d}-1" for j in range(n_val - 1)),
    ]
    folds = [(i % 5) + 1 for i in range(n_train)] + [0] * n_val
    target = np.array(
        [(-0.55 if i % 2 == 0 else 0.55) + rng.normal(0, 0.1) for i in range(n_tot)],
        dtype=np.float64,
    )
    target = np.clip(target, -0.9, 0.9)

    roster_path = tmp_path / "roster.csv"
    mapping_path = tmp_path / "mapping.csv"
    roster_rows = ["slide_id,split,record_num,fold"]
    mapping_rows = ["path,split,record_num,mammaprint_index"]
    for sid, sp, rec, fl, y in zip(slides, splits, records, folds, target, strict=True):
        roster_rows.append(f"{sid},{sp},{rec},{fl}")
        mapping_rows.append(f"{sid}.mrxs,{sp},{rec},{y:.17g}")
    roster_path.write_text("\n".join(roster_rows) + "\n")
    mapping_path.write_text("\n".join(mapping_rows) + "\n")
    roster_sha = file_digest(roster_path)
    mapping_sha = file_digest(mapping_path)

    h1_feats = (
        rng.normal(0, 1.0, size=(n_tot, width))
        + target[:, None] * np.array([[2.0, -1.5, 0.5, 0.0, 0.0, 0.0]])
    ).astype(np.float32)
    families = np.array([w.canonical_family(r) for r in records])
    train_idx = np.arange(n_train)
    val_idx = np.arange(n_train, n_tot)
    replayed, _ = w.refit_e563_cohorts(
        h1_feats, target, families, np.array(folds), train_idx, val_idx
    )

    e563_dir = tmp_path / "e563"
    e563_dir.mkdir()
    np.savez(e563_dir / "reference-head.npz", weights=np.zeros(width), intercept=np.float64(0.0))
    np.savez_compressed(
        e563_dir / f"pooled-{w.ARM}.private.npz",
        slide_ids=np.array(slides),
        counts=np.full(n_tot, 10, dtype=np.int64),
        features=h1_feats,
    )
    np.savez_compressed(
        e563_dir / "predictions.private.npz",
        train_ids=np.array(slides[:n_train]),
        val_ids=np.array(slides[n_train:]),
        **{
            f"{w.ARM}__grouped_oof_1428": replayed["grouped_oof_1428"],
            f"{w.ARM}__validation_304": replayed["validation_304"],
        },
    )
    e563_manifest = {
        "experiment": "E563",
        "artifacts": {p.name: file_digest(p) for p in sorted(e563_dir.iterdir())},
    }
    write_json(e563_dir / "manifest.json", e563_manifest)

    e613_dir = tmp_path / "e613"
    e613_dir.mkdir()
    e613_rows = {"slide_id": [], "x": [], "y": [], "effect": [], "top_rank": []}

    e584_root = tmp_path / "e584"
    e584_shards = {}
    for sh in range(2):
        sdir = e584_root / f"shard-{sh}"
        (sdir / "scores").mkdir(parents=True)
        (sdir / "metadata").mkdir(parents=True)
        e584_shards[str(sh)] = str(sdir)
        s_entries = []
        for idx in range(sh, n_tot, 2):
            sid = slides[idx]
            xs = np.arange(8, dtype=np.int64) * 224
            ys = np.zeros(len(xs), dtype=np.int64)
            vls = np.array([150.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0]) + idx * 5.0
            st = pa.table(
                {"x": xs, "y": ys, "laplacian_variance": vls, "gray_mean": np.full(len(xs), 180.0)},
                schema=w.E584_SCORE_SCHEMA,
            )
            sp_file = sdir / "scores" / f"{sid}.parquet"
            pq.write_table(st, sp_file)
            s_entries.append(
                {
                    "slide_id": sid,
                    "split": splits[idx],
                    "tiles": len(xs),
                    "bytes": sp_file.stat().st_size,
                    "sha256": file_digest(sp_file),
                    "source_format": "mrxs",
                }
            )
            for ti in range(len(xs)):
                e613_rows["slide_id"].append(sid)
                e613_rows["x"].append(int(xs[ti]))
                e613_rows["y"].append(int(ys[ti]))
                e613_rows["effect"].append(-0.4 if ti < 4 else 0.4)
                e613_rows["top_rank"].append(ti if ti < 2 else -1)
        write_json(
            sdir / "metadata" / "shard_manifest.json",
            {
                "tags": {
                    "workflow": w.E584_WORKFLOW,
                    "selection_digest": w.E584_SELECTION_DIGEST,
                    "roster_sha256": roster_sha,
                    "shard": str(sh),
                    "shards": "2",
                },
                "slides": s_entries,
            },
        )
    pq.write_table(pa.table(e613_rows), e613_dir / "tile-contributions.private.parquet")
    write_json(
        e613_dir / "manifest.json",
        {
            "experiment": "E613",
            "artifacts": {
                "tile-contributions.private.parquet": file_digest(
                    e613_dir / "tile-contributions.private.parquet"
                )
            },
        },
    )

    fcos_root = tmp_path / "fcos"
    train_runs = {"0": "1" * 32, "1": "2" * 32}
    val_run = "3" * 32
    train_summary_bytes = {}

    def write_fcos_run(run_id: str, slide_indices: list[int]):
        rdir = fcos_root / run_id
        rdir.mkdir(parents=True)
        summary_rows = []
        for idx in slide_indices:
            sid = slides[idx]
            n_f = 24
            gx = np.arange(n_f, dtype=np.int64)
            gy = np.zeros(n_f, dtype=np.int64)
            x0 = gx * 1024
            y0 = gy * 1024
            area = np.full(n_f, 0.65, dtype=np.float64)
            sample = np.array([i < 16 for i in range(n_f)])
            block = np.array([-1 if i < 16 else (i - 16) % 3 for i in range(n_f)], dtype=np.int64)
            read_ok = np.ones(n_f, dtype=bool)
            sdir = rdir / "slides" / sid
            sdir.mkdir(parents=True)
            pq.write_table(
                pa.table(
                    {
                        "gx": gx, "gy": gy, "x0": x0, "y0": y0,
                        "cancer_mm2": area, "sample": sample, "block": block, "read_ok": read_ok,
                    }
                ),
                sdir / "fields.parquet",
            )
            rate = 3 if target[idx] < 0 else 1
            det_f, det_s, det_ic = [], [], []
            for fi in range(n_f):
                c = rate if (fi % 2 == 0) else 0
                for _ in range(c):
                    det_f.append(fi)
                    det_s.append(0.85)
                    det_ic.append(True)
            pq.write_table(
                pa.table(
                    {
                        "field": pa.array(det_f, pa.int64()),
                        "score": pa.array(det_s, pa.float64()),
                        "in_cancer": pa.array(det_ic, pa.bool_()),
                    }
                ),
                sdir / "detections.parquet",
            )
            pos_sample = sum(1 for f_i, s_i, ic_i in zip(det_f, det_s, det_ic) if sample[f_i] and s_i > 0.548 and ic_i)
            area_sample = float(area[sample].sum())
            summary_rows.append(
                {
                    "slide_id": sid,
                    "split": splits[idx],
                    "sample_mitoses": pos_sample,
                    "sample_cancer_mm2": area_sample,
                    "density_per_mm2": pos_sample / area_sample,
                }
            )
        sp = rdir / "summary.parquet"
        pq.write_table(pa.Table.from_pylist(summary_rows), sp)
        return sp

    for sh_k, rid in train_runs.items():
        sp = write_fcos_run(rid, [i for i in range(n_train) if i % 2 == int(sh_k)])
        train_summary_bytes[sh_k] = sp.stat().st_size
    val_sp = write_fcos_run(val_run, list(range(n_train, n_tot)))

    monkeypatch.setattr(w, "ROSTER_SHA256", roster_sha)
    monkeypatch.setattr(w, "SPLIT_COUNTS", {"train": n_train, "val": n_val})
    monkeypatch.setattr(w, "DRAWS", 30)
    monkeypatch.setattr(w, "AREA_SEEDS", (0, 1))
    monkeypatch.setattr(w, "refuse_test_or_invalid_runs", lambda _: None)

    config = {
        "reference_roster": {"path": str(roster_path), "sha256": roster_sha},
        "data_mapping": {"path": str(mapping_path), "sha256": mapping_sha},
        "e563": {"root": str(e563_dir), "manifest_sha256": file_digest(e563_dir / "manifest.json")},
        "e613": {"root": str(e613_dir), "manifest_sha256": file_digest(e613_dir / "manifest.json")},
        "expected_baseline": {
            "grouped_oof_1428": w.arm_metrics(target[train_idx], replayed["grouped_oof_1428"]),
            "validation_304": w.arm_metrics(target[val_idx], replayed["validation_304"]),
        },
        "fcos": {
            "uri_template": str(fcos_root / "{run_id}"),
            "train_shard_runs": train_runs,
            "train_summary_bytes": train_summary_bytes,
            "val_run_id": val_run,
            "val_summary_bytes": val_sp.stat().st_size,
            "val_summary_sha256": file_digest(val_sp),
        },
        "e584_scores": {"shards": e584_shards},
    }
    return tmp_path, config


def test_e629_end_to_end_synthetic_run_and_privacy(synthetic_e629_study):
    tmp_path, config = synthetic_e629_study
    out = tmp_path / "out"
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    agg = w.run(config, out, scratch, threads=1)
    assert agg["experiment"] == "E629"
    assert agg["test_inputs"] == []
    assert agg["replay_checks"]["oof_max_abs_diff_vs_stored"] <= 1e-10
    assert agg["replay_checks"]["val_max_abs_diff_vs_stored"] <= 1e-10

    assert agg["cohorts"]["validation_304"]["slides"] == 6
    assert agg["cohorts"]["validation_family_disjoint"]["slides"] == 5

    oof_arms = agg["cohorts"]["grouped_oof_1428"]["arm_metrics"]
    for expected_arm in (
        "e563_baseline",
        "sample_linear",
        "all_fields_linear",
        "block_max_linear",
        "field_p90_linear",
        "e613_high_risk_linear",
        "e613_top100_linear",
        "l1_focus_drop10_linear",
        "l1_focus_floor_linear",
        "l1_sharpness_calibrated",
        "sample_interaction",
        "sample_hinge_median",
        "sample_hinge_q75",
        "sample_uncertainty_gated",
        "sample_gated_plus_hinge",
        "all_fields_uncertainty_gated",
    ):
        assert expected_arm in oof_arms
        assert "matched_662_coverage" in oof_arms[expected_arm]

    assert len(agg["area_scaling"]["sample_pool"]) == len(w.AREA_SAMPLE_BUDGETS)
    assert len(agg["area_scaling"]["all_fields_pool"]) == len(w.AREA_ALL_BUDGETS)

    text = json.dumps(agg, allow_nan=False)
    assert SLIDE_PREFIX not in text
    assert (out / "manifest.json").is_file()
    assert (out / "predictions.private.npz").is_file()
    assert (out / "fcos-group-a-features.private.parquet").is_file()


def test_e629_replay_mismatch_aborts(synthetic_e629_study):
    tmp_path, config = synthetic_e629_study
    config["expected_baseline"]["grouped_oof_1428"]["auroc"] += 1e-5
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(ValueError, match="witness mismatch"):
        w.run(config, tmp_path / "out", scratch, threads=1)


# ------------------------------------------------------------------ manifest compliance


def test_e629_manifest_matches_committed_file_and_cluster_rules():
    job = render_job()
    assert job["metadata"]["name"] == JOB
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    assert job["metadata"]["annotations"][PREFIX + "target-context"] == "kubas-cluster"
    text = json.dumps(job)
    assert "ephemeral-storage" not in text
    assert "sizeLimit" not in text
    assert "activeDeadlineSeconds" not in text
    assert w.FORBIDDEN_TEST_FCOS_RUN not in text

    pod = job["spec"]["template"]["spec"]
    assert {"name": "scratch", "emptyDir": {}} in pod["volumes"]
    container = pod["containers"][0]
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["resources"]["requests"] == container["resources"]["limits"]
    mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
    assert mounts["/e563"]["readOnly"] is True
    assert mounts["/e613"]["readOnly"] is True
    assert mounts["/fit-input/roster.csv"]["readOnly"] is True

    env = {e["name"]: e["value"] for e in container["env"]}
    raw_payload = base64.b64decode(env[PAYLOAD_ENV], validate=True)
    assert (
        hashlib.sha256(raw_payload).hexdigest()
        == job["metadata"]["annotations"][PREFIX + "source-payload-sha256"]
    )
    files = json.loads(gzip.decompress(raw_payload))
    assert CONFIG_NAME in files
    cfg = json.loads(files[CONFIG_NAME])
    w.refuse_test_or_invalid_runs(cfg)
    assert len(cfg["fcos"]["train_shard_runs"]) == 32
    assert json.loads((ROOT / MANIFEST).read_text()) == job


def test_fcos_summary_schema_matches_mitosis_fcos_producer(tmp_path):
    """Regression test: load_fcos_tables must match preprocessing/mitosis_fcos.py:summarize."""
    from preprocessing.mitosis_fcos import summarize

    fields = [
        {"gx": 0, "gy": 0, "x0": 0, "y0": 0, "cancer_mm2": 0.5, "sample": True, "block": -1, "read_ok": True},
        {"gx": 1, "gy": 0, "x0": 1024, "y0": 0, "cancer_mm2": 0.4, "sample": True, "block": 0, "read_ok": True},
        {"gx": 2, "gy": 0, "x0": 2048, "y0": 0, "cancer_mm2": 0.6, "sample": False, "block": 0, "read_ok": True},
    ]
    detections = [
        {"field": 0, "x": 100.0, "y": 100.0, "w": 20.0, "h": 20.0, "score": 0.85, "label": 1, "in_cancer": True, "cancer_value": 200},
        {"field": 1, "x": 1100.0, "y": 100.0, "w": 20.0, "h": 20.0, "score": 0.40, "label": 1, "in_cancer": True, "cancer_value": 200},
        {"field": 2, "x": 2100.0, "y": 100.0, "w": 20.0, "h": 20.0, "score": 0.90, "label": 1, "in_cancer": True, "cancer_value": 200},
    ]
    tr_run = "a" * 32
    va_run = "b" * 32
    for rid, sid, split in ((tr_run, "S001", "train"), (va_run, "S002", "val")):
        rdir = tmp_path / rid
        sdir = rdir / "slides" / sid
        sdir.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(fields), sdir / "fields.parquet")
        pq.write_table(pa.Table.from_pylist(detections), sdir / "detections.parquet")
        row = summarize({"slide_id": sid, "split": split}, 0.25, fields, detections)
        assert "sample_mitoses" in row and "sample_cancer_mm2" in row
        assert "positives" not in row
        pq.write_table(pa.Table.from_pylist([row]), rdir / "summary.parquet")

    roster = {
        "S001": {"split": "train", "record_num": "R1", "fold": 0},
        "S002": {"split": "val", "record_num": "R2", "fold": -1},
    }
    fcos_cfg = {
        "uri_template": str(tmp_path / "{run_id}"),
        "train_shard_runs": {"0": tr_run},
        "train_summary_bytes": {"0": (tmp_path / tr_run / "summary.parquet").stat().st_size},
        "val_run_id": va_run,
        "val_summary_bytes": (tmp_path / va_run / "summary.parquet").stat().st_size,
        "val_summary_sha256": file_digest(tmp_path / va_run / "summary.parquet"),
    }
    loaded, receipts = w.load_fcos_tables(fcos_cfg, roster, tmp_path / "scratch")
    assert set(loaded) == {"S001", "S002"}
    assert int(loaded["S001"]["pos"].sum()) == 2
    assert receipts["val"]["slides"] == 1

