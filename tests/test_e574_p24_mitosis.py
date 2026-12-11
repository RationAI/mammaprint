"""Synthetic unit & end-to-end tests for E574 (Stage 1, Precision HTML, Stage 2)."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml import build_e574_precision_review_html as review_tool
from scripts.ml import run_e574_fcos_p24_filter_shards as s1
from scripts.ml import run_e574_p24_mitosis_eval as s2
from scripts.ml import run_e584_h1_laplacian_scores as ref_e584
from scripts.ml.render_e574_fcos_p24_filter_jobs import (
    CARD,
    MANIFEST as STAGE1_MANIFEST,
    PREFIX,
    SHARDS,
)
from scripts.ml.render_e574_fcos_p24_filter_jobs import render as render_stage1
from scripts.ml.render_e574_p24_mitosis_eval_job import (
    JOB as STAGE2_JOB,
    MANIFEST as STAGE2_MANIFEST,
)
from scripts.ml.render_e574_p24_mitosis_eval_job import render as render_stage2
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)


SLIDE_PREFIX = "q574slide"


# ------------------------------------------------------------------ pixel & P24 rules


def test_grayscale_and_laplacian_match_e584_and_opencv():
    rng = np.random.default_rng(11)
    rgb = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    np.testing.assert_array_equal(s1.grayscale(rgb), ref_e584.grayscale(rgb))
    assert s1.field_sharpness(rgb) == ref_e584.tile_features(rgb)


def test_otsu_and_p24_dust_contour_rules():
    # 1. Clean haematoxylin-like mitosis figure: 8x8 dark purple blob on bright pink background
    mitosis = np.full((30, 30, 3), (235, 195, 220), dtype=np.uint8)
    mitosis[11:19, 11:19] = (75, 45, 95)  # RGB sum = 215 > 40, area = 64 >= 3
    st_mit = s1.analyze_candidate_roi(mitosis)
    assert st_mit["pass_dust"] is True
    assert st_mit["pass_contour"] is True
    assert st_mit["otsu_largest_area_px"] == 64
    assert st_mit["otsu_center_area_px"] == 64

    # 2. Carbon dust speck: 6x6 near-black blob (RGB sum = 15 <= 40) on pink background
    dust = np.full((30, 30, 3), (235, 195, 220), dtype=np.uint8)
    dust[12:18, 12:18] = (5, 5, 5)
    st_dust = s1.analyze_candidate_roi(dust)
    assert st_dust["otsu_fg_mean_rgb_sum"] == pytest.approx(15.0)
    assert st_dust["pass_dust"] is False
    assert st_dust["pass_contour"] is True

    # 3. Tiny 2-pixel noise speck (< 3 px contour)
    speck = np.full((30, 30, 3), (230, 200, 220), dtype=np.uint8)
    speck[15, 15] = (60, 40, 80)
    speck[15, 16] = (60, 40, 80)
    st_speck = s1.analyze_candidate_roi(speck)
    assert st_speck["otsu_largest_area_px"] == 2
    assert st_speck["pass_contour"] is False

    # 4. Completely uniform ROI -> no contour
    flat = np.full((30, 30, 3), (220, 200, 210), dtype=np.uint8)
    st_flat = s1.analyze_candidate_roi(flat)
    assert st_flat["otsu_largest_area_px"] == 0
    assert st_flat["pass_contour"] is False


def test_fresh_reader_reopens_after_decode_error():
    opens = []

    class FlakyHandle:
        dimensions = (2048, 2048)
        properties = {"openslide.mpp-x": "0.24", "openslide.mpp-y": "0.24"}

        def __init__(self, idx):
            self.idx = idx
            self.broken = False

        def read_region(self, loc, level, size):
            if self.broken:
                raise OSError("sticky handle error")
            if loc == (0, 0) and self.idx == 1:
                self.broken = True
                raise OSError("corrupt block")
            return Image.new("RGBA", size, (200, 180, 200, 255))

        def close(self):
            pass

    def opener(path):
        opens.append(path)
        return FlakyHandle(len(opens))

    with s1.FreshReader("slide.mrxs", opener=opener) as reader:
        with pytest.raises(OSError, match="corrupt"):
            reader.read_region((0, 0), 0, (1024, 1024))
        assert reader.reopens == 1
        # Next tile succeeds on the fresh handle!
        img = reader.read_region((1024, 0), 0, (1024, 1024))
        assert img.size == (1024, 1024)
        assert len(opens) == 2


def test_read_mask_raster_detects_aspect_skew_and_uses_physical_mpp(tmp_path):
    p = tmp_path / "mask.tiff"
    p.write_bytes(b"fake")

    class FakeMaskHandle:
        def __init__(self, dims, props):
            self.level_dimensions = (dims,)
            self.level_downsamples = (1.0,)
            self.properties = props

        def read_region(self, loc, level, size):
            return Image.fromarray(np.full((size[1], size[0], 4), 255, dtype=np.uint8))

        def close(self):
            pass

    # Normal aspect
    _, scale_ok, meta_ok = s1.read_mask_raster(
        p,
        (4096, 2048),
        (0.24, 0.24),
        opener=lambda _: FakeMaskHandle((256, 128), {}),
    )
    assert meta_ok["aspect_ok"] is True
    assert meta_ok["registration_mode"] == "canvas_scale"
    assert scale_ok == pytest.approx((256 / 4096, 128 / 2048))

    # Skewed canvas aspect (> 2%) with valid physical MPP -> falls back cleanly
    _, scale_mpp, meta_skew = s1.read_mask_raster(
        p,
        (4096, 2048),
        (0.24, 0.24),
        opener=lambda _: FakeMaskHandle(
            (256, 150), {"openslide.mpp-x": "3.84", "openslide.mpp-y": "3.84"}
        ),
    )
    assert meta_skew["aspect_ok"] is False
    assert meta_skew["registration_mode"] == "physical_mpp"
    assert scale_mpp == pytest.approx((0.24 / 3.84, 0.24 / 3.84))


# ------------------------------------------------------------------ chained Stage 1 -> Review -> Stage 2


class FakeClient:
    def __init__(self, root: Path):
        self.root = root
        self.runs: dict[str, SimpleNamespace] = {}

    def create_run(self, experiment_id, tags, run_name):
        run_id = f"{len(self.runs) + 1:032x}"
        info = SimpleNamespace(
            run_id=run_id,
            experiment_id=experiment_id,
            artifact_uri=f"mlflow-artifacts:/3/{run_id}/artifacts",
            status="RUNNING",
            tags=tags,
        )
        self.runs[run_id] = info
        return SimpleNamespace(info=info)

    def log_artifact(self, run_id, path, artifact_path):
        target = self.root / run_id / artifact_path if artifact_path else self.root / run_id
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target / Path(path).name)

    def get_run(self, run_id):
        return SimpleNamespace(info=self.runs[run_id])

    def set_terminated(self, run_id, status):
        self.runs[run_id].status = status


class FakeImageHandle:
    def __init__(self, arr_rgb_or_u8: np.ndarray, mpp: float = 0.24):
        self.arr = arr_rgb_or_u8
        h, w = arr_rgb_or_u8.shape[:2]
        self.dimensions = (w, h)
        self.level_dimensions = ((w, h),)
        self.level_downsamples = (1.0,)
        self.properties = {"openslide.mpp-x": str(mpp), "openslide.mpp-y": str(mpp)}

    def read_region(self, loc, level, size):
        x, y = loc
        w, h = size
        crop = self.arr[y : y + h, x : x + w]
        if crop.ndim == 2:
            rgba = np.stack([crop, crop, crop, np.full_like(crop, 255)], axis=-1)
        else:
            alpha = np.full((*crop.shape[:2], 1), 255, dtype=np.uint8)
            rgba = np.concatenate([crop, alpha], axis=-1)
        return Image.fromarray(rgba, "RGBA")

    def close(self):
        pass


@pytest.fixture
def chained_e574_study(tmp_path, monkeypatch):
    rng = np.random.default_rng(77)
    n_train, n_val, n_test, width = 16, 4, 1, 6
    n_dev = n_train + n_val

    wsi_dir = tmp_path / "wsi"
    cm5_dir = tmp_path / "cm5"
    epi_dir = tmp_path / "epi"
    qc_dir = tmp_path / "qc"
    sel_dir = tmp_path / "selection"
    fcos_dir = tmp_path / "fcos"
    for d in (wsi_dir, cm5_dir, epi_dir, qc_dir, sel_dir, fcos_dir):
        d.mkdir()

    slides = [f"{SLIDE_PREFIX}{i:02d}" for i in range(n_dev + n_test)]
    splits = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    records = [f"2026/{i + 1:03d}-1" for i in range(n_train)] + [
        f"2026/{100 + j:03d}-1" for j in range(n_val)
    ] + ["2026/999-1"]
    folds = [(i % 5) + 1 for i in range(n_train)] + [0] * (n_val + n_test)
    target = np.clip(
        np.array([(-0.55 if i % 2 == 0 else 0.55) + rng.normal(0, 0.08) for i in range(n_dev)]),
        -0.9,
        0.9,
    )

    roster_rows = ["slide_id,split,record_num,fold"]
    mapping_rows = ["path,split,record_num,mammaprint_index"]
    grade_rows = ["slide_id,grade"]
    sel_entries = []
    wsi_images: dict[str, np.ndarray] = {}
    mask_images: dict[str, np.ndarray] = {}

    # 3 fields horizontally (3072 x 1024):
    # field 0 [0,1024): clean (residual=0), epithelium=200 (p>0.5), holds real mitosis + dust speck
    # field 1 [1024,2048): clean (residual=0), epithelium=0 (stroma), holds non-epithelial candidate
    # field 2 [2048,3072): dirty (residual=255), holds residual-artifact candidate
    for i, sid in enumerate(slides):
        ext = "tiff" if i % 2 == 0 else "mrxs"
        wsi_p = wsi_dir / f"{sid}.{ext}"
        wsi_p.write_bytes(b"wsi")
        tiff_name = f"{sid}.tiff"

        img = np.full((1024, 3072, 3), (235, 195, 220), dtype=np.uint8)
        # Add texture so Laplacian variance is positive and varies across fields
        noise = rng.integers(-15, 16, (1024, 3072, 3))
        img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)
        # Put dark mitosis blobs in field 0 (more on high-risk slides!)
        n_real = 3 if (i < n_dev and target[i] < 0) else 1
        for k in range(n_real):
            cx = 200 + k * 150
            img[495:505, cx - 5 : cx + 5] = (70, 45, 95)
        # Put a carbon-dust speck at (800, 500) in field 0
        img[497:503, 797:803] = (4, 4, 4)
        # Put a stromal candidate at (1500, 500) in field 1
        img[495:505, 1495:1505] = (70, 45, 95)
        # Put a dirty-field candidate at (2500, 500) in field 2
        img[495:505, 2495:2505] = (70, 45, 95)
        wsi_images[str(wsi_p)] = img

        # Masks at 1/16 resolution: (64, 192) -> 64 cols per field
        cm5_arr = np.full((64, 192), 200, dtype=np.uint8)
        res_arr = np.zeros((64, 192), dtype=np.uint8)
        res_arr[:, 128:] = 255  # field 2 is dirty
        epi_arr = np.zeros((64, 192), dtype=np.uint8)
        epi_arr[:, :64] = 200  # field 0 is epithelial

        for mpath, marr in (
            (cm5_dir / tiff_name, cm5_arr),
            (qc_dir / f"ResidualArtifactsAndCoverage_coverage_mask_{tiff_name}", res_arr),
            (epi_dir / tiff_name, epi_arr),
        ):
            mpath.write_bytes(b"mask")
            mask_images[f"{mpath.parent.name}/{mpath.name}"] = marr

        sel_entries.append({"slide_id": sid, "split": splits[i], "path": str(wsi_p)})
        if splits[i] == "test":
            continue
        roster_rows.append(f"{sid},{splits[i]},{records[i]},{folds[i]}")
        mapping_rows.append(f"{sid}.{ext},{splits[i]},{records[i]},{target[i]:.17g}")
        if splits[i] == "train":
            grade_rows.append(f"{sid},{3 if target[i] < 0 else 1}")

    sel_manifest = {"schema_version": 1, "level": 1, "slides": sel_entries}
    sel_manifest["digest"] = hashlib.sha256(
        json.dumps(sel_manifest, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    (sel_dir / "manifest.json").write_text(json.dumps(sel_manifest))

    roster_p = tmp_path / "roster.csv"
    mapping_p = tmp_path / "mapping.csv"
    grade_p = tmp_path / "grades.csv"
    roster_p.write_text("\n".join(roster_rows) + "\n")
    mapping_p.write_text("\n".join(mapping_rows) + "\n")
    grade_p.write_text("\n".join(grade_rows) + "\n")
    roster_sha = file_digest(roster_p)
    mapping_sha = file_digest(mapping_p)

    # Write FCOS train shard + val run
    train_run = "a" * 32
    val_run = "b" * 32
    for rid, indices in ((train_run, list(range(n_train))), (val_run, list(range(n_train, n_dev)))):
        rdir = fcos_dir / rid
        rdir.mkdir()
        srows = []
        for idx in indices:
            sid = slides[idx]
            sdir = rdir / "slides" / sid
            sdir.mkdir(parents=True)
            pq.write_table(
                pa.table(
                    {
                        "gx": pa.array([0, 1, 2], pa.int64()),
                        "gy": pa.array([0, 0, 0], pa.int64()),
                        "x0": pa.array([0, 1024, 2048], pa.int64()),
                        "y0": pa.array([0, 0, 0], pa.int64()),
                        "sample": pa.array([True, True, True], pa.bool_()),
                        "block": pa.array([0, -1, -1], pa.int64()),
                        "read_ok": pa.array([True, True, True], pa.bool_()),
                        "cancer_mm2": pa.array([1.0, 1.0, 1.0], pa.float64()),
                    }
                ),
                sdir / "fields.parquet",
            )
            n_real = 3 if target[idx] < 0 else 1
            df, dx, dy, ds, dic, dcv = [], [], [], [], [], []
            for k in range(n_real):
                df.append(0); dx.append(200.0 + k * 150.0); dy.append(500.0); ds.append(0.9); dic.append(True); dcv.append(200)
            # Dust in field 0, stromal in field 1, dirty in field 2
            df.extend([0, 1, 2])
            dx.extend([800.0, 1500.0, 2500.0])
            dy.extend([500.0, 500.0, 500.0])
            ds.extend([0.8, 0.8, 0.8])
            dic.extend([True, True, True])
            dcv.extend([200, 200, 200])
            pq.write_table(
                pa.table(
                    {
                        "field": pa.array(df, pa.int64()),
                        "x": pa.array(dx, pa.float64()),
                        "y": pa.array(dy, pa.float64()),
                        "score": pa.array(ds, pa.float64()),
                        "in_cancer": pa.array(dic, pa.bool_()),
                        "cancer_value": pa.array(dcv, pa.int64()),
                    }
                ),
                sdir / "detections.parquet",
            )
            srows.append(
                {
                    "slide_id": sid,
                    "split": splits[idx],
                    "sample_mitoses": n_real + 3,
                    "sample_cancer_mm2": 3.0,
                    "density_per_mm2": (n_real + 3) / 3.0,
                }
            )
        pq.write_table(pa.Table.from_pylist(srows), rdir / "summary.parquet")

    # E563 synthetic directory
    h1_feats = (
        rng.normal(0, 1.0, size=(n_dev, width))
        + target[:, None] * np.array([[1.8, -1.2, 0.4, 0.0, 0.0, 0.0]])
    ).astype(np.float32)
    fams = np.array([s2.canonical_family(r) for r in records[:n_dev]])
    tr_i, va_i = np.arange(n_train), np.arange(n_train, n_dev)
    replayed, _ = s2.refit_e563_cohorts(
        h1_feats, target, fams, np.array(folds[:n_dev]), tr_i, va_i
    )
    e563_dir = tmp_path / "e563"
    e563_dir.mkdir()
    np.savez(e563_dir / "reference-head.npz", weights=np.zeros(width), intercept=np.float64(0.0))
    np.savez_compressed(
        e563_dir / f"pooled-{s2.ARM}.private.npz",
        slide_ids=np.array(slides[:n_dev]),
        counts=np.full(n_dev, 10, dtype=np.int64),
        features=h1_feats,
    )
    np.savez_compressed(
        e563_dir / "predictions.private.npz",
        train_ids=np.array(slides[:n_train]),
        val_ids=np.array(slides[n_train:n_dev]),
        **{
            f"{s2.ARM}__grouped_oof_1428": replayed["grouped_oof_1428"],
            f"{s2.ARM}__validation_304": replayed["validation_304"],
        },
    )
    write_json(
        e563_dir / "manifest.json",
        {
            "experiment": "E563",
            "artifacts": {p.name: file_digest(p) for p in sorted(e563_dir.iterdir())},
        },
    )

    for mod in (s1, s2):
        monkeypatch.setattr(mod, "ROSTER_SHA256", roster_sha)
        monkeypatch.setattr(mod, "SELECTION_DIGEST", sel_manifest["digest"])
    monkeypatch.setattr(s1, "MANIFEST_SHA256", file_digest(sel_dir / "manifest.json"))
    monkeypatch.setattr(s1, "REVIEW_SLIDE_MOD", 1)  # export review crops from every train slide
    monkeypatch.setattr(s2, "SPLIT_COUNTS", {"train": n_train, "val": n_val})
    monkeypatch.setattr(s2, "DRAWS", 30)
    monkeypatch.setattr(s2, "refuse_unpublished_shards", lambda _: None)

    opened_log: list[str] = []

    def wsi_opener(path):
        opened_log.append(path)
        return FakeImageHandle(wsi_images[path], mpp=0.24)

    def mask_opener(path):
        p = Path(path)
        return FakeImageHandle(mask_images[f"{p.parent.name}/{p.name}"], mpp=3.84)

    s1_config = {
        "reference_roster": {"path": str(roster_p), "sha256": roster_sha},
        "selection": {"uri": str(sel_dir)},
        "fcos": {
            "uri_template": str(fcos_dir / "{run_id}"),
            "train_shard_runs": {"0": train_run},
            "train_summary_bytes": {"0": (fcos_dir / train_run / "summary.parquet").stat().st_size},
            "val_run_id": val_run,
            "val_summary_bytes": (fcos_dir / val_run / "summary.parquet").stat().st_size,
            "val_summary_sha256": file_digest(fcos_dir / val_run / "summary.parquet"),
        },
        "heatmap_uri": str(cm5_dir),
        "epithelium_root": str(epi_dir),
        "qc_masks_root": str(qc_dir),
        "source_roots": [str(wsi_dir)],
    }

    return SimpleNamespace(
        root=tmp_path,
        s1_config=s1_config,
        wsi_opener=wsi_opener,
        mask_opener=mask_opener,
        opened_log=opened_log,
        test_wsi=str(wsi_dir / f"{slides[-1]}.{'tiff' if (len(slides) - 1) % 2 == 0 else 'mrxs'}"),
        roster_pin={"path": str(roster_p), "sha256": roster_sha},
        mapping_pin={"path": str(mapping_p), "sha256": mapping_sha},
        grade_pin={"path": str(grade_p), "sha256": file_digest(grade_p)},
        e563_dir=e563_dir,
        target=target,
        replayed=replayed,
        tr_i=tr_i,
        va_i=va_i,
    )


def test_e574_stage1_resume_review_html_and_stage2_chained(chained_e574_study):
    st = chained_e574_study
    client = FakeClient(st.root / "mlflow")
    scratch = st.root / "scratch"
    scratch.mkdir()

    # 0. Simulate a crash on slide #1 (0 slides done, e.g. wrong heatmap URI): retry opens a fresh run
    def fail_immediately(path):
        raise OSError("simulated first-slide staging failure")

    with pytest.raises(OSError, match="simulated first-slide"):
        s1.run(
            st.s1_config, 0, 2, st.root / "state" / "s0", scratch, 1,
            client=client, opener=fail_immediately, mask_opener=st.mask_opener,
        )
    (dead_rid,) = client.runs
    assert client.runs[dead_rid].status == "FAILED"

    # 1. Simulate a crash mid-shard 0 (after >=1 slide succeeds), then resume in the same MLflow run!
    calls = {"n": 0}

    def flaky_opener(path):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("transient Ceph read drop")
        return st.wsi_opener(path)

    with pytest.raises(OSError, match="transient"):
        s1.run(
            st.s1_config, 0, 2, st.root / "state" / "s0", scratch, 1,
            client=client, opener=flaky_opener, mask_opener=st.mask_opener,
        )
    assert len(client.runs) == 2
    rid0 = [r for r in client.runs if r != dead_rid][0]
    assert client.runs[rid0].status == "FAILED"
    assert client.runs[dead_rid].status == "FAILED"

    agg0 = s1.run(
        st.s1_config, 0, 2, st.root / "state" / "s0", scratch, 1,
        client=client, opener=st.wsi_opener, mask_opener=st.mask_opener,
    )
    assert client.runs[rid0].status == "FINISHED"
    assert agg0["run_id"] == rid0
    assert SLIDE_PREFIX not in json.dumps(agg0)

    # Re-running a finished shard must raise
    with pytest.raises(ValueError, match="already finished"):
        s1.run(
            st.s1_config, 0, 2, st.root / "state" / "s0", scratch, 1,
            client=client, opener=st.wsi_opener, mask_opener=st.mask_opener,
        )

    # Run shard 1 cleanly
    agg1 = s1.run(
        st.s1_config, 1, 2, st.root / "state" / "s1", scratch, 1,
        client=client, opener=st.wsi_opener, mask_opener=st.mask_opener,
    )
    assert agg1["test_inputs"] == []
    # Test WSI must NEVER have been opened
    assert all(p != st.test_wsi for p in st.opened_log)

    # 2. Verify blinded precision review HTML builder & scorer
    review_dirs = [st.root / "state" / "s0" / "review_packet", st.root / "state" / "s1" / "review_packet"]
    items = review_tool.load_review_items(review_dirs)
    assert {it["bucket"] for it in items} == set(review_tool.BUCKETS)
    selected = review_tool.select_blinded_sample(items, per_bucket=10)
    page = review_tool.render_html(selected)
    # Blinded guarantee: zero bucket labels or slide IDs in HTML
    for secret in (*review_tool.BUCKETS, SLIDE_PREFIX):
        assert secret not in page
    # Score synthetic ratings where kept_all is mostly true mitoses and dropped is mostly non_mitosis
    ratings = {
        rec["code"]: ("mitosis" if rec["bucket"] == "kept_all" else "non_mitosis")
        for rec in selected
    }
    score_res = review_tool.score_ratings(ratings, selected)
    assert score_res["kept_precision"] == pytest.approx(1.0)
    assert score_res["dropped_precision"] == pytest.approx(0.0)
    assert score_res["precision_gate_passes"] is True

    # 3. Chain Stage 2 onto the 2 completed Stage-1 shards
    shards_map = {
        "0": str(st.root / "mlflow" / agg0["run_id"]),
        "1": str(st.root / "mlflow" / agg1["run_id"]),
    }
    s2_config = {
        "reference_roster": st.roster_pin,
        "data_mapping": st.mapping_pin,
        "grade_table": st.grade_pin,
        "e563": {
            "root": str(st.e563_dir),
            "manifest_sha256": file_digest(st.e563_dir / "manifest.json"),
        },
        "expected_baseline": {
            "grouped_oof_1428": s2.arm_metrics(st.target[st.tr_i], st.replayed["grouped_oof_1428"]),
            "validation_304": s2.arm_metrics(st.target[st.va_i], st.replayed["validation_304"]),
        },
        "p24_shards": {"shards": shards_map},
    }
    s2_out = st.root / "stage2_out"
    agg2 = s2.run(s2_config, s2_out, scratch, threads=1)
    assert agg2["experiment"] == "E574"
    assert agg2["test_inputs"] == []
    assert agg2["replay_checks"]["oof_max_abs_diff_vs_stored"] <= 1e-10
    assert SLIDE_PREFIX not in json.dumps(agg2, allow_nan=False)

    # Check exact synthetic attrition: every slide had 1 dirty, 1 dust, 1 stromal candidate dropped!
    attr = agg2["candidate_attrition"]["train"]["counts"]
    assert attr["indep_drop_residual"] == 16
    assert attr["indep_drop_dust"] == 16
    assert attr["indep_drop_epi_gt127"] == 32  # field 1 + field 2 both outside epithelium
    assert attr["seq_kept_p24_full"] == sum(3 if st.target[i] < 0 else 1 for i in range(16))

    # Grade positive control evaluated and passed (Spearman rho = 1.0 on synthetic high/low)
    assert agg2["grade_positive_control"]["status"] == "evaluated"
    assert agg2["grade_positive_control"]["passes_positive_control_ge_0.245"] is True

    # All required arms present including required no-epithelium ablation & A2 L0 focus
    oof_arms = agg2["cohorts"]["grouped_oof_1428"]["arm_metrics"]
    for arm in (
        "e563_baseline",
        "fcos_unfiltered",
        "fcos_residual90_only",
        "fcos_artefact_filtered",
        "fcos_p24_full",
        "fcos_p24_full_on_clean_tumour",
        "fcos_p24_full_nonzero_epi",
        "fcos_l0_focus_drop10",
        "fcos_l0_focus_within_format",
        "fcos_p24_plus_l0_focus",
        "fcos_p24_all_fields",
        "fcos_p24_uncertainty_gated",
        "fcos_p24_hinge_q75",
    ):
        assert arm in oof_arms


def test_stage2_identity_and_go_rule():
    assert s2.STAGE1_WORKFLOW == s1.WORKFLOW
    assert s2.SELECTION_DIGEST == s1.SELECTION_DIGEST
    good = {
        "delta_auroc": 0.006,
        "delta_auroc_ci": [0.001, 0.011],
        "delta_index_mae": -0.002,
        "delta_strong_high_risk_misses": -1,
    }
    assert s2.go_decision(good)["go"] is True
    bad = dict(good, delta_strong_high_risk_misses=1)
    assert s2.go_decision(bad)["go"] is False
    with pytest.raises(ValueError, match="unpublished"):
        s2.refuse_unpublished_shards({"0": "mlflow-artifacts:/3/<run_id>/artifacts"})


# ------------------------------------------------------------------ manifest compliance


def _assert_clean_k8s_job(job: dict) -> None:
    text = json.dumps(job)
    assert "ephemeral-storage" not in text
    assert "sizeLimit" not in text
    assert "activeDeadlineSeconds" not in text
    assert s1.FORBIDDEN_TEST_FCOS_RUN not in text
    pod = job["spec"]["template"]["spec"]
    assert {"name": "scratch", "emptyDir": {}} in pod["volumes"]
    c = pod["containers"][0]
    assert c["securityContext"]["readOnlyRootFilesystem"] is True
    assert c["resources"]["requests"] == c["resources"]["limits"]


def test_e574_stage1_manifests_are_label_blind_and_match_committed():
    rendered = render_stage1()
    assert rendered["kind"] == "List"
    jobs = rendered["items"]
    assert len(jobs) == SHARDS
    for shard, job in enumerate(jobs):
        assert job["metadata"]["namespace"] == "rationai-jobs-ns"
        assert job["metadata"]["annotations"][PREFIX + "target-context"] == "kubas-cluster"
        _assert_clean_k8s_job(job)
        c = job["spec"]["template"]["spec"]["containers"][0]
        mounts = {m["mountPath"]: m for m in c["volumeMounts"]}
        assert mounts["/mnt/data"]["readOnly"] is True
        assert mounts[s1.EPITHELIUM_ROOT]["readOnly"] is True
        assert mounts[s1.QC_MASKS_ROOT]["readOnly"] is True
        env = {e["name"]: e["value"] for e in c["env"]}
        raw = base64.b64decode(env[PAYLOAD_ENV], validate=True)
        assert (
            hashlib.sha256(raw).hexdigest()
            == job["metadata"]["annotations"][PREFIX + "source-payload-sha256"]
        )
        cfg = json.loads(json.loads(gzip.decompress(raw))[CONFIG_NAME])
        assert "data_mapping" not in cfg  # Stage 1 is strictly label-blind
        assert f"--shard {shard} --shards {SHARDS}" in c["args"][0]
    assert json.loads((ROOT / STAGE1_MANIFEST).read_text()) == rendered


def test_e574_stage2_manifest_published_and_placeholder_refusal(tmp_path):
    published = render_stage2(require_published=True)
    assert published["metadata"]["name"] == STAGE2_JOB
    assert published["metadata"]["annotations"][PREFIX + "input-cards-published"] == "true"
    _assert_clean_k8s_job(published)
    assert (ROOT / CARD).is_file()
    assert json.loads((ROOT / STAGE2_MANIFEST).read_text()) == published

    # Verify placeholder refusal remains intact if any shard run ID is unpublished
    from scripts.ml.render_e574_p24_mitosis_eval_job import E563_WITNESS

    (tmp_path / CARD).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / E563_WITNESS).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / E563_WITNESS, tmp_path / E563_WITNESS)
    card_text = (ROOT / CARD).read_text(encoding="utf-8")
    (tmp_path / CARD).write_text(
        card_text.replace("e84bdd0c5646446f837993bd358f0400", "<run_id>"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="<run_id>"):
        render_stage2(require_published=True, root=tmp_path)
    draft = render_stage2(require_published=False, root=tmp_path)
    assert draft["metadata"]["annotations"][PREFIX + "input-cards-published"] == "false"


def test_e574_heatmap_uri_matches_default_yaml_experiment_2():
    """Regression test: CM5 cancer heatmaps live in MLflow experiment 2, not 3."""
    import yaml

    default_cfg = yaml.safe_load((ROOT / "configs/data/default.yaml").read_text())
    expected = default_cfg["dataset"]["mlflow_uris"]["cancer_masks"]
    assert expected == "mlflow-artifacts:/2/70b1c915966d43e3b5be46668075bd93/artifacts/heatmaps"
    assert s1.HEATMAP_URI == expected

    rendered = render_stage1()
    for job in rendered["items"]:
        env = {e["name"]: e["value"] for e in job["spec"]["template"]["spec"]["containers"][0]["env"]}
        cfg = json.loads(json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))[CONFIG_NAME])
        assert cfg["heatmap_uri"] == expected
        assert job["metadata"]["name"].endswith("-20261211-r2")

