import base64
import gzip
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from preprocessing.embedding_selection import TILE_SCHEMA, selection_digest
from preprocessing.slide_statistics import file_digest
from scripts.ml import run_e584_h1_blur_filter as s2
from scripts.ml import run_e584_h1_laplacian_scores as s1
from scripts.ml.render_e584_h1_blur_filter_job import JOB as STAGE2_JOB
from scripts.ml.render_e584_h1_blur_filter_job import render as render_stage2
from scripts.ml.render_e584_h1_laplacian_score_jobs import (
    ENTRY as STAGE1_ENTRY,
)
from scripts.ml.render_e584_h1_laplacian_score_jobs import (
    PREFIX,
    SHARDS,
)
from scripts.ml.render_e584_h1_laplacian_score_jobs import (
    render as render_stage1,
)
from scripts.ml.render_magnification_mask_screen_jobs import CONFIG_NAME, PAYLOAD_ENV


def box_blur(image, passes):
    out = image.astype(np.float64)
    for _ in range(passes):
        p = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        out = sum(p[i : i + out.shape[0], j : j + out.shape[1]] for i in range(3) for j in range(3)) / 9
    return out.round().astype(np.uint8)


# ------------------------------------------------------------------ pixels


def test_laplacian_variance_drops_sharply_on_a_blurred_copy():
    rng = np.random.default_rng(0)
    sharp = np.kron(rng.integers(0, 256, (28, 28, 3)), np.ones((8, 8, 1))).astype(np.uint8)
    sharp = (sharp.astype(int) + rng.integers(-20, 21, sharp.shape)).clip(0, 255).astype(np.uint8)
    blurred = box_blur(sharp, 4)
    sharp_vl, sharp_mean = s1.tile_features(sharp)
    blurred_vl, blurred_mean = s1.tile_features(blurred)
    assert sharp_vl > 20 * blurred_vl
    assert abs(sharp_mean - blurred_mean) < 2  # blur keeps brightness, kills edges
    flat = np.full((224, 224, 3), 200, dtype=np.uint8)
    assert s1.tile_features(flat)[0] == 0.0


def test_grayscale_and_laplacian_match_opencv_exactly():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    for _ in range(5):
        rgb = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
        gray = s1.grayscale(rgb)
        np.testing.assert_array_equal(gray, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        reference = cv2.Laplacian(gray, cv2.CV_64F, ksize=1)
        np.testing.assert_array_equal(s1.laplacian(gray), reference)
        assert s1.tile_features(rgb)[0] == pytest.approx(reference.var(), rel=1e-12)


def test_transparent_pixels_are_composited_on_white():
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[:2, :, :] = (10, 20, 30, 255)
    rgb = s1.composite_white(Image.fromarray(rgba, "RGBA"))
    np.testing.assert_array_equal(rgb[:2], np.broadcast_to((10, 20, 30), (2, 4, 3)))
    np.testing.assert_array_equal(rgb[2:], np.full((2, 4, 3), 255))


# ------------------------------------------------------------------ synthetic study


TRAIN, VAL, TEST = 10, 2, 1
SLIDE_PREFIX = "qslideid"  # absent from pytest's tmp paths, so a hit means a leaked ID
GRID = (5, 4)  # tiles in x and y at level 1


class FakeSlide:
    level_downsamples = (1.0, 2.0)

    def __init__(self, image, log, path):
        self.image, self.log, self.path = image, log, path

    def read_region(self, location, level, size):
        assert level == 1
        x, y = (int(v / self.level_downsamples[level]) for v in location)
        crop = self.image[y : y + size[1], x : x + size[0]]
        alpha = np.full((*crop.shape[:2], 1), 255, dtype=np.uint8)
        return Image.fromarray(np.concatenate((crop, alpha), axis=2), "RGBA")

    def close(self):
        self.log.append(("closed", self.path))


def blur_passes(index, tile):
    """Blur passes for one tile; tiles 0 and 1 are not residual90.

    Every slide has one strongly blurred tile (variance about 50), one mildly
    blurred tile (about 430) and, on every third slide, a second very blurred tile
    (about 17). The rest are sharp (about 20,000).
    """
    if tile == 2 + index % 18:
        return 2
    if index % 3 == 0 and tile == 2 + (index + 9) % 18:
        return 3
    if tile == 2 + (index + 4) % 18:
        return 1
    return 0


def slide_image(index):
    rng = np.random.default_rng(100 + index)
    image = np.zeros((GRID[1] * 224, GRID[0] * 224, 3), dtype=np.uint8)
    for ty in range(GRID[1]):
        for tx in range(GRID[0]):
            tile = rng.integers(60, 230, (224, 224, 3), dtype=np.uint8)
            blur = blur_passes(index, ty * GRID[0] + tx)
            image[ty * 224 : (ty + 1) * 224, tx * 224 : (tx + 1) * 224] = box_blur(tile, blur)
    return image


class FakeClient:
    def __init__(self, root):
        self.root, self.runs = root, {}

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

    def get_run(self, run_id):
        return SimpleNamespace(info=self.runs[run_id])

    def log_artifact(self, run_id, path, artifact_path):
        target = self.root / run_id / artifact_path
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target / Path(path).name)

    def list_artifacts(self, run_id, path):
        return [
            SimpleNamespace(path=f"{path}/{p.name}", is_dir=False, file_size=p.stat().st_size)
            for p in sorted((self.root / run_id / path).iterdir())
        ]

    def set_terminated(self, run_id, status):
        self.runs[run_id].status = status


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Roster, mapping, frozen selection archive, fake WSIs and E563-like bags."""
    wsi = tmp_path / "wsi"
    wsi.mkdir()
    selection = tmp_path / "selection"
    selection.mkdir()
    slides, entries, tables, images = [], [], {}, {}
    roster_rows = ["slide_id,split,record_num,fold"]
    mapping_rows = ["path,split,record_num,mammaprint_index"]
    target = np.tile([-0.5, 0.5], 6)
    for i in range(TRAIN + VAL + TEST):
        slide = f"{SLIDE_PREFIX}{i:02d}"
        split = "train" if i < TRAIN else "val" if i < TRAIN + VAL else "test"
        xs, ys = np.meshgrid(np.arange(GRID[0]) * 224, np.arange(GRID[1]) * 224)
        n = xs.size
        residual = np.full(n, 0.95)
        residual[0] = 0.5  # one non-residual90 tile per slide
        residual[1] = 0.90  # equality is rejected
        table = pa.table(
            {
                "x": xs.ravel(),
                "y": ys.ravel(),
                "sample_rank": np.arange(n),
                "tissue_overlap": np.ones(n),
                "blur_overlap": np.ones(n),
                "folding_overlap": np.ones(n),
                "residual_overlap": residual,
                "cancer_overlap": np.ones(n),
                "epithelium_overlap": np.ones(n),
            },
            schema=TILE_SCHEMA,
        )
        tables[slide] = table
        path = wsi / f"{slide}.{'tiff' if i % 3 == 0 else 'mrxs'}"
        path.write_bytes(b"synthetic")
        images[str(path)] = slide_image(i)
        entries.append(
            {
                "slide_id": slide,
                "split": split,
                "path": str(path),
                "level": 1,
                "tile_extent_x": 224,
                "tile_extent_y": 224,
                "tile_count": n,
                "selection_digest": selection_digest(table),
                "shard": 0,
            }
        )
        if split == "test":
            continue
        slides.append(slide)
        fold = i // 2 + 1 if split == "train" else 0
        record = {0: "2026/001-1", 10: "2026/1-2"}.get(i, f"external{i}")
        roster_rows.append(f"{slide},{split},{record},{fold}")
        mapping_rows.append(f"{slide}.mrxs,{split},{record},{target[i]}")
    manifest = {"schema_version": 1, "level": 1, "cap": 3000, "seed": 42, "shards": 1, "slides": entries}
    manifest["digest"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    (selection / "manifest.json").write_text(json.dumps(manifest))
    with tarfile.open(selection / "frozen.tar.gz", "w:gz") as archive:
        archive.add(selection / "manifest.json", "selection/manifest.json")
        for slide, table in tables.items():
            buffer = io.BytesIO()
            pq.write_table(table, buffer)
            info = tarfile.TarInfo(f"selection/tiles/{slide}.parquet")
            info.size = buffer.tell()
            buffer.seek(0)
            archive.addfile(info, buffer)
    pins = {}
    for name, rows in (("reference_roster", roster_rows), ("data_mapping", mapping_rows)):
        file = tmp_path / f"{name}.csv"
        file.write_text("\n".join(rows) + "\n")
        pins[name] = {"path": str(file), "sha256": file_digest(file)}
    for module in (s1, s2):
        monkeypatch.setattr(module, "ROSTER_SHA256", pins["reference_roster"]["sha256"])
        monkeypatch.setattr(module, "SELECTION_DIGEST", manifest["digest"])
    monkeypatch.setattr(s1, "MANIFEST_SHA256", file_digest(selection / "manifest.json"))
    monkeypatch.setattr(s1, "SELECTION_URI", str(selection))
    monkeypatch.setattr(s1, "SOURCE_ROOTS", (str(wsi),))
    log = []
    return SimpleNamespace(
        root=tmp_path,
        pins=pins,
        slides=slides,
        target=target[: TRAIN + VAL],
        tables=tables,
        selection_config={
            "uri": str(selection),
            "manifest_sha256": file_digest(selection / "manifest.json"),
            "digest": manifest["digest"],
        },
        opener=lambda path: (log.append(("open", path)), FakeSlide(images[path], log, path))[1],
        log=log,
        test_path=entries[-1]["path"],
    )


def stage1(study, client, shard, shards, opener=None):
    config = {"reference_roster": study.pins["reference_roster"], "selection": study.selection_config}
    scratch = study.root / "scratch"
    return s1.run(
        config, shard, shards, study.root / "state" / f"shard-{shard}", scratch, 1,
        client=client, opener=opener or study.opener,
    )


def test_stage1_scores_only_development_residual90_tiles_and_resumes(study):
    client = FakeClient(study.root / "mlflow")
    calls = {"n": 0}

    def flaky(path):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("synthetic read failure")
        return study.opener(path)

    with pytest.raises(OSError, match="synthetic"):
        stage1(study, client, 0, 2, flaky)
    (run_id,) = client.runs
    assert client.runs[run_id].status == "FAILED"
    done = (study.root / "state" / "shard-0" / "progress.jsonl").read_text().splitlines()
    assert len(done) == 2
    opened_before = sum(1 for kind, _ in study.log if kind == "open")

    aggregate = stage1(study, client, 0, 2)
    assert client.runs[run_id].status == "FINISHED"
    assert aggregate["run_id"] == run_id
    shard_slides = study.slides[0::2]
    assert sum(1 for kind, _ in study.log if kind == "open") - opened_before == len(shard_slides) - 2
    assert all(path != study.test_path for _, path in study.log)
    published = sorted(p.stem for p in (study.root / "mlflow" / run_id / "scores").iterdir())
    assert published == shard_slides
    table = pq.read_table(study.root / "mlflow" / run_id / "scores" / f"{shard_slides[0]}.parquet")
    assert table.schema == s1.SCORE_SCHEMA
    assert table.num_rows == GRID[0] * GRID[1] - 2
    xy = np.column_stack((table["x"].to_numpy(), table["y"].to_numpy()))
    np.testing.assert_array_equal(np.lexsort((xy[:, 1], xy[:, 0])), np.arange(len(xy)))
    image = slide_image(0)
    x, y = int(xy[3, 0]), int(xy[3, 1])
    expected = s1.tile_features(image[y : y + 224, x : x + 224])
    assert table["laplacian_variance"][3].as_py() == pytest.approx(expected[0], rel=1e-12)
    text = json.dumps(aggregate)
    assert SLIDE_PREFIX not in text
    assert aggregate["test_inputs"] == []
    assert aggregate["splits"]["train"]["residual90_tiles"] == 5 * table.num_rows
    with pytest.raises(ValueError, match="already finished"):
        stage1(study, client, 0, 2)


def test_stage1_refuses_a_changed_selection_manifest(study, monkeypatch):
    monkeypatch.setattr(s1, "MANIFEST_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="pinned"):
        stage1(study, FakeClient(study.root / "mlflow"), 0, 2)


# ------------------------------------------------------------------ stage 2 rules


def test_stage2_repeats_the_stage1_identity_exactly():
    assert s2.WORKFLOW == s1.WORKFLOW
    assert s2.SELECTION_DIGEST == s1.SELECTION_DIGEST
    assert s2.SCORE_SCHEMA == s1.SCORE_SCHEMA


def test_filter_drops_bottom_tenth_and_floor_with_fallback_and_matched_controls():
    xy = np.column_stack((np.arange(20) * 224, np.zeros(20, dtype=np.int64)))
    values = np.r_[[100.0, 450.0, 450.0], np.linspace(600, 2000, 17)]
    keep, fallback, relative, below, extra = s2.filter_slide(xy, values, 500.0)
    assert (relative, below, extra, fallback) == (2, 3, 1, False)
    np.testing.assert_array_equal(np.flatnonzero(~keep), [0, 1, 2])
    keep, fallback, *_ = s2.filter_slide(xy, np.full(20, 10.0), 300.0)
    assert fallback and keep.all()
    controls = s2.random_controls("slide", 20, 3)
    assert len(controls) == s2.CONTROLS
    assert all((~mask).sum() == 3 for mask in controls)
    for again, mask in zip(s2.random_controls("slide", 20, 3), controls, strict=True):
        np.testing.assert_array_equal(again, mask)
    assert all(mask.all() for mask in s2.random_controls("slide", 20, 0))


def test_absolute_floor_is_clipped_to_the_literature_range():
    assert s2.absolute_floor(np.linspace(0, 100, 101))["floor"] == 300.0
    assert s2.absolute_floor(np.linspace(1000, 9000, 101))["floor"] == 500.0
    mid = s2.absolute_floor(np.linspace(0, 8000, 100001))
    assert mid["floor"] == pytest.approx(400.0)


def test_go_rule_requires_every_condition():
    primary = {
        "paired_family_bootstrap": {
            "filtered_minus_full": {
                "delta_auroc": 0.006,
                "delta_auroc_ci": [0.001, 0.01],
                "delta_index_mae": -0.001,
                "delta_strong_high_risk_misses": 0,
            },
            "filtered_minus_random_mean": {"delta_auroc_ci": [0.0005, 0.01]},
        }
    }
    assert s2.go_decision(primary)["go"]
    primary["paired_family_bootstrap"]["filtered_minus_random_mean"]["delta_auroc_ci"][0] = -0.001
    assert not s2.go_decision(primary)["go"]


# ------------------------------------------------------------------ chained synthetic run


def bags_and_config(study, client, monkeypatch):
    for shard in range(2):
        stage1(study, client, shard, 2)
    shards = {str(i): str(study.root / "mlflow" / run_id) for i, run_id in enumerate(client.runs)}
    monkeypatch.setattr(s2, "SPLIT_COUNTS", {"train": TRAIN, "val": VAL})
    monkeypatch.setattr(s2, "WIDTH", 2)
    monkeypatch.setattr(s2, "DRAWS", 20)
    monkeypatch.setattr(s2, "refuse_unpublished", lambda _: None)
    monkeypatch.setattr(s2, "refuse_unpublished_scores", lambda _: None)
    roster = s2.load_reference_roster(study.pins)
    features, coords = [], {"train": hashlib.sha256(), "val": hashlib.sha256()}
    tiles = {"train": 0, "val": 0}
    rng = np.random.default_rng(7)
    for i, slide in enumerate(study.slides):
        split = roster[slide]["split"]
        table = study.tables[slide]
        keep = table["residual_overlap"].to_numpy() > 0.90
        xy = np.column_stack((table["x"].to_numpy(), table["y"].to_numpy()))[keep]
        xy = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
        coords[split].update(np.asarray((len(xy),), dtype="<i8").tobytes())
        coords[split].update(xy.astype("<i8").tobytes())
        tiles[split] += len(xy)
        vectors = (rng.normal(size=(len(xy), 2)) + study.target[i]).astype(np.float32)
        features.append(vectors.mean(axis=0, dtype=np.float64).astype(np.float32))
        order = rng.permutation(len(xy))  # stored row order differs from score order
        (study.root / "bags" / split).mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "x": xy[order, 0],
                    "y": xy[order, 1],
                    "embedding": pa.array(vectors[order].tolist(), type=pa.list_(pa.float32())),
                }
            ),
            study.root / "bags" / split / f"{slide}.parquet",
        )
    uris = {split: str(study.root / "bags" / split) for split in ("train", "val")}
    _, inventory = s2.open_archives({"uris": uris}, roster)
    slides = sorted(roster)
    families = np.array([s2.canonical_family(roster[s]["record_num"]) for s in slides])
    folds = np.array([roster[s]["fold"] for s in slides])
    train, val = np.arange(TRAIN), np.arange(TRAIN, TRAIN + VAL)
    reference = s2.score_cohorts(np.array(features), study.target, families, folds, train, val)
    config = study.pins | {
        "archive": {"uris": uris, "inventory": inventory},
        "coordinates": {
            split: {"tiles": tiles[split], "sha256": coords[split].hexdigest()} for split in tiles
        },
        "baseline": {
            name: s2.arm_metrics(study.target[rows], reference[name])
            for name, rows in zip(s2.COHORTS, (train, val), strict=True)
        },
        "scores": {"shards": shards},
    }
    return config


def test_chained_synthetic_run_replays_baseline_and_reports_without_ids(study, monkeypatch):
    client = FakeClient(study.root / "mlflow")
    config = bags_and_config(study, client, monkeypatch)
    aggregate = s2.run(config, study.root / "out", study.root / "scratch")
    assert aggregate["status"] == "scored"
    assert aggregate["test_inputs"] == []
    calibration = aggregate["calibration"]
    assert calibration["labels_read"] is False and not calibration["calibration_stop"]
    # The pooled 5th percentile lands on the ~50 tiles, so the floor clips to 300.
    assert calibration["absolute_floor"]["raw_quantile_value"] < 300
    assert calibration["absolute_floor"]["floor"] == 300
    coverage = calibration["coverage"]["train"]["all"]
    assert coverage["relative_rule_tiles"] == TRAIN * 1  # floor(0.1 * 18) per slide
    assert coverage["below_floor_tiles"] == TRAIN + 4  # slides 0, 3, 6 and 9
    assert coverage["below_floor_only_tiles"] == 4
    assert coverage["removed_tiles"] == TRAIN + 4
    assert coverage["fallback_slides"] == 0
    assert set(calibration["coverage"]["train"]["by_source_format"]) == {"mrxs", "tiff"}
    for cohort in aggregate["cohorts"].values():
        assert max(cohort["baseline_replay_absolute_differences"].values()) <= 1e-10
        assert set(cohort["arm_metrics"]) == set(s2.ARMS)
        contrast = cohort["paired_family_bootstrap"]["filtered_minus_full"]
        assert np.isfinite(contrast["delta_auroc_ci"]).all()
    assert set(aggregate["go_rule"]["checks"]) == {
        "delta_auroc_at_least_0.005",
        "delta_auroc_ci_above_0",
        "index_mae_not_worse",
        "strong_high_risk_misses_not_increased",
        "beats_count_matched_random_ci_above_0",
    }
    text = json.dumps(aggregate, allow_nan=False)
    assert SLIDE_PREFIX not in text
    written = json.loads((study.root / "out" / "aggregate.json").read_text())
    assert written["status"] == "scored"
    assert (study.root / "out" / "predictions.private.npz").is_file()


def test_replay_mismatch_stops_before_other_arms(study, monkeypatch):
    client = FakeClient(study.root / "mlflow")
    config = bags_and_config(study, client, monkeypatch)
    config["baseline"]["grouped_oof_1428"]["auroc"] += 1e-6
    with pytest.raises(ValueError, match="replay the E563"):
        s2.run(config, study.root / "out", study.root / "scratch")


def test_calibration_stop_never_reads_labels(study, monkeypatch):
    client = FakeClient(study.root / "mlflow")
    config = bags_and_config(study, client, monkeypatch)
    monkeypatch.setattr(s2, "FLOOR_RANGE", (1e12, 1e12))  # every tile below the floor
    config["data_mapping"] = {"path": str(study.root / "missing.csv"), "sha256": "0" * 64}
    aggregate = s2.run(config, study.root / "out", study.root / "scratch")
    assert aggregate["status"] == "calibration_stop"
    assert "cohorts" not in aggregate
    assert aggregate["calibration"]["coverage"]["train"]["all"]["fallback_slides"] == TRAIN


def test_score_coordinates_must_match_the_witness(study, monkeypatch):
    client = FakeClient(study.root / "mlflow")
    config = bags_and_config(study, client, monkeypatch)
    config["coordinates"]["val"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="witness"):
        s2.run(config, study.root / "out", study.root / "scratch")


# ------------------------------------------------------------------ renderers


def decoded(job):
    container = job["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item["value"] for item in container["env"]}
    payload = base64.b64decode(env[PAYLOAD_ENV], validate=True)
    assert hashlib.sha256(payload).hexdigest() == job["metadata"]["annotations"][
        PREFIX + "source-payload-sha256"
    ]
    return json.loads(gzip.decompress(payload))


def assert_no_storage_limits_or_deadlines(job):
    text = json.dumps(job)
    assert "ephemeral-storage" not in text
    assert "sizeLimit" not in text
    assert "activeDeadlineSeconds" not in text
    pod = job["spec"]["template"]["spec"]
    assert {"name": "scratch", "emptyDir": {}} in pod["volumes"]


def test_stage1_render_has_one_job_per_shard_without_limits_or_labels():
    rendered = render_stage1()
    assert rendered["kind"] == "List"
    jobs = rendered["items"]
    assert len(jobs) == SHARDS
    assert len({job["metadata"]["name"] for job in jobs}) == SHARDS
    for shard, job in enumerate(jobs):
        assert job["metadata"]["namespace"] == "rationai-jobs-ns"
        assert job["metadata"]["annotations"][PREFIX + "target-context"] == "kubas-cluster"
        assert_no_storage_limits_or_deadlines(job)
        container = job["spec"]["template"]["spec"]["containers"][0]
        assert container["resources"] == {
            key: {"cpu": "8", "memory": "12Gi"} for key in ("requests", "limits")
        }
        mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
        assert mounts["/mnt/data"]["readOnly"]
        assert mounts["/mnt/projects/quality_control/resampled_mammaprint"]["readOnly"]
        assert mounts["/fit-input/roster.csv"]["readOnly"]
        files = decoded(job)
        assert STAGE1_ENTRY.replace(".", "/") + ".py" in files
        config = json.loads(files[CONFIG_NAME])
        assert set(config) == {"reference_roster", "selection"}
        assert "data_mapping" not in config  # stage 1 never sees labels
        args = container["args"][0]
        assert f"--shard {shard} --shards {SHARDS}" in args


def test_stage2_render_uses_the_published_card_and_matches_the_manifest():
    # The stage-1 shard run IDs were verified and written to the card on 2026-12-11.
    job = render_stage2(require_published=True)
    assert job["metadata"]["name"] == STAGE2_JOB
    assert job["metadata"]["annotations"][PREFIX + "input-cards-published"] == "true"
    assert_no_storage_limits_or_deadlines(job)
    config = json.loads(decoded(job)[CONFIG_NAME])
    assert len(config["scores"]["shards"]) == SHARDS
    assert all("<run_id>" not in uri for uri in config["scores"]["shards"].values())
    s2.refuse_unpublished_scores(config["scores"]["shards"])
    assert config["coordinates"]["train"]["tiles"] == 4_132_220
    assert config["coordinates"]["val"]["tiles"] == 870_352
    assert all("<run_id>" not in uri for uri in config["archive"]["uris"].values())
    manifest = Path(__file__).resolve().parents[1] / (
        "outputs/experiment-overview/evidence/e584-h1-blur-filter.job.json"
    )
    assert json.loads(manifest.read_text()) == job
    with pytest.raises(ValueError):
        s2.refuse_unpublished_scores({"0": "mlflow-artifacts:/3/<run_id>/artifacts/scores"})
