"""MP-SWEEP-OCT17-SEEDS-1: corrected epithelium masks for the October sweep."""

import base64
import gzip
import json
import shutil
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import mlflow
import numpy as np
import pandas as pd
import pytest

from preprocessing.slide_statistics import file_digest
from scripts.ml import render_mp_sweep_oct17_seeds_1_jobs as renderer
from scripts.ml import run_mp_sweep_oct17_seeds_1_epithelium_masks as masks
from scripts.ml import run_mp_sweep_oct17_seeds_1_mask_ridge as ridge


EVIDENCE = renderer.ROOT / "outputs/experiment-overview/evidence"
SCORE_MANIFEST = EVIDENCE / "mp-sweep-oct17-seeds-1-epithelium-scores.jobs.json"
FAINT = np.array([1, 1, 127, 0], dtype=np.uint8)  # old score 0.75, corrected 0
STRONG = np.array([128, 255, 1, 0], dtype=np.uint8)  # old score 0.75, corrected 0.5
SPLITS = {"slide-0": "train", "slide-1": "train", "slide-2": "val", "slide-3": "test"}


@pytest.fixture
def scan(tmp_path, monkeypatch):
    """Four slides with a faint tile (x=0) and a strong tile (x=112) each."""

    def overlay(roi, paths, x, y, mpp_x, mpp_y):
        assert roi.bounds == (0, 0, 224, 224)
        return [np.ma.array(STRONG if v else FAINT) for v in x.to_pylist()]

    names = ("ratiopath", "ratiopath.tiling", "ratiopath.tiling.overlays")
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules[names[-1]]._tile_overlay = overlay
    monkeypatch.setattr(
        masks,
        "ProcessPoolExecutor",
        lambda workers, mp_context: ThreadPoolExecutor(workers),
    )
    source, heatmaps = tmp_path / "mou_5_224_scan", tmp_path / "heatmaps"
    bags = tmp_path / "bags"
    for folder in (source, heatmaps, bags):
        folder.mkdir()
    geometry = {"level": 5, "tile_extent_x": 224, "tile_extent_y": 224}
    pd.DataFrame(
        [
            {"id": f"id-{stem}", "path": f"/s/{stem}.svs", "mpp_x": 7.8, "mpp_y": 7.8}
            | geometry
            for stem in SPLITS
        ]
    ).to_parquet(source / "slides.parquet")
    rows = [
        {"slide_id": f"id-{stem}", "x": x, "y": 0, "cancer_overlap": cancer}
        for x, cancer in ((112, 0.4), (0, 0.9))  # interleaved slides, unsorted tiles
        for stem in SPLITS
    ]
    tiles = pd.DataFrame(rows).assign(epithelium_overlap=0.75)
    tiles.to_parquet(source / "tiles.parquet")
    for stem in SPLITS:
        (heatmaps / f"{stem}.tiff").touch()
        pd.DataFrame({"x": [0, 112], "y": 0, "embedding": [[1.0], [2.0]]}).to_parquet(
            bags / f"{stem}.parquet"
        )
    mapping = tmp_path / "mapping.csv"
    pd.DataFrame(
        {"path": [f"/s/{stem}.svs" for stem in SPLITS], "split": SPLITS.values()}
    ).to_csv(mapping)
    monkeypatch.chdir(tmp_path)
    tracking = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking)
    mlflow.set_tracking_uri(tracking)
    yield {
        "level": 5,
        "scan": {
            "uri": str(source),
            "sha256": {name: file_digest(source / name) for name in masks.FILES},
        },
        "epithelium_root": str(heatmaps),
        "data_mapping": str(mapping),
        "embeddings": {"uri": str(bags), "path": str(bags)},
        "epithelium_cutoff": 0.25,
    }
    while mlflow.active_run():
        mlflow.end_run()
    mlflow.set_tracking_uri(None)


def test_rescored_scan_drops_faint_tiles_from_the_datasets(scan, tmp_path):
    report = masks.score(scan, tmp_path / "scratch", 2)
    name = "mou_5_224_scan_epithel_p50"
    tiles = pd.read_parquet(tmp_path / "scratch" / name / "tiles.parquet")
    assert tiles["epithelium_overlap"].tolist() == [0.5] * 4 + [0.0] * 4
    assert tiles["epithelium_area_nonzero"].tolist() == [0.75] * 8
    assert tiles["epithelium_mean_probability"][4] == pytest.approx(129 / 4 / 255)
    assert tiles["slide_id"].tolist() == [f"id-{stem}" for stem in SPLITS] * 2
    coverage = report["training_coverage"]
    assert (coverage["slides"], coverage["tiles"]) == (2, 4)  # training slides only
    kept = {
        (row["score"], row["epithelium_cutoff"], row["strategy"]): row["tiles"]
        for row in coverage["masks"]
    }
    old, new = (("epithelium_area_nonzero", 0.25), ("epithelium_area_p50", 0.25))
    assert [kept[(*old, s)] for s in ("epithelium_only", "and", "or")] == [4, 2, 4]
    assert [kept[(*new, s)] for s in ("epithelium_only", "and", "or")] == [2, 0, 4]
    assert "slide-" not in json.dumps(report)

    scan["scan"] = {"uri": str(tmp_path / "scratch" / name)}
    masks.filter_level(scan, tmp_path)
    runs = mlflow.search_runs(experiment_names=["MammaPrint"])
    runs = runs[runs["tags.mlflow.runName"].str.startswith("filter-")]
    counts = {}
    for _, run in runs.iterrows():
        dataset = run["params.dataset_name"]
        manifest = mlflow.artifacts.load_dict(
            f"{run['artifact_uri']}/filter_manifest.json"
        )
        assert manifest["dataset_name"] == dataset
        counts[dataset] = manifest["tiles"]
    assert counts == {
        "l5_epithel_p50_025_embed": 4,
        "l5_epithel_p50_and_cancer_025_05_embed": 0,
        "l5_epithel_p50_or_cancer_025_05_embed": 8,
    }


def test_rescoring_stops_unless_the_old_rule_reproduces_the_scan(scan, tmp_path):
    path = tmp_path / "mou_5_224_scan/tiles.parquet"
    with pytest.raises(ValueError, match="pinned checksum"):
        masks.score(
            scan | {"scan": scan["scan"] | {"sha256": dict.fromkeys(masks.FILES)}},
            tmp_path / "a",
            1,
        )
    tiles = pd.read_parquet(path)
    tiles.loc[3, "epithelium_overlap"] = 0.75 - 1e-6
    tiles.to_parquet(path)
    scan["scan"]["sha256"]["tiles.parquet"] = file_digest(path)
    with pytest.raises(ValueError, match="does not reproduce 1 scan"):
        masks.score(scan, tmp_path / "b", 1)
    (tmp_path / "heatmaps/slide-1.tiff").unlink()
    with pytest.raises(ValueError, match="1 scanned slides have no epithelium"):
        masks.score(scan, tmp_path / "c", 1)
    assert mlflow.search_runs(search_all_experiments=True).empty


def ridge_config(tmp_path, scale):
    """Twenty slides whose index is visible only in tiles with p > 0.5 epithelium."""
    rng = np.random.default_rng(0)
    roster, mapping, slides, tiles = [], [], [], []
    for folder in ("train", "val", "scan"):
        (tmp_path / folder).mkdir()
    for i in range(40):
        split = "train" if i < 30 else "val"
        stem, record = f"slide-{i}", f"2024/{100 + i}"
        index = (i % 2 - 0.5) * scale
        roster.append((stem, split, record, i % 5 + 1 if i < 30 else 0))
        mapping.append((f"{stem}.svs", record, split, index))
        slides.append(
            {"id": i, "path": f"{stem}.svs", "level": 5}
            | dict.fromkeys(("stride_x", "stride_y"), 112)
            | dict.fromkeys(("tile_extent_x", "tile_extent_y"), 224)
        )
        x = 112 * np.arange(4)
        noise = rng.normal(scale=20, size=2)
        vectors = np.float32([[index, 0], [index, 0], noise, noise])
        pd.DataFrame({"x": x, "y": 0, "embedding": list(vectors)}).to_parquet(
            tmp_path / split / f"{stem}.parquet"
        )
        tiles.append(
            pd.DataFrame(
                {
                    "slide_id": i,
                    "x": x,
                    "y": 0,
                    "epithelium_overlap": [0.9, 0.3, 0.1, 0.0],
                    "epithelium_area_nonzero": [1.0, 1.0, 1.0, 0.2],
                    "cancer_overlap": [0.9, 0.2, 0.9, 0.2],
                }
            )
        )
    columns = ["slide_id", "split", "record_num", "fold"]
    pd.DataFrame(roster, columns=columns).to_csv(tmp_path / "roster.csv", index=False)
    columns = ["path", "record_num", "split", "mammaprint_index"]
    pd.DataFrame(mapping, columns=columns).to_csv(tmp_path / "map.csv", index=False)
    pd.DataFrame(slides).to_parquet(tmp_path / "scan/slides.parquet")
    pd.concat(tiles).to_parquet(tmp_path / "scan/tiles.parquet")
    return {
        "experiment": renderer.EXPERIMENT,
        "level": 5,
        "mapping_path": str(tmp_path / "map.csv"),
        "mapping_sha256": file_digest(tmp_path / "map.csv"),
        "reference_roster": {
            "path": str(tmp_path / "roster.csv"),
            "sha256": file_digest(tmp_path / "roster.csv"),
        },
        "counts": {"train": 30, "val": 10},
        "embeddings": {split: str(tmp_path / split) for split in ("train", "val")},
        "scores": {"uri": str(tmp_path / "scan")},
        "epithelium_cutoff": 0.25,
        "stride": 112,
        "width": 2,
        "alpha": 0.01,
    }


def test_ridge_compares_old_and_corrected_masks_on_the_same_slides(tmp_path):
    masks_by_arm = dict(
        zip(
            ridge.ARMS,
            ridge.tile_masks(np.array([[0.0, 1.0, 0.9], [0.5, 0.5, 0.5]]), 0.25),
            strict=True,
        )
    )
    assert {arm: keep.tolist() for arm, keep in masks_by_arm.items()} == {
        "tissue": [True, True],
        "cm5": [True, False],
        "e025_nonzero": [True, True],
        "ean5_nonzero": [True, False],
        "eor5_nonzero": [True, True],
        "e025_p50": [False, True],
        "ean5_p50": [False, False],
        "eor5_p50": [True, True],
    }

    config = ridge_config(tmp_path, scale=0.8)
    report = ridge.run(config, tmp_path / "out", tmp_path / "scratch", 2)
    assert json.loads((tmp_path / "out/metrics.json").read_bytes()) == report
    for name, slides in (("grouped_oof", 30), ("validation", 10)):
        cohort = report["cohorts"][name]
        assert cohort["slides"] == slides
        arms = cohort["arms"]
        assert set(arms) == set(ridge.ARMS)
        assert arms["e025_p50"]["index_mae"] < 0.01 < arms["e025_nonzero"]["index_mae"]
        first = cohort["contrasts"][0]
        assert (first["arm"], first["baseline"]) == ("e025_p50", "e025_nonzero")
        assert first["delta_index_mae_ci"][1] < 0
        assert first["delta_index_mae"] == pytest.approx(
            arms["e025_p50"]["index_mae"] - arms["e025_nonzero"]["index_mae"]
        )
    assert "slide-" not in json.dumps(report)


def container(job):
    return job["spec"]["template"]["spec"]["containers"][0]


def check_policy(job):
    text = json.dumps(job)
    assert "ephemeral-storage" not in text and "activeDeadlineSeconds" not in text
    assert "<run_id>" not in text
    volumes = {v["name"]: v for v in job["spec"]["template"]["spec"]["volumes"]}
    assert volumes["scratch"]["emptyDir"] == {}
    assert len(job["metadata"]["name"]) <= 61


def test_score_jobs_match_the_committed_manifest():
    rendered = renderer.render("score")
    assert json.loads(SCORE_MANIFEST.read_bytes()) == rendered
    for job in rendered["items"]:
        check_policy(job)
        assert all(
            m["readOnly"]
            for m in container(job)["volumeMounts"]
            if m["name"] != "scratch"
        )


@pytest.fixture
def cards(tmp_path, monkeypatch):
    """Copies of the cards with made-up run IDs, outside the repository."""
    root = renderer.ROOT
    paths = [root / renderer.SCAN_PINS]
    for level in renderer.LEVELS:
        paths += [
            root / p.format(level) for p in (renderer.SCAN_CARD, renderer.TISSUE_CARD)
        ]
        paths += [
            root / renderer.MASKS_CARD.format(family, level)
            for family, _ in renderer.MASKS.values()
        ]
    for i, path in enumerate(paths):
        target = tmp_path / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        target.write_text(target.read_text().replace("<run_id>", f"{i:032x}"))
    monkeypatch.setattr(renderer, "ROOT", tmp_path)
    return tmp_path


def test_later_stages_render_from_published_cards_only(cards):
    for stage in ("ridge", "filter"):
        jobs = renderer.render(stage)["items"]
        assert len(jobs) == 4
        for job in jobs:
            check_policy(job)
            env = {e["name"]: e.get("value") for e in container(job)["env"]}
            files = json.loads(
                gzip.decompress(base64.b64decode(env["MAMMAPRINT_MASK_SCREEN_PAYLOAD"]))
            )
            config = json.loads(files["screen-config.json"])
            assert config["epithelium_cutoff"] == 0.25
            source = config["scan" if stage == "filter" else "scores"]["uri"]
            assert source.endswith("_all_masks_threshold_scan_epithel_p50")
    card = cards / renderer.SCAN_CARD.format(3)
    card.write_text(card.read_text().replace("artifacts:/3/", "artifacts:/3/<run_id>"))
    for stage in ("ridge", "filter"):
        with pytest.raises(ValueError, match="still holds <run_id>"):
            renderer.render(stage)


def test_fit_jobs_cover_the_mask_axis_with_the_sweep_recipe(cards):
    jobs = renderer.render("fit")["items"]
    assert len({job["metadata"]["name"] for job in jobs}) == len(jobs) == 24
    fits = 0
    for job in jobs:
        check_policy(job)
        _, _, recipe, spec, *_ = container(job)["args"]
        assert recipe == renderer.RECIPE
        spec = json.loads(spec.replace("$$", "$"))
        fits += len(spec["runs"])
        assert [run["id"] for run in spec["runs"]] == ["seed-0", "seed-1", "seed-2"]
        argv = spec["runs"][0]["argv"]
        assert {"test_after_fit=false", "ml/head=linear", "~datamodule.test"} <= {*argv}
        uris = [arg for arg in argv if ".uris." in arg]
        assert len(uris) == 4 and all("mlflow-artifacts:/3/0000" in uri for uri in uris)
        limits = container(job)["resources"]["limits"]
        assert limits["nvidia.com/mig-1g.10gb"] == 1
    assert fits == 72
    card = cards / renderer.MASKS_CARD.format("epithel_p50", 4)
    card.write_text(card.read_text().replace("artifacts:/3/", "artifacts:/3/<run_id>"))
    with pytest.raises(ValueError, match="still holds <run_id>"):
        renderer.render("fit")
