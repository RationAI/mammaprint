"""Synthetic tests for the E595/E596/E612 H1 tissue residual90 worker and its offline Job."""

import base64
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml import e595_ridge_core as core
from scripts.ml import fit_optimus_l1_benchmark as optimus
from scripts.ml import fit_tiling_values_mask_pools as tiling
from scripts.ml import render_e595_e596_e612_h1_tissue_residual90_job as renderer
from scripts.ml import run_e563_h1_residual90_ridge as e563
from scripts.ml import run_e586_h1_fold_ensemble as e586
from scripts.ml import run_e595_e596_e612_h1_tissue_residual90 as worker
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)


WIDTH = 6
DRAWS = 40
PRIVATE = "synthetic-private"
MANIFEST = (
    ROOT
    / "outputs/experiment-overview/evidence/e595-e596-e612-h1-tissue-residual90.job.json"
)


def synthetic(n_families=40, per_family=3, n_val_families=10, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"2024/{i:03d}" for i in range(n_families)]
    families = np.repeat(names, per_family)
    n = len(families)
    val_rows = np.arange(n - n_val_families * per_family, n)
    splits = np.array(["train"] * n)
    splits[val_rows] = "val"
    families[val_rows[0]] = names[0]
    fold_by_family = {f: 1 + i % 5 for i, f in enumerate(names)}
    folds = np.where(splits == "train", [fold_by_family[f] for f in families], 0)
    latent = rng.normal(size=n)
    target = np.where(latent > 0, 1, -1) * (0.05 + np.abs(latent)) * 0.3
    ids = np.array([f"{PRIVATE}-{i:03d}" for i in range(n)])
    return ids, splits, families, folds, target, latent


def patch(monkeypatch, ids, splits, families, folds, target):
    roster = {
        s: {"split": sp, "record_num": f, "fold": int(k)}
        for s, sp, f, k in zip(ids, splits, families, folds, strict=True)
    }
    members = {
        s: type("M", (), {"split": sp, "record_num": f, "target": float(t)})()
        for s, sp, f, t in zip(ids, splits, families, target, strict=True)
    }
    counts = {
        "train": int((splits == "train").sum()),
        "val": int((splits == "val").sum()),
    }
    monkeypatch.setattr(core, "SPLIT_COUNTS", counts)
    monkeypatch.setattr(core, "WIDTH", WIDTH)
    monkeypatch.setattr(core, "DRAWS", DRAWS)
    monkeypatch.setattr(core, "load_reference_roster", lambda config: roster)
    monkeypatch.setattr(core, "load_membership", lambda path, labels: members)
    monkeypatch.setattr(core, "check_file", lambda spec: spec["path"])
    monkeypatch.setattr(core, "canonical_family", lambda record: record)
    monkeypatch.setattr(worker, "refuse_unpublished", lambda arms: None)


def tile_bag(rng, n, latent, width=WIDTH):
    """N tiles on the stride-224 grid; vectors carry the slide's latent signal."""
    xy = np.array(
        [(224 * (i % 7), 224 * (i // 7)) for i in range(n)], dtype=np.int64
    ).reshape(n, 2)
    vectors = rng.normal(size=(n, width)).astype(np.float32)
    vectors[:, 1] += np.float32(2 * latent)
    return xy, vectors


def write_bag(path, xy, vectors):
    pq.write_table(
        pa.table(
            {
                "x": pa.array(xy[:, 0], pa.int64()),
                "y": pa.array(xy[:, 1], pa.int64()),
                "embedding": pa.array(list(vectors), pa.list_(pa.float32())),
            }
        ),
        path,
    )


@pytest.fixture
def world(tmp_path, monkeypatch):
    ids, splits, families, folds, target, latent = synthetic()
    patch(monkeypatch, ids, splits, families, folds, target)
    rng = np.random.default_rng(1)
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    cm5 = rng.normal(size=(len(ids), WIDTH)).astype(np.float32)
    cm5[:, 0] += 3 * latent
    cm5_counts = rng.integers(5, 40, size=len(ids))
    # E563 directory.
    e563_dir = tmp_path / "e563"
    e563_dir.mkdir()
    scores = core.score_cohorts(cm5, target, families, folds, train, val)
    np.savez_compressed(
        e563_dir / core.POOLED, slide_ids=ids, counts=cm5_counts, features=cm5
    )
    np.savez_compressed(
        e563_dir / core.PREDICTIONS,
        train_ids=ids[train],
        val_ids=ids[val],
        **{f"{core.ARM}__{c}": s for c, s in scores.items()},
    )
    witnesses, cohorts = {}, {}
    for cohort, rows in zip(core.COHORTS, (train, val), strict=True):
        metrics = core.arm_metrics(target[rows], scores[cohort])
        draws = core.cohort_draws(target[rows], families[rows])
        witnesses[cohort] = {
            "auroc": metrics["auroc"],
            "index_mae": metrics["index_mae"],
            "bootstrap_draw_sha256": core.draw_digest(draws),
        }
        cohorts[cohort] = {
            "arm_metrics": {core.ARM: metrics},
            "bootstrap_draw_sha256": witnesses[cohort]["bootstrap_draw_sha256"],
        }
    head = "e" * 64
    write_json(
        e563_dir / core.AGGREGATE,
        {"experiment": "E563", "head_sha256": head, "cohorts": cohorts},
    )
    write_json(
        e563_dir / core.MANIFEST,
        {
            "experiment": "E563",
            "head_sha256": head,
            "roster_sha256": core.ROSTER_SHA256,
            "mapping_sha256": core.MAPPING_SHA256,
            "artifacts": {n: file_digest(e563_dir / n) for n in core.ARTIFACTS},
        },
    )
    # Tissue bags: small bags on some slides, one empty bag in training.
    archive = {split: tmp_path / f"embeddings_{split}" for split in ("train", "val")}
    for directory in archive.values():
        directory.mkdir()
    sizes = rng.integers(3, 30, size=len(ids))
    sizes[train[7]] = 0
    band_rows = {"train": [], "val": []}
    for i, slide in enumerate(ids):
        xy, vectors = tile_bag(rng, int(sizes[i]), latent[i])
        write_bag(archive[splits[i]] / f"{slide}.parquet", xy, vectors)
        for x, y in xy:
            band_rows[splits[i]].append(
                {
                    "slide_id": slide,
                    "x": int(x),
                    "y": int(y),
                    "cm5": bool(rng.random() < 0.3),
                    "stroma_centre": bool(rng.random() < 0.7),
                    "epithelium_distance_um": float(
                        np.inf if rng.random() < 0.1 else rng.uniform(0, 300)
                    ),
                }
            )
    bands = {"files": {}}
    for split, rows in band_rows.items():
        path = tmp_path / f"bands-{split}.private.parquet"
        frame = pd.DataFrame(rows).sample(frac=1, random_state=3)
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
        bands["files"][split] = {"path": str(path), "sha256": file_digest(path)}
    config = {
        "reference_roster": {"path": "roster", "sha256": core.ROSTER_SHA256},
        "data_mapping": {"path": "mapping", "sha256": core.MAPPING_SHA256},
        "e563": {
            "directory": str(e563_dir),
            "manifest_sha256": file_digest(e563_dir / core.MANIFEST),
            "head_sha256": head,
        },
        "witnesses": witnesses,
        "tissue": {
            "uris": {s: str(p) for s, p in archive.items()},
            "card_sha256": "c" * 64,
        },
        "bands": bands,
        "studies": ["E595", "E596", "E612"],
    }
    # Route synthetic slides with fewer than 10 tissue or 12 CM5 tiles.
    monkeypatch.setattr(worker, "ROUTE_AREA_MM2", 10 * worker.TILE_AREA_MM2)
    monkeypatch.setattr(worker, "CM5_ROUTE_TILES", 12)
    monkeypatch.setattr(
        worker, "MIN_DELTA_AUROC", -1.0
    )  # never stop at the pre-check here
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (tmp_path / "out").mkdir()
    data = (ids, splits, families, folds, target, cm5, sizes)
    return config, tmp_path / "out" / "result", scratch, data


# ------------------------------------------------------------------ copies


def test_light_copies_match_the_e563_and_e586_originals():
    ids, splits, families, folds, target, latent = synthetic()
    rng = np.random.default_rng(4)
    x = rng.normal(size=(len(ids), WIDTH)) + latent[:, None]
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    a = core.score_cohorts(x, target, families, folds, train, val)
    b = e563.score_cohorts(x, target, families, folds, train, val)
    for cohort in core.COHORTS:
        assert np.array_equal(a[cohort], b[cohort])
    gram = x @ x.T
    left = core.dual_predictions(gram, target, train, val, worker.ALPHAS)
    right = optimus.dual_predictions(gram, target, train, val, worker.ALPHAS)
    assert np.array_equal(left[0], right[0])
    plans = [
        core.cross_validation(train, folds, families, target),
        optimus.cross_validation(train, folds, families, target),
    ]
    assert all(
        k1 == k2 and np.array_equal(f1, f2) and np.array_equal(h1, h2)
        for (k1, f1, h1), (k2, f2, h2) in zip(*plans, strict=True)
    )
    y, s = target[train], a[core.COHORTS[0]]
    assert core.point_estimates(y, s) == tiling.point_estimates(y, s)
    assert core.arm_metrics(y, s) == e563.arm_metrics(y, s)
    draws = core.cohort_draws(y, families[train])
    assert core.paired_contrast(y, s, -s, draws) == e563.paired_contrast(
        y, s, -s, draws
    )
    assert core.draw_digest(draws) == e563.draw_digest(draws)
    assert core.miss_transitions(y, s, -s) == e586.miss_transitions(y, s, -s)


# ------------------------------------------------------------------ end to end


def test_run_replays_e563_then_reports_all_three_studies_without_slide_ids(world):
    config, output, scratch, (_, splits, *_rest) = world
    aggregate = worker.run(config, output, scratch)
    text = json.dumps(aggregate, allow_nan=False)
    assert PRIVATE not in text
    assert aggregate["test_inputs"] == []
    for replay in aggregate["e563_replay"].values():
        assert replay["metric_max_abs_difference"] <= core.TOL
        assert replay["score_max_abs_difference"] <= core.TOL
    assert aggregate["tissue_residual90_tiles"]["grouped_oof_1428"]["empty_bags"] == 1
    e595 = aggregate["results"]["E595"]
    assert set(e595["decision"]) >= {"go", "auroc_gain_with_ci_above_zero"}
    ledger = e595["ledger"]["cm5_tissue_nested_alpha"]
    assert [entry["scope"] for entry in ledger] == [
        "1",
        "2",
        "3",
        "4",
        "5",
        "validation",
    ]
    assert all(entry["alpha"] in worker.ALPHAS for entry in ledger)
    assert all(len(entry["coefficient_norms_cm5_tissue"]) == 2 for entry in ledger)
    oof = e595["cohorts"]["grouped_oof_1428"]
    assert oof["slides"] == int((splits == "train").sum())
    assert len(oof["contrasts"]) == 4
    e596 = aggregate["results"]["E596"]
    primary = e596["triggers"]["residual90_tissue_area_below_5mm2"]
    assert primary["status"] == "fitted"
    assert primary["precheck"]["grouped_oof_1428"]["routed_slides"] > 0
    assert len(primary["random_route_control"]["per_seed"]) == 10
    assert "routed_subset" in primary["cohorts"]["grouped_oof_1428"]
    secondary = e596["triggers"]["cm5_residual90_below_100_tiles"]
    assert secondary["decision"]["note"].startswith("cannot pass")
    assert e596["routing"]["empty_tissue_bags_not_routable"]["grouped_oof_1428"] == 1
    e612 = aggregate["results"]["E612"]
    assert set(e612["band_tiles"]["grouped_oof_1428"]) == {
        "noncm5_tiles",
        "d50",
        "d100",
        "d200",
    }
    chosen = {entry["chosen"] for entry in e612["ledger"]["cm5_band_nested"]}
    assert chosen <= {"d50", "d100", "d200"}
    assert isinstance(e612["band_beats_count_matched_control"], bool)
    files = {p.name for p in output.iterdir()}
    assert files == {
        "aggregate.json",
        "manifest.json",
        "pooled-tissue-residual90.private.npz",
        "predictions.private.npz",
    }
    with np.load(output / "predictions.private.npz") as saved:
        assert "cm5_tissue_nested_alpha__grouped_oof_1428" in saved.files


def test_replay_gate_runs_before_any_tissue_bag_is_read(world, monkeypatch):
    config, output, scratch, _ = world
    config["witnesses"]["validation_304"]["auroc"] += 1e-6

    def forbidden(*args, **kwargs):
        raise AssertionError("tissue bags were read before the replay gate")

    monkeypatch.setattr(worker, "pool_tissue", forbidden)
    with pytest.raises(ValueError, match="validation_304 witness"):
        worker.run(config, output, scratch)
    # A saved prediction that differs fails the replay itself.
    config["witnesses"]["validation_304"]["auroc"] -= 1e-6
    with np.load(f"{config['e563']['directory']}/{core.PREDICTIONS}") as data:
        predictions = dict(data)
    _, target, folds, families, train, val = core.development(config)
    with np.load(f"{config['e563']['directory']}/{core.POOLED}") as data:
        features = data["features"]
    predictions[f"{core.ARM}__validation_304"] = (
        predictions[f"{core.ARM}__validation_304"] + 1e-8
    )
    with pytest.raises(ValueError, match="validation_304 replay failed"):
        core.replay(
            features,
            target,
            families,
            folds,
            train,
            val,
            predictions,
            config["witnesses"],
        )


def test_placeholder_tissue_uris_are_refused(world, monkeypatch):
    config, output, scratch, _ = world
    monkeypatch.setattr(worker, "refuse_unpublished", core.refuse_unpublished)
    config["tissue"]["uris"] = {
        split: f"mlflow-artifacts:/3/<run_id>/artifacts/x/embeddings_{split}"
        for split in ("train", "val")
    }
    with pytest.raises(ValueError, match="unpublished"):
        worker.run(config, output, scratch)


def test_band_table_must_match_the_bag_coordinates(world):
    config, output, scratch, _ = world
    path = Path(config["bands"]["files"]["val"]["path"])
    frame = pq.read_table(path).to_pandas()
    frame.loc[frame.index[0], "x"] += 7 * 224
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
    config["bands"]["files"]["val"]["sha256"] = file_digest(path)
    with pytest.raises(ValueError, match="coordinate sets differ"):
        worker.run(config, output, scratch)


def test_band_table_digest_and_placeholder_are_checked(world):
    config, output, scratch, _ = world
    config["bands"]["files"]["train"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pinned digest"):
        worker.run(config, output, scratch)
    config["bands"]["files"]["train"]["sha256"] = "<run_id>"
    with pytest.raises(ValueError, match="unpublished"):
        worker.run(config, output, scratch)


def test_e612_requires_the_band_table_and_e595_alone_runs_without_it(world):
    config, output, scratch, _ = world
    config["studies"] = ["E595"]
    with pytest.raises(ValueError, match="band table"):
        worker.run(config, output, scratch)
    config["bands"] = None
    aggregate = worker.run(config, output, scratch)
    assert set(aggregate["results"]) == {"E595"}


def test_a_low_oracle_ceiling_stops_the_trigger(world, monkeypatch):
    config, output, scratch, _ = world
    monkeypatch.setattr(worker, "MIN_DELTA_AUROC", 2.0)
    config["studies"], config["bands"] = ["E596"], None
    aggregate = worker.run(config, output, scratch)
    for trigger in aggregate["results"]["E596"]["triggers"].values():
        assert trigger["status"].startswith("stopped_at_precheck")
        assert "cohorts" not in trigger


# ------------------------------------------------------------------ pieces


def test_design_imputes_from_present_fit_rows_only():
    rng = np.random.default_rng(0)
    block = rng.normal(size=(8, 3))
    present = np.array([1, 1, 0, 1, 1, 1, 0, 1], bool)
    block[~present] = np.nan
    fit = np.array([0, 1, 2, 3])
    design = worker.Design((np.ones((8, 2)), None), (block, present))
    x = design.features(fit)
    assert np.allclose(x[2, 2:5], block[[0, 1, 3]].mean(axis=0))
    assert np.allclose(x[6, 2:5], block[[0, 1, 3]].mean(axis=0))
    assert x[2, 5] == 1 and x[0, 5] == 0
    assert np.allclose(design.gram(fit), x @ x.T)
    moved = block.copy()
    moved[5] += 100  # a present row outside the fit partition
    again = worker.Design((np.ones((8, 2)), None), (moved, present))
    assert np.allclose(again.features(fit)[2], x[2])
    with pytest.raises(ValueError, match="no present rows"):
        design.gram(np.array([2, 6]))


def test_fixed_alpha_on_a_complete_design_is_the_e563_recipe():
    ids, splits, families, folds, target, latent = synthetic()
    rng = np.random.default_rng(2)
    x = (rng.normal(size=(len(ids), WIDTH)) + latent[:, None]).astype(np.float32)
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    a = worker.fixed_alpha(
        worker.Design((x, None)), target, families, folds, train, val
    )
    b = core.score_cohorts(x, target, families, folds, train, val)
    for cohort in core.COHORTS:
        assert np.max(np.abs(a[cohort] - b[cohort])) <= 1e-10


def test_nested_selection_ignores_held_out_labels():
    ids, splits, families, folds, target, latent = synthetic()
    rng = np.random.default_rng(5)
    x = (rng.normal(size=(len(ids), WIDTH)) + latent[:, None]).astype(np.float32)
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    designs = {"a": worker.Design((x, None))}
    scores, ledger = worker.nested(designs, target, families, folds, train, val)
    changed = target.copy()
    held = train[folds[train] == 3]
    changed[held] = -5 * changed[held]
    again, _ = worker.nested(designs, changed, families, folds, train, val)
    local = folds[train] == 3
    oof = core.COHORTS[0]
    assert np.allclose(scores[oof][local], again[oof][local], atol=1e-10)
    assert len(ledger) == 6


def test_choose_prefers_larger_alpha_then_earlier_key_on_ties():
    table = {("d50", 0): 0.8, ("d50", 2): 0.8, ("d100", 2): 0.8, ("d100", 3): 0.7}
    assert worker.choose(table, ["d50", "d100"]) == ("d50", 2)
    table[("d100", 3)] = 0.8 + 1e-13
    assert worker.choose(table, ["d50", "d100"]) == ("d100", 3)


def test_precheck_oracle_ceiling_changes_only_routed_scores():
    y = np.array([-0.5, -0.2, 0.1, 0.4, 0.3, -0.1])
    score = np.array([0.2, -0.1, -0.2, 0.3, 0.1, -0.3])
    routed = np.array([1, 0, 1, 0, 0, 0], bool)
    out = worker.precheck(y, score, routed)
    labels = y >= 0
    from sklearn.metrics import roc_auc_score

    oracle = score.copy()
    oracle[0], oracle[2] = -9, 9
    expected = roc_auc_score(labels, oracle) - roc_auc_score(labels, score)
    assert out["oracle_ceiling_delta_auroc"] == pytest.approx(expected)
    assert (
        out["routed_slides"] == 2 and out["routed_e563"]["strong_high_risk_misses"] == 1
    )
    assert (
        worker.precheck(y, score, np.zeros(6, bool))["oracle_ceiling_delta_auroc"] == 0
    )


def test_area_route_uses_the_nominal_l1_tile_area():
    assert pytest.approx((224 * 0.485 / 1000) ** 2) == worker.TILE_AREA_MM2
    limit = worker.ROUTE_AREA_MM2 / worker.TILE_AREA_MM2
    assert 423 < limit < 424  # 423 tiles route, 424 do not


def test_count_matched_control_is_seeded_without_replacement():
    candidates = np.arange(3, 40, 2)
    a = worker.control_rows("slide", 50, candidates, 7)
    b = worker.control_rows("slide", 50, candidates, 7)
    c = worker.control_rows("slide", 100, candidates, 7)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert len(set(a)) == 7 and set(a) <= set(candidates)
    assert len(worker.control_rows("slide", 50, np.array([], int), 0)) == 0


def test_align_bands_reorders_flags_to_the_bag_rows():
    xy = np.array([[0, 0], [224, 0], [0, 224]])
    band = {
        "x": np.array([0, 0, 224]),
        "y": np.array([224, 0, 0]),
        "cm5": np.array([True, False, False]),
        "stroma_centre": np.array([False, True, True]),
        "epithelium_distance_um": np.array([1.0, 2.0, 3.0]),
    }
    flags = worker.align_bands(band, xy)
    assert flags["epithelium_distance_um"].tolist() == [2.0, 3.0, 1.0]
    assert flags["cm5"].tolist() == [False, False, True]
    with pytest.raises(ValueError, match="no band rows"):
        worker.align_bands(None, xy)


# ------------------------------------------------------------------ manifest


def walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def payload(job):
    container = job["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item["value"] for item in container["env"]}
    files = json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))
    return env[PAYLOAD_ENV], files, json.loads(files[CONFIG_NAME])


def test_published_render_is_reproducible_and_follows_the_cluster_rules(tmp_path):
    # The E595 dataset run is verified and its card holds the real run ID, so the
    # committed manifest is the published render.
    job = renderer.render(require_published=True)
    assert MANIFEST.read_text() == json.dumps(job, indent=2) + "\n"
    assert job["metadata"]["name"] == renderer.JOB and len(renderer.JOB) <= 63
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    annotations = job["metadata"]["annotations"]
    assert annotations["mammaprint.rationai.org/input-cards-published"] == "true"
    assert annotations["mammaprint.rationai.org/e612-band-card"] == "pending"
    keys = {key for key, _ in walk(job)}
    assert not keys & {"activeDeadlineSeconds", "ephemeral-storage", "sizeLimit"}
    assert not any("gpu" in key.lower() for key in keys)
    assert job["spec"]["backoffLimit"] == 0
    container = job["spec"]["template"]["spec"]["containers"][0]
    assert container["resources"] == {
        "requests": {"cpu": "4", "memory": "8Gi"},
        "limits": {"cpu": "4", "memory": "8Gi"},
    }
    mounts = container["volumeMounts"]
    writable = [m for m in mounts if m["name"] == "results" and not m.get("readOnly")]
    assert [m["mountPath"] for m in writable] == ["/fit-output"]
    assert not any("test" in m.get("subPath", "").split("/") for m in mounts)
    encoded, files, config = payload(job)
    assert len(encoded) <= renderer.PAYLOAD_LIMIT
    assert set(renderer.package()) <= set(files)
    assert "scripts/ml/run_e563_h1_residual90_ridge.py" not in files
    assert config["studies"] == ["E595", "E596"] and config["bands"] is None
    recorded = json.loads((ROOT / renderer.WITNESS).read_bytes())
    assert config["e563"]["manifest_sha256"] == recorded["manifest_sha256"]
    assert config["witnesses"]["grouped_oof_1428"]["auroc"] == 0.8579017264276227
    core.refuse_unpublished({"tissue_residual90": config["tissue"]})
    assert "<run_id>" not in json.dumps(config["tissue"])
    # A card that still holds placeholders is refused by the final render.
    (tmp_path / renderer.TISSUE_CARD).parent.mkdir(parents=True)
    card = (ROOT / renderer.TISSUE_CARD).read_text()
    run_id = "5a1f9b8faef04858a054a634dce3faf0"
    assert card.count(run_id) == 5
    (tmp_path / renderer.TISSUE_CARD).write_text(card.replace(run_id, "<run_id>"))
    with pytest.raises(ValueError, match="placeholders"):
        renderer.render(require_published=True, root=tmp_path)


def test_published_cards_enable_the_final_render_and_e612(tmp_path):
    for card in (renderer.TISSUE_CARD, renderer.BAND_CARD):
        (tmp_path / card).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / card, tmp_path / card)
    tissue = tmp_path / renderer.TISSUE_CARD
    tissue.write_text(tissue.read_text().replace("<run_id>", "a" * 32))
    band = yaml.safe_load((tmp_path / renderer.BAND_CARD).read_text())
    band["artifact_root"] = (
        "/mnt/projects/mammaprint/magnification-mask-screen/band-job"
    )
    for split in ("train", "val"):
        band["artifacts"][split]["sha256"] = "b" * 64
    (tmp_path / renderer.BAND_CARD).write_text(yaml.safe_dump(band))
    job = renderer.render(require_published=True, root=tmp_path)
    _, _, config = payload(job)
    core.refuse_unpublished({"tissue_residual90": config["tissue"]})
    assert config["studies"] == ["E595", "E596", "E612"]
    mounts = {
        m["mountPath"]: m
        for m in job["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    }
    band_mount = mounts["/fit-input/e612/bands-train.private.parquet"]
    assert band_mount["readOnly"]
    assert (
        band_mount["subPath"]
        == "mammaprint/magnification-mask-screen/band-job/bands-train.private.parquet"
    )
