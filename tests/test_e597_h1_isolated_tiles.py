"""Synthetic tests for the E597 isolated-tile worker and its offline Job."""

import base64
import gzip
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml import run_e563_h1_residual90_ridge as e563
from scripts.ml import run_e597_h1_isolated_tiles as worker
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.render_e597_h1_isolated_tiles_job import (
    E563_INPUT,
    JOB,
    MAX_ENV_CHARS,
    WORKER_ENV,
    WORKER_FILE,
    render,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)


WIDTH = 4
DRAWS = 40
TRAIN, VAL = 10, 3
PREFIX = "qslideid"  # absent from pytest paths, so a hit in the aggregate is a leak
MPP = 0.485
TISSUE = (12, 10)  # solid tissue rectangle in lattice cells (x, y)
BLOCK = [(i, j) for i in range(3, 7) for j in range(3, 7)]  # survives the opening
STRAND = [(10, 5), (11, 5)]  # removed by the opening, kept by the singleton rule
SINGLETON = [(0, 0)]  # removed by both rules
LATTICE = BLOCK + STRAND + SINGLETON
FALLBACK_SLIDE = 1  # its bag holds only strand and singleton tiles
NO_TISSUE_SLIDE = TRAIN + 2  # absent from the tissue tiler


# ------------------------------------------------------------------ geometry


def grid(cells):
    return worker.occupancy(np.array(cells, dtype=np.int64))


def test_opening_matches_scipy_and_keeps_only_full_3x3_supports():
    ndimage = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(0)
    for _ in range(20):
        g = np.pad(rng.random((15, 17)) < 0.6, 2)
        expected = ndimage.binary_opening(g, structure=np.ones((3, 3)), border_value=0)
        np.testing.assert_array_equal(worker.opening(g), expected)
    g, low = grid(LATTICE)
    keep = worker.lookup(worker.opening(g), low, np.array(LATTICE))
    np.testing.assert_array_equal(keep, [True] * len(BLOCK) + [False] * 3)


def test_neighbour_counts_match_brute_force():
    rng = np.random.default_rng(1)
    g = np.pad(rng.random((9, 11)) < 0.5, 1)
    counts = worker.neighbour_counts(g)
    for y in range(1, g.shape[0] - 1):
        for x in range(1, g.shape[1] - 1):
            assert counts[y, x] == g[y - 1 : y + 2, x - 1 : x + 2].sum() - g[y, x]


def test_rules_flag_strands_and_singletons_from_the_full_lattice():
    bag = np.array(LATTICE[1:], dtype=np.int64)  # one block tile is not residual90
    keep, lattice, neighbours = worker.slide_rules(np.array(LATTICE), bag)
    assert (~keep[worker.OPENED]).sum() == 3
    assert (~keep[worker.CONNECTED]).sum() == 1
    assert lattice == {worker.OPENED: 3, worker.CONNECTED: 1}
    assert neighbours.sum() == len(bag) and neighbours[0] == 1
    with pytest.raises(ValueError, match="not a CM5 lattice member"):
        worker.slide_rules(np.array(LATTICE), np.array([[1, 1]]))


def test_outer_edge_uses_the_hole_filled_tissue_lattice():
    tissue = np.array([(i, j) for i in range(TISSUE[0]) for j in range(TISSUE[1])])
    tissue = tissue[~((tissue[:, 0] == 8) & (tissue[:, 1] == 5))]  # an enclosed hole
    query = np.array([(0, 0), (10, 5), (11, 5), (8, 4)])
    distance = worker.outer_edge_um(tissue, np.array(LATTICE), query, MPP)
    np.testing.assert_allclose(distance, np.array([1, 2, 1, 4]) * 224 * MPP)


def test_random_controls_are_count_matched_and_seed_locked():
    masks = worker.random_controls("s", worker.OPENED, 30, 4)
    assert len(masks) == worker.CONTROLS and all((~m).sum() == 4 for m in masks)
    again = worker.random_controls("s", worker.OPENED, 30, 4)
    assert all(np.array_equal(a, b) for a, b in zip(masks, again, strict=True))
    other = worker.random_controls("s", worker.CONNECTED, 30, 4)
    assert not all(np.array_equal(a, b) for a, b in zip(masks, other, strict=True))
    assert all(m.all() for m in worker.random_controls("s", worker.OPENED, 30, 0))


# ------------------------------------------------------------------ synthetic study


def slide_name(i):
    return f"{PREFIX}{i:02d}"


def source_id(i, kind):
    return hashlib.sha256(f"{kind}:{i}".encode()).hexdigest()


def origin_of(i):
    return (16, 32) if i == 3 else (0, 0)


def tile_rows(i, cells, kind):
    """Source-grid rows: every lattice cell plus its odd-x half-stride neighbour."""
    ox, oy = origin_of(i)
    rows = []
    for cx, cy in cells:
        for px in (2 * cx, 2 * cx + 1):
            rows.append((source_id(i, kind), ox + 112 * px, oy + 112 * 2 * cy))
    return rows


def write_tiler(directory, slides, rows, gate):
    directory.mkdir()
    ids, xs, ys = zip(*rows, strict=True)
    columns = {"slide_id": list(ids), "x": list(xs), "y": list(ys)}
    if gate:
        columns["cancer_overlap"] = [0.75] * len(rows)
    columns["mammaprint_index"] = [float("nan")] * len(rows)  # never requested
    pq.write_table(pa.table(columns), directory / "tiles.parquet")
    pq.write_table(pa.table(slides), directory / "slides.parquet")


def bag_cells(i):
    return STRAND + SINGLETON if i == FALLBACK_SLIDE else LATTICE[1:]


@pytest.fixture
def study(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    n_dev = TRAIN + VAL
    names = [slide_name(i) for i in range(n_dev + 1)]  # the last one is a test slide
    splits = ["train"] * TRAIN + ["val"] * VAL + ["test"]
    target = np.array(
        [(0.5 if i % 2 == 0 else -0.5) * (1 + 0.1 * i) for i in range(n_dev)]
    )
    roster = ["slide_id,split,record_num,fold"]
    mapping = ["path,split,record_num,mammaprint_index"]
    for i, (name, split) in enumerate(zip(names, splits, strict=True)):
        record = f"2026/{100 + i}"
        if split != "test":
            fold = i // 2 + 1 if split == "train" else 0
            roster.append(f"{name},{split},{record},{fold}")
            mapping.append(f"/wsi/{name}.mrxs,{split},{record},{target[i]}")
        else:
            mapping.append(f"/wsi/{name}.mrxs,test,2027/1,0.9")
    pins = {}
    for key, lines in (("reference_roster", roster), ("data_mapping", mapping)):
        path = tmp_path / f"{key}.csv"
        path.write_text("\n".join(lines) + "\n")
        pins[key] = {"path": str(path), "sha256": file_digest(path)}

    # Tilers and the frozen selection manifest.
    tissue_cells = [(a, b) for a in range(TISSUE[0]) for b in range(TISSUE[1])]
    cm5_rows, tissue_rows, tissue_slides, entries = [], [], [], []
    for i, (name, split) in enumerate(zip(names, splits, strict=True)):
        cm5_rows += tile_rows(i, LATTICE, "cm5")
        if i != NO_TISSUE_SLIDE:
            tissue_rows += tile_rows(i, tissue_cells, "tissue")
            ox, oy = origin_of(i)
            tissue_slides.append(
                {
                    "id": source_id(i, "tissue"),
                    "path": f"/wsi/{name}.mrxs",
                    "stride_x": 112,
                    "stride_y": 112,
                    "grid_origin_x": ox,
                    "grid_origin_y": oy,
                    "mammaprint_index": 0.0,
                }
            )
        entries.append(
            {
                "slide_id": name,
                "split": split,
                "status": "selected",
                "source_slide_id": source_id(i, "cm5"),
                "grid_origin_x": origin_of(i)[0],
                "grid_origin_y": origin_of(i)[1],
                "stride_x": 112,
                "stride_y": 112,
                "tile_extent_x": 224,
                "tile_extent_y": 224,
                "mpp_x": MPP,
                "mpp_y": MPP,
                "source_tile_count": 2 * len(LATTICE),
                "grid_count": len(LATTICE),
                "tile_count": len(LATTICE),
            }
        )
    cm5_dir, tissue_dir = tmp_path / "cm5", tmp_path / "tissue"
    write_tiler(
        cm5_dir,
        pa.table({"id": [e["source_slide_id"] for e in entries]}).to_pydict(),
        cm5_rows,
        True,
    )
    write_tiler(
        tissue_dir, pa.Table.from_pylist(tissue_slides).to_pydict(), tissue_rows, False
    )
    selection = tmp_path / "selection"
    selection.mkdir()
    manifest = {
        "level": 1,
        "cap": 3000,
        "seed": 42,
        "tiling_source": str(cm5_dir),
        "grid": {"phase": [0, 0]},
        "slides": entries,
    }
    manifest["digest"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    (selection / "manifest.json").write_text(json.dumps(manifest))

    # Residual90 bags (stored rows shuffled) and the saved E563 directory.
    features, counts, digests = (
        [],
        [],
        {"train": hashlib.sha256(), "val": hashlib.sha256()},
    )
    tiles = {"train": 0, "val": 0}
    for i in range(n_dev):
        split, name = splits[i], names[i]
        cells = np.array(bag_cells(i), dtype=np.int64)
        xy = cells * 224 + np.array(origin_of(i))
        vectors = rng.normal(size=(len(xy), WIDTH)) + target[i]
        isolated = np.array([tuple(c) in STRAND + SINGLETON for c in cells])
        vectors[isolated, 1] += 3 * rng.normal(size=isolated.sum())
        order = rng.permutation(len(xy))
        (tmp_path / "bags" / split).mkdir(parents=True, exist_ok=True)
        path = tmp_path / "bags" / split / f"{name}.parquet"
        pq.write_table(
            pa.table(
                {
                    "x": xy[order, 0],
                    "y": xy[order, 1],
                    "embedding": pa.array(
                        vectors[order].astype(np.float32).tolist(),
                        pa.list_(pa.float32()),
                    ),
                }
            ),
            path,
            row_group_size=7,
        )
        _, mean = e563.bag_mean(path, WIDTH)
        features.append(mean)
        counts.append(len(xy))
        ordered = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
        digests[split].update(np.asarray((len(xy),), dtype="<i8").tobytes())
        digests[split].update(ordered.astype("<i8").tobytes())
        tiles[split] += len(xy)

    monkeypatch.setattr(worker, "SPLIT_COUNTS", {"train": TRAIN, "val": VAL})
    monkeypatch.setattr(worker, "WIDTH", WIDTH)
    monkeypatch.setattr(worker, "DRAWS", DRAWS)
    # One of ten training slides falls back by design; the real gate is 5%.
    monkeypatch.setattr(worker, "MAX_FALLBACK_FRACTION", 0.2)
    monkeypatch.setattr(worker, "ROSTER_SHA256", pins["reference_roster"]["sha256"])
    monkeypatch.setattr(worker, "MAPPING_SHA256", pins["data_mapping"]["sha256"])
    monkeypatch.setattr(
        worker, "SELECTION_SHA256", file_digest(selection / "manifest.json")
    )
    monkeypatch.setattr(worker, "SELECTION_DIGEST", manifest["digest"])
    monkeypatch.setattr(worker, "refuse_unpublished", lambda arms: None)

    ids = np.array(names[:n_dev])
    features = np.array(features, dtype=np.float32)
    train, val = np.arange(TRAIN), np.arange(TRAIN, n_dev)
    families = np.array([f"2026/{100 + i}" for i in range(n_dev)])
    folds = np.array([i // 2 + 1 if i < TRAIN else 0 for i in range(n_dev)])
    scores = e563.score_cohorts(features, target, families, folds, train, val)
    e563_dir = tmp_path / "e563"
    e563_dir.mkdir()
    np.savez_compressed(
        e563_dir / worker.POOLED,
        slide_ids=ids,
        counts=np.array(counts),
        features=features,
    )
    np.savez_compressed(
        e563_dir / worker.ARTIFACTS[1],
        train_ids=ids[train],
        val_ids=ids[val],
        **{f"{worker.ARM}__{c}": s for c, s in scores.items()},
    )
    witnesses, cohorts = {}, {}
    for cohort, rows in zip(e563.COHORTS, (train, val), strict=True):
        metrics = e563.arm_metrics(target[rows], scores[cohort])
        draws = stratified_record_draws(
            target[rows] >= 0, families[rows], DRAWS, e563.SEED
        )
        witnesses[cohort] = {
            "auroc": metrics["auroc"],
            "index_mae": metrics["index_mae"],
            "bootstrap_draw_sha256": e563.draw_digest(draws),
        }
        cohorts[cohort] = {
            "arm_metrics": {worker.ARM: metrics},
            "bootstrap_draw_sha256": witnesses[cohort]["bootstrap_draw_sha256"],
        }
    head = "e" * 64
    write_json(
        e563_dir / worker.ARTIFACTS[2],
        {"experiment": "E563", "head_sha256": head, "cohorts": cohorts},
    )
    write_json(
        e563_dir / worker.MANIFEST,
        {
            "experiment": "E563",
            "head_sha256": head,
            "roster_sha256": pins["reference_roster"]["sha256"],
            "mapping_sha256": pins["data_mapping"]["sha256"],
            "artifacts": {n: file_digest(e563_dir / n) for n in worker.ARTIFACTS},
        },
    )
    roster_rows = worker.load_reference_roster(pins)
    uris = {split: str(tmp_path / "bags" / split) for split in ("train", "val")}
    _, inventory = worker.open_archives({"uris": uris}, roster_rows)
    config = pins | {
        "e563": {
            "directory": str(e563_dir),
            "manifest_sha256": file_digest(e563_dir / worker.MANIFEST),
            "head_sha256": head,
        },
        "witnesses": witnesses,
        "archive": {"uris": uris, "inventory": inventory},
        "coordinates": {
            s: {"tiles": tiles[s], "sha256": digests[s].hexdigest()} for s in tiles
        },
        "selection": {
            "uri": str(selection),
            "tiler": str(cm5_dir),
            "tissue_tiler": str(tissue_dir),
        },
    }
    (tmp_path / "scratch").mkdir()
    return SimpleNamespace(
        root=tmp_path,
        config=config,
        scores=scores,
        target=target,
        families=families,
        folds=folds,
        train=train,
        val=val,
        features=features,
        cm5_dir=cm5_dir,
    )


def run(study):
    return worker.run(study.config, study.root / "out", study.root / "scratch")


# ------------------------------------------------------------------ end to end


def test_run_replays_e563_and_reports_removal_without_slide_ids(study):
    aggregate = run(study)
    assert aggregate["status"] == "scored"
    assert aggregate["test_inputs"] == []
    assert aggregate["full_bag_repool_max_abs_difference"] == 0.0
    for replay in aggregate["e563_replay"].values():
        assert replay["metric_max_abs_diff"] <= worker.TOL
        assert replay["score_max_abs_diff"] <= worker.TOL
    # The test slide's tiler rows are dropped and only counted.
    assert aggregate["cm5_tiler"]["other_slide_rows_dropped"] == 2 * len(LATTICE)
    assert aggregate["cm5_tiler"]["development_lattice_cells"] == (TRAIN + VAL) * len(
        LATTICE
    )
    assert aggregate["tissue_tiler"]["development_slides"] == TRAIN + VAL - 1

    calibration = aggregate["calibration"]
    assert calibration["labels_read"] is False and not calibration["calibration_stop"]
    train = calibration["coverage"]["train"]
    bag = len(LATTICE) - 1
    assert train["residual90_tiles"] == (TRAIN - 1) * bag + 3
    opened, connected = train[worker.OPENED], train[worker.CONNECTED]
    # Nine regular slides lose strand and singleton; the fallback slide keeps all.
    assert opened["removed_tiles"] == (TRAIN - 1) * 3
    assert opened["fallback_slides"] == 1
    assert connected["removed_tiles"] == TRAIN
    assert connected["fallback_slides"] == 0
    assert opened["lattice_removed_fraction"] == pytest.approx(3 / len(LATTICE))
    # Edge tiles: the corner singleton and the outer strand tile.
    assert train["edge200_tiles"] == 2 * TRAIN
    assert opened["removed_edge200_tiles"] == 2 * (TRAIN - 1)
    assert connected["removed_edge200_tiles"] == TRAIN
    assert train["cm5_cells_outside_tissue_lattice"] == 0
    validation = calibration["coverage"]["val"]
    assert validation["edge_available_slides"] == VAL - 1

    primary = aggregate["cohorts"]["grouped_oof_1428"]
    for rule in worker.RULES:
        assert np.isfinite(primary[f"{rule}_minus_full"]["delta_auroc_ci"]).all()
        assert len(primary[f"random_{rule}_controls"]["strong_high_risk_misses"]) == 10
        assert set(aggregate["go_rule"][rule]["checks"]) == {
            "delta_auroc_at_least_0.005",
            "delta_auroc_ci_above_0",
            "index_mae_ci_upper_not_above_0",
            "beats_random_ci_above_0",
        }
    assert primary["arm_metrics"]["full"]["auroc"] == pytest.approx(
        study.config["witnesses"]["grouped_oof_1428"]["auroc"], abs=1e-12
    )
    text = json.dumps(aggregate, allow_nan=False)
    assert PREFIX not in text
    out = study.root / "out"
    assert json.loads((out / "aggregate.json").read_text())["status"] == "scored"
    with np.load(out / "predictions.private.npz") as data:
        np.testing.assert_array_equal(
            data["full__grouped_oof_1428"], study.scores["grouped_oof_1428"]
        )
    with np.load(out / "selection.private.npz") as data:
        assert data["opened__fallback"].tolist() == [
            int(i == FALLBACK_SLIDE) for i in range(TRAIN + VAL)
        ]


def test_arms_change_only_the_slides_they_remove_tiles_from(study, monkeypatch):
    captured = {}
    original = worker.pool_bags

    def spy(*args):
        result = original(*args)
        captured["features"], captured["unchanged"] = result[0], result[1]
        return result

    monkeypatch.setattr(worker, "pool_bags", spy)
    run(study)
    features, unchanged = captured["features"], captured["unchanged"]
    np.testing.assert_array_equal(features[0], study.features)
    opened = worker.ARMS.index(worker.OPENED)
    assert unchanged[opened].tolist() == [
        i == FALLBACK_SLIDE for i in range(TRAIN + VAL)
    ]
    np.testing.assert_array_equal(
        features[opened, FALLBACK_SLIDE], study.features[FALLBACK_SLIDE]
    )
    assert not np.allclose(features[opened, 0], study.features[0])


def test_calibration_stop_never_reads_labels(study, monkeypatch):
    monkeypatch.setattr(worker, "MAX_REMOVED_FRACTION", 0.01)
    study.config["data_mapping"]["path"] = str(study.root / "missing.csv")
    aggregate = run(study)
    assert aggregate["status"] == "calibration_stop"
    assert "cohorts" not in aggregate and "e563_replay" not in aggregate
    assert not (study.root / "out" / "predictions.private.npz").exists()


def test_a_tiler_missing_a_recorded_cm5_tile_is_refused(study):
    path = study.cm5_dir / "tiles.parquet"
    table = pq.read_table(path)
    pq.write_table(table.slice(1), path)
    with pytest.raises(ValueError, match="every recorded CM5 tile"):
        run(study)


def test_a_tiler_tile_below_the_cm5_gate_is_refused(study):
    path = study.cm5_dir / "tiles.parquet"
    table = pq.read_table(path)
    values = table["cancer_overlap"].to_numpy().copy()
    values[0] = 0.5
    pq.write_table(table.set_column(3, "cancer_overlap", pa.array(values)), path)
    with pytest.raises(ValueError, match="CM5 gate"):
        run(study)


def test_label_columns_are_never_requested_from_a_tiler(study):
    with pytest.raises(ValueError, match="label column"):
        next(
            worker.read_batches(
                study.cm5_dir / "tiles.parquet", ["slide_id", "mammaprint_index"]
            )
        )


def test_changed_selection_manifest_is_refused(study, monkeypatch):
    monkeypatch.setattr(worker, "SELECTION_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="selection manifest"):
        run(study)


def test_coordinate_witness_mismatch_is_refused(study):
    study.config["coordinates"]["val"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pinned witness"):
        run(study)


def test_e563_custody_refuses_tampered_artifacts_and_witnesses(study):
    path = Path(study.config["e563"]["directory"]) / worker.ARTIFACTS[1]
    original = path.read_bytes()
    path.write_bytes(original + b"x")
    with pytest.raises(ValueError, match="digest mismatch"):
        run(study)
    path.write_bytes(original)
    study.config["witnesses"]["validation_304"]["auroc"] += 1e-6
    with pytest.raises(ValueError, match="validation_304 witness"):
        run(study)


def test_replay_gate_rejects_a_witness_off_by_more_than_the_tolerance(study):
    with np.load(Path(study.config["e563"]["directory"]) / worker.ARTIFACTS[1]) as data:
        predictions = dict(data)
    witnesses = json.loads(json.dumps(study.config["witnesses"]))
    args = (
        study.features,
        study.target,
        study.families,
        study.folds,
        study.train,
        study.val,
    )
    worker.replay(*args, predictions, witnesses)
    witnesses["grouped_oof_1428"]["index_mae"] += 1e-9
    with pytest.raises(ValueError, match="grouped_oof_1428 replay failed"):
        worker.replay(*args, predictions, witnesses)


def test_go_rule_needs_gain_ci_mae_bound_and_random_control():
    good = {
        "opened_minus_full": {
            "delta_auroc": 0.006,
            "delta_auroc_ci": [0.001, 0.01],
            "delta_index_mae_ci": [-0.002, 0.0],
            "delta_strong_high_risk_misses": 1,
        },
        "opened_minus_random_mean": {"delta_auroc_ci": [0.0005, 0.01]},
    }
    result = worker.go_decision(good, "opened")
    assert result["go"] and result["strong_high_risk_net_increase_flag"]
    for key, field, value in (
        ("opened_minus_full", "delta_auroc", 0.0049),
        ("opened_minus_full", "delta_auroc_ci", [0.0, 0.01]),
        ("opened_minus_full", "delta_index_mae_ci", [-0.002, 0.0001]),
        ("opened_minus_random_mean", "delta_auroc_ci", [-0.001, 0.01]),
    ):
        changed = json.loads(json.dumps(good))
        changed[key][field] = value
        assert not worker.go_decision(changed, "opened")["go"], field


# ------------------------------------------------------------------ manifest


def walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def test_offline_manifest_is_reproducible_and_follows_the_cluster_rules():
    file = ROOT / "outputs/experiment-overview/evidence/e597-h1-isolated-tiles.job.json"
    job = render()
    assert file.read_text() == json.dumps(job, indent=2) + "\n"
    assert job["metadata"]["name"] == JOB and len(JOB) <= 63
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    keys = {key for key, _ in walk(job)}
    assert not keys & {"activeDeadlineSeconds", "ephemeral-storage", "sizeLimit"}
    assert not any("gpu" in key.lower() for key in keys)
    assert job["spec"]["backoffLimit"] == 0
    pod = job["spec"]["template"]["spec"]
    assert pod["volumes"][1] == {"name": "scratch", "emptyDir": {}}
    container = pod["containers"][0]
    assert container["resources"] == {
        "requests": {"cpu": "4", "memory": "16Gi"},
        "limits": {"cpu": "4", "memory": "16Gi"},
    }
    mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
    e563_root = "mammaprint/magnification-mask-screen/mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210/"
    for name in (worker.MANIFEST, *worker.ARTIFACTS):
        assert mounts[f"{E563_INPUT}/{name}"] == {
            "name": "results",
            "mountPath": f"{E563_INPUT}/{name}",
            "subPath": e563_root + name,
            "readOnly": True,
        }
    assert mounts["/fit-input/roster.csv"]["readOnly"]
    assert mounts["/fit-output"]["subPath"] == "mammaprint/magnification-mask-screen"
    env = {item["name"]: item["value"] for item in container["env"]}
    assert (
        len(env[PAYLOAD_ENV]) <= MAX_ENV_CHARS and len(env[WORKER_ENV]) <= MAX_ENV_CHARS
    )
    files = json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))
    config = json.loads(files[CONFIG_NAME])
    assert "scripts/ml/run_e563_h1_residual90_ridge.py" in files
    assert config["selection"]["tiler"].endswith(
        "7651a68400f6484db36d3626b1d64e83/artifacts/mou_1_224_cancer_mask"
    )
    assert config["coordinates"]["train"]["tiles"] == 4_132_220
    assert config["witnesses"]["grouped_oof_1428"]["auroc"] == 0.8579017264276227
    blob = base64.b64decode(env[WORKER_ENV])
    assert gzip.decompress(blob) == (ROOT / WORKER_FILE).read_bytes()
    annotations = job["metadata"]["annotations"]
    assert (
        annotations["mammaprint.rationai.org/worker-payload-sha256"]
        == hashlib.sha256(blob).hexdigest()
    )


def test_worker_decode_step_writes_the_exact_source(tmp_path):
    container = render()["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item["value"] for item in container["env"]}
    bootstrap = container["args"][0]
    # The decode step is the first line of the protected script after 'exec /bin/bash -c'.
    protected = bootstrap.split("exec /bin/bash -c ", 1)[1]
    script = shlex.split(protected)[0].replace("/fit-output/", f"{tmp_path}/")
    (tmp_path / "scripts/ml").mkdir(parents=True)
    result = subprocess.run(
        ["bash", "-c", script, JOB, "true"],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], WORKER_ENV: env[WORKER_ENV]},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / WORKER_FILE).read_bytes() == (ROOT / WORKER_FILE).read_bytes()
