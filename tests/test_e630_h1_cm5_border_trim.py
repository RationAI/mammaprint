"""Synthetic tests for the E630 CM5 border-trimming worker and its offline Job."""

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
from scripts.ml import run_e597_h1_isolated_tiles as e597
from scripts.ml import run_e630_h1_cm5_border_trim as worker
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.render_e630_h1_cm5_border_trim_job import (
    E563_INPUT,
    E597_AGGREGATE,
    JOB,
    MAX_ENV_CHARS,
    WORKER_ENV,
    WORKER_FILES,
    e597_witness,
    render,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)


WIDTH = 4
DRAWS = 40
TRAIN, VAL = 20, 4
PREFIX = "qslideid"  # absent from pytest paths, so a hit in the aggregate is a leak
MPP = 0.485
TISSUE = (21, 12)  # solid tissue rectangle in lattice cells (x, y)
BLOCK = [(i, j) for i in range(3, 9) for j in range(3, 9)]  # 6x6
BAR = [(i, j) for i in range(11, 14) for j in range(3, 9)]  # 3 wide, 6 tall
STRAND = [(17, 5), (18, 5)]
SINGLETON = [(0, 0)]
LATTICE = BLOCK + BAR + STRAND + SINGLETON
FALLBACK_SLIDE = 1  # its bag holds only strand and singleton tiles
NO_TISSUE_SLIDE = TRAIN + 2  # absent from the tissue tiler


# ------------------------------------------------------------------ geometry


def scipy_rules(g):
    ndimage = pytest.importorskip("scipy.ndimage")
    square = np.ones((3, 3), dtype=bool)
    ring = square.copy()
    ring[1, 1] = False
    counts = ndimage.convolve(g.astype(int), ring.astype(int), mode="constant")
    keep = {
        worker.OPEN3: ndimage.binary_opening(g, structure=square, border_value=0),
        worker.OPEN5: ndimage.binary_opening(
            g, structure=np.ones((5, 5)), border_value=0
        ),
        worker.ERODE2: ndimage.binary_erosion(
            g, structure=square, iterations=2, border_value=0
        ),
    }
    keep |= {name: g & (counts >= k) for k, name in worker.NEIGHBOURS.items()}
    return keep


def test_every_rule_matches_scipy_and_eight_neighbours_is_one_erosion():
    ndimage = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(0)
    for _ in range(20):
        g = np.pad(rng.random((15, 17)) < 0.7, 3)
        keep, _ = worker.rule_grids(g)
        expected = scipy_rules(g)
        assert set(keep) == set(worker.RULES)
        for rule in worker.RULES:
            np.testing.assert_array_equal(keep[rule], expected[rule], err_msg=rule)
        np.testing.assert_array_equal(
            keep[worker.NEIGHBOURS[8]],
            ndimage.binary_erosion(g, structure=np.ones((3, 3)), border_value=0),
        )
        np.testing.assert_array_equal(keep[worker.OPEN3], e597.opening(g))


def test_rules_on_the_fixture_lattice_trim_borders_by_depth():
    grid, low = worker.occupancy(np.array(LATTICE))
    keep, _ = worker.rule_grids(grid)
    removed = {
        r: int(len(LATTICE) - worker.lookup(keep[r], low, np.array(LATTICE)).sum())
        for r in worker.RULES
    }
    # Strand and singleton go under every rule; the 3-wide bar survives only 3x3.
    assert removed[worker.OPEN3] == 3
    assert removed[worker.NEIGHBOURS[3]] == 3
    assert removed[worker.NEIGHBOURS[5]] == 3 + 4 + 4  # plus block and bar corners
    assert removed[worker.OPEN5] == 3 + len(BAR)
    assert removed[worker.NEIGHBOURS[8]] == len(LATTICE) - 16 - 4
    assert removed[worker.ERODE2] == len(LATTICE) - 4


def test_random_controls_are_count_matched_and_seed_locked():
    masks = worker.random_controls("s", worker.OPEN5, 30, 4)
    assert len(masks) == worker.CONTROLS and all((~m).sum() == 4 for m in masks)
    again = worker.random_controls("s", worker.OPEN5, 30, 4)
    assert all(np.array_equal(a, b) for a, b in zip(masks, again, strict=True))
    other = worker.random_controls("s", worker.OPEN3, 30, 4)
    assert not all(np.array_equal(a, b) for a, b in zip(masks, other, strict=True))
    e597_masks = e597.random_controls("s", e597.OPENED, 30, 4)
    assert not all(np.array_equal(a, b) for a, b in zip(masks, e597_masks, strict=True))


# ------------------------------------------------------------------ selection units


def test_select_rule_breaks_ties_within_0_001_towards_the_milder_rule():
    order = ["none", "a", "b", "c"]
    assert (
        worker.select_rule({"none": 0.80, "a": 0.81, "b": 0.8105, "c": 0.82}, order)
        == "c"
    )
    assert (
        worker.select_rule({"none": 0.80, "a": 0.8191, "b": 0.8195, "c": 0.82}, order)
        == "a"
    )
    assert (
        worker.select_rule({"none": 0.8195, "a": 0.81, "b": 0.82, "c": 0.0}, order)
        == "none"
    )


def test_rule_gate_drops_by_removal_and_fallback_and_orders_by_removal():
    train = {
        rule: {"removed_fraction": f, "fallback_fraction": b}
        for rule, f, b in zip(
            worker.RULES,
            (0.09, 0.02, 0.07, 0.18, 0.28, 0.51, 0.3),
            (0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.06),
            strict=True,
        )
    }
    order, dropped = worker.rule_gate(train)
    assert dropped == {
        worker.OPEN5: ["removed_fraction"],
        worker.ERODE2: ["fallback_fraction"],
    }
    assert order == [
        worker.NONE,
        worker.NEIGHBOURS[3],
        worker.NEIGHBOURS[5],
        worker.OPEN3,
        worker.NEIGHBOURS[7],
        worker.NEIGHBOURS[8],
    ]


def test_inner_folds_are_family_grouped_stratified_and_deterministic():
    rng = np.random.default_rng(3)
    n = 60
    families = np.array([f"f{i // 2}" for i in range(n)])  # pairs share a family
    target = np.repeat(rng.choice([-0.4, 0.4], size=n // 2), 2)
    rows = np.arange(5, n)
    splits = worker.inner_folds(rows, families, target, "fold_1")
    held = np.concatenate([h for _, h in splits])
    assert len(splits) == 5 and np.array_equal(np.sort(held), rows)
    for fit, h in splits:
        assert not set(families[fit]) & set(families[h])
        assert np.array_equal(np.sort(np.concatenate((fit, h))), rows)
    positives = [int((target[h] >= 0).sum()) for _, h in splits]
    assert max(positives) - min(positives) <= 2
    again = worker.inner_folds(rows, families, target, "fold_1")
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(splits, again, strict=True))
    other = worker.inner_folds(rows, families, target, "fold_2")
    assert not all(
        np.array_equal(a[1], b[1]) for a, b in zip(splits, other, strict=True)
    )


def test_holm_and_bootstrap_p():
    adjusted = worker.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    assert worker.holm({"a": 0.6, "b": 0.5}) == {"a": 1.0, "b": 1.0}
    assert worker.bootstrap_p(np.zeros(99)) == 1.0
    assert worker.bootstrap_p(np.ones(99)) == pytest.approx(2 / 100)
    assert worker.bootstrap_p(np.r_[-np.ones(9), np.ones(90)]) == pytest.approx(0.2)


def test_cohort_scores_equal_the_e563_scorer():
    rng = np.random.default_rng(5)
    n = 30
    x = rng.normal(size=(n, 6)).astype(np.float32)
    target = rng.normal(size=n) * 0.4
    target[:2] = [-0.3, 0.3]
    families = np.array([f"r{i}" for i in range(n)])
    folds = np.array([i % 5 + 1 if i < 24 else 0 for i in range(n)])
    train, val = np.arange(24), np.arange(24, n)
    want = e563.score_cohorts(x, target, families, folds, train, val)
    got = worker.cohort_scores(worker.gram_of(x), target, families, folds, train, val)
    for cohort in e563.COHORTS:
        np.testing.assert_array_equal(got[cohort], want[cohort])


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


def patch_pins(monkeypatch, pins, selection_sha, selection_digest):
    for module in (e597, worker):
        monkeypatch.setattr(module, "SPLIT_COUNTS", {"train": TRAIN, "val": VAL})
        monkeypatch.setattr(module, "WIDTH", WIDTH)
        monkeypatch.setattr(module, "DRAWS", DRAWS)
        monkeypatch.setattr(module, "ROSTER_SHA256", pins["reference_roster"]["sha256"])
        monkeypatch.setattr(module, "MAPPING_SHA256", pins["data_mapping"]["sha256"])
        monkeypatch.setattr(module, "refuse_unpublished", lambda arms: None)
    monkeypatch.setattr(e597, "SELECTION_SHA256", selection_sha)
    monkeypatch.setattr(e597, "SELECTION_DIGEST", selection_digest)


@pytest.fixture
def study(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    n_dev = TRAIN + VAL
    names = [slide_name(i) for i in range(n_dev + 1)]  # the last one is a test slide
    splits = ["train"] * TRAIN + ["val"] * VAL + ["test"]
    target = np.array(
        [(0.5 if i % 2 == 0 else -0.5) * (1 + 0.05 * i) for i in range(n_dev)]
    )
    folds = np.array([i // 4 + 1 if i < TRAIN else 0 for i in range(n_dev)])
    roster = ["slide_id,split,record_num,fold"]
    mapping = ["path,split,record_num,mammaprint_index"]
    for i, (name, split) in enumerate(zip(names, splits, strict=True)):
        record = f"2026/{100 + i}"
        if split != "test":
            roster.append(f"{name},{split},{record},{folds[i]}")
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

    # Residual90 bags (stored rows shuffled). The thin bar carries a slide-level
    # nuisance shift, so only rules that trim it (the 5x5 opening) clean the mean.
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
        bar = np.array([tuple(c) in BAR for c in cells])
        vectors[bar] += 6 * rng.normal(size=WIDTH)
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

    patch_pins(
        monkeypatch, pins, file_digest(selection / "manifest.json"), manifest["digest"]
    )

    ids = np.array(names[:n_dev])
    features = np.array(features, dtype=np.float32)
    train, val = np.arange(TRAIN), np.arange(TRAIN, n_dev)
    families = np.array([f"2026/{100 + i}" for i in range(n_dev)])
    scores = e563.score_cohorts(features, target, families, folds, train, val)
    e563_dir = tmp_path / "e563"
    e563_dir.mkdir()
    np.savez_compressed(
        e563_dir / e597.POOLED,
        slide_ids=ids,
        counts=np.array(counts),
        features=features,
    )
    np.savez_compressed(
        e563_dir / e597.ARTIFACTS[1],
        train_ids=ids[train],
        val_ids=ids[val],
        **{f"{e597.ARM}__{c}": s for c, s in scores.items()},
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
            "arm_metrics": {e597.ARM: metrics},
            "bootstrap_draw_sha256": witnesses[cohort]["bootstrap_draw_sha256"],
        }
    head = "e" * 64
    write_json(
        e563_dir / e597.ARTIFACTS[2],
        {"experiment": "E563", "head_sha256": head, "cohorts": cohorts},
    )
    write_json(
        e563_dir / e597.MANIFEST,
        {
            "experiment": "E563",
            "head_sha256": head,
            "roster_sha256": pins["reference_roster"]["sha256"],
            "mapping_sha256": pins["data_mapping"]["sha256"],
            "artifacts": {n: file_digest(e563_dir / n) for n in e597.ARTIFACTS},
        },
    )
    roster_rows = worker.load_reference_roster(pins)
    uris = {split: str(tmp_path / "bags" / split) for split in ("train", "val")}
    _, inventory = worker.open_archives({"uris": uris}, roster_rows)
    config = pins | {
        "e563": {
            "directory": str(e563_dir),
            "manifest_sha256": file_digest(e563_dir / e597.MANIFEST),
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
    # The E597 worker itself supplies the witness the E630 worker must reproduce.
    reference = e597.run(config, tmp_path / "e597", tmp_path / "scratch")
    config["e597"] = e597_witness(reference)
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
        e597=reference,
    )


def run(study):
    return worker.run(study.config, study.root / "out", study.root / "scratch")


def bag_removal(rule):
    """Expected per-slide removal of a rule on a regular bag, from scipy."""
    grid, low = worker.occupancy(np.array(LATTICE))
    keep = scipy_rules(grid)[rule]
    return int((~worker.lookup(keep, low, np.array(LATTICE[1:]))).sum())


# ------------------------------------------------------------------ end to end


def test_run_reproduces_e563_and_e597_and_selects_inside_the_folds(study):
    aggregate = run(study)
    assert aggregate["status"] == "scored"
    assert aggregate["test_inputs"] == []
    assert aggregate["full_bag_repool_max_abs_difference"] == 0.0
    for replay in aggregate["e563_replay"].values():
        assert replay["metric_max_abs_diff"] <= worker.TOL
        assert replay["score_max_abs_diff"] <= worker.TOL
    assert max(aggregate["e597_opening_metric_max_abs_diff"].values()) <= worker.TOL

    # Label-blind gate: rules removing more than half of the training tiles drop.
    calibration = aggregate["calibration"]
    assert calibration["labels_read"] is False and not calibration["calibration_stop"]
    train = calibration["coverage"]["train"]
    bag = len(LATTICE) - 1
    regular = (TRAIN - 1) * bag
    assert train["residual90_tiles"] == regular + 3
    expected_dropped = set()
    for rule in worker.RULES:
        removed = (TRAIN - 1) * bag_removal(rule)
        assert train[rule]["removed_tiles"] == removed, rule
        assert train[rule]["fallback_slides"] == 1, rule  # the strand-only slide
        if removed / (regular + 3) > worker.MAX_REMOVED_FRACTION:
            expected_dropped.add(rule)
    assert set(calibration["dropped_rules"]) == expected_dropped
    assert expected_dropped == {
        worker.NEIGHBOURS[7],
        worker.NEIGHBOURS[8],
        worker.ERODE2,
    }
    order = calibration["candidate_order_mildest_first"]
    assert (
        order[0] == worker.NONE
        and set(order)
        == {
            worker.NONE,
            *worker.RULES,
        }
        - expected_dropped
    )
    fractions = [0.0] + [train[r]["removed_fraction"] for r in order[1:]]
    assert fractions == sorted(fractions)

    # Nested selection: five outer folds and the validation fit set.
    ledger = aggregate["inner_selection"]
    assert [row["scope"] for row in ledger] == [
        *(f"fold_{k}" for k in range(1, 6)),
        "validation",
    ]
    assert all(set(row["inner_auroc"]) == set(order) for row in ledger)
    assert ledger[-1]["fit_slides"] == TRAIN and ledger[-1]["assessed_slides"] == VAL
    counts = aggregate["rule_choice_counts"]
    # The bar nuisance makes the 5x5 opening win; fold 1 is a tie at AUROC 1,
    # which goes to the mildest rule.
    assert counts["outer_folds"][worker.OPEN5] == 4
    assert counts["outer_folds"][worker.NONE] == 1
    assert counts["validation"] == worker.OPEN5
    assert ledger[0]["chosen"] == worker.NONE
    assert ledger[0]["inner_auroc"][worker.OPEN5] == ledger[0]["inner_auroc"]["none"]
    with np.load(study.root / "out" / "predictions.private.npz") as data:
        local = study.folds[study.train]
        for row in ledger[:-1]:
            fold = int(row["scope"].split("_")[1])
            rows = local == fold
            np.testing.assert_array_equal(
                data["nested__grouped_oof_1428"][rows],
                data[f"{row['chosen']}__grouped_oof_1428"][rows],
            )
            # Random controls: unchanged where none is chosen, different otherwise.
            random = data["nested_random_1__grouped_oof_1428"][rows]
            same = np.array_equal(random, data["none__grouped_oof_1428"][rows])
            assert same == (row["chosen"] == worker.NONE)
        np.testing.assert_array_equal(
            data["nested__validation_304"],
            data[f"{ledger[-1]['chosen']}__validation_304"],
        )
        np.testing.assert_array_equal(
            data["none__grouped_oof_1428"], study.scores["grouped_oof_1428"]
        )
        assert sum(k.startswith("nested_random_") for k in data.files) == 20

    primary = aggregate["cohorts"]["grouped_oof_1428"]
    assert set(primary["arm_metrics"]) == {*order, "nested"}
    assert len(primary["nested_random_controls"]["strong_high_risk_misses"]) == 10
    for label, base in (("e563", worker.NONE), (worker.OPEN3, worker.OPEN3)):
        rows = primary[f"fixed_minus_{label}"]
        assert set(rows) == set(order) - {base}
        for row in rows.values():
            for metric in ("delta_auroc", "delta_index_mae"):
                assert 0 < row[f"{metric}_p"] <= row[f"{metric}_p_holm"] <= 1
    assert set(aggregate["go_rule"]["checks"]) == {
        "delta_auroc_at_least_0.005",
        "delta_auroc_ci_above_0",
        "index_mae_ci_upper_not_above_0",
        "beats_random_ci_above_0",
    }
    # The fixed 3x3 opening is the E597 opened arm.
    assert primary["arm_metrics"][worker.OPEN3]["auroc"] == pytest.approx(
        study.e597["cohorts"]["grouped_oof_1428"]["arm_metrics"]["opened"]["auroc"],
        abs=1e-12,
    )
    text = json.dumps(aggregate, allow_nan=False)
    assert PREFIX not in text
    with np.load(study.root / "out" / "selection.private.npz") as data:
        assert data[f"{worker.OPEN5}__fallback"].tolist() == [
            int(i == FALLBACK_SLIDE) for i in range(TRAIN + VAL)
        ]


def test_random_arms_match_the_rule_sizes_slide_by_slide(study, monkeypatch):
    captured = {}
    original = worker.pool_slide

    def spy(*args):
        result = original(*args)
        captured.setdefault("rows", []).append(result)
        return result

    monkeypatch.setattr(worker, "pool_slide", spy)
    run(study)
    for _, unchanged, stats, masks in captured["rows"]:
        assert unchanged[0]
        for r, rule in enumerate(worker.RULES):
            removed = stats[rule]["removed"]
            assert (~masks[r]).sum() == removed
            controls = masks[
                len(worker.RULES) + r * 10 : len(worker.RULES) + (r + 1) * 10
            ]
            assert all((~m).sum() == removed for m in controls)
            assert unchanged[1 + r] == (removed == 0)


def test_calibration_stop_never_reads_labels(study, monkeypatch):
    monkeypatch.setattr(worker, "MAX_REMOVED_FRACTION", 0.0)
    study.config["data_mapping"]["path"] = str(study.root / "missing.csv")
    aggregate = run(study)
    assert aggregate["status"] == "calibration_stop"
    assert set(aggregate["calibration"]["dropped_rules"]) == set(worker.RULES)
    assert "cohorts" not in aggregate and "e563_replay" not in aggregate
    assert not (study.root / "out" / "predictions.private.npz").exists()


def test_e597_removal_counts_and_tiler_receipts_are_enforced(study):
    study.config["e597"]["coverage"]["train"]["opened"]["removed_tiles"] += 1
    with pytest.raises(ValueError, match="train removal counts differ from E597"):
        run(study)
    study.config["e597"]["coverage"]["train"]["opened"]["removed_tiles"] -= 1
    study.config["e597"]["coverage"]["val"]["bag_tiles_by_cm5_neighbour_count"][1] += 1
    with pytest.raises(ValueError, match="val removal counts differ from E597"):
        run(study)
    study.config["e597"]["coverage"]["val"]["bag_tiles_by_cm5_neighbour_count"][1] -= 1
    study.config["e597"]["tilers"]["tissue_tiler"]["tiles"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="tissue_tiler files differ"):
        run(study)


def test_e597_opening_metrics_must_reproduce_after_labels(study):
    study.config["e597"]["opened_metrics"]["validation_304"]["auroc"] += 1e-6
    with pytest.raises(ValueError, match="3x3-opening replay failed"):
        run(study)


def test_e563_custody_refuses_tampered_artifacts(study):
    path = Path(study.config["e563"]["directory"]) / e597.ARTIFACTS[1]
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="digest mismatch"):
        run(study)


def test_coordinate_witness_mismatch_is_refused(study):
    study.config["coordinates"]["val"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pinned witness"):
        run(study)


def test_go_rule_needs_gain_ci_mae_bound_and_random_control():
    good = {
        "nested_minus_e563": {
            "delta_auroc": 0.006,
            "delta_auroc_ci": [0.001, 0.01],
            "delta_index_mae_ci": [-0.002, 0.0],
            "delta_strong_high_risk_misses": 1,
        },
        "nested_minus_random_mean": {"delta_auroc_ci": [0.0005, 0.01]},
    }
    result = worker.go_decision(good)
    assert result["go"] and result["strong_high_risk_net_increase_flag"]
    for key, field, value in (
        ("nested_minus_e563", "delta_auroc", 0.0049),
        ("nested_minus_e563", "delta_auroc_ci", [0.0, 0.01]),
        ("nested_minus_e563", "delta_index_mae_ci", [-0.002, 0.0001]),
        ("nested_minus_random_mean", "delta_auroc_ci", [-0.001, 0.01]),
    ):
        changed = json.loads(json.dumps(good))
        changed[key][field] = value
        assert not worker.go_decision(changed)["go"], field


# ------------------------------------------------------------------ manifest


def walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def test_committed_e597_witness_matches_the_recorded_run():
    witness = e597_witness(json.loads((ROOT / E597_AGGREGATE).read_text()))
    train = witness["coverage"]["train"]
    assert train["residual90_tiles"] == 4_132_220
    assert train["opened"]["removed_tiles"] == 381_144
    assert sum(train["bag_tiles_by_cm5_neighbour_count"]) == 4_132_220
    assert witness["opened_metrics"]["grouped_oof_1428"]["auroc"] == pytest.approx(
        0.8598219467807782, abs=0
    )
    assert witness["tilers"]["tiler"]["tiles"]["sha256"].startswith("791c5a10")


def test_offline_manifest_is_reproducible_and_follows_the_cluster_rules():
    file = (
        ROOT / "outputs/experiment-overview/evidence/e630-h1-cm5-border-trim.job.json"
    )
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
    for name in (e597.MANIFEST, *e597.ARTIFACTS):
        assert mounts[f"{E563_INPUT}/{name}"] == {
            "name": "results",
            "mountPath": f"{E563_INPUT}/{name}",
            "subPath": e563_root + name,
            "readOnly": True,
        }
    assert mounts["/fit-output"]["subPath"] == "mammaprint/magnification-mask-screen"
    env = {item["name"]: item["value"] for item in container["env"]}
    assert (
        len(env[PAYLOAD_ENV]) <= MAX_ENV_CHARS and len(env[WORKER_ENV]) <= MAX_ENV_CHARS
    )
    files = json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))
    config = json.loads(files[CONFIG_NAME])
    assert config["coordinates"]["train"]["tiles"] == 4_132_220
    assert config["witnesses"]["grouped_oof_1428"]["auroc"] == 0.8579017264276227
    assert config["e597"]["tilers"]["tiler"]["uri"] == config["selection"]["tiler"]
    blob = base64.b64decode(env[WORKER_ENV])
    bundled = json.loads(gzip.decompress(blob))
    assert bundled == {name: (ROOT / name).read_text() for name in WORKER_FILES}
    annotations = job["metadata"]["annotations"]
    assert (
        annotations["mammaprint.rationai.org/worker-payload-sha256"]
        == hashlib.sha256(blob).hexdigest()
    )
    assert annotations["mammaprint.rationai.org/e597-aggregate-sha256"] == file_digest(
        ROOT / E597_AGGREGATE
    )


def test_worker_decode_step_writes_both_exact_sources(tmp_path):
    container = render()["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item["value"] for item in container["env"]}
    bootstrap = container["args"][0]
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
    for name in WORKER_FILES:
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()
