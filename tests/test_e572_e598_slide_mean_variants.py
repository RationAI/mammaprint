"""Synthetic tests for the E572-E598 slide-mean variant worker and its offline Job."""

import base64
import gzip
import json
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml import run_e563_h1_residual90_ridge as e563
from scripts.ml import run_e572_e598_h1_slide_mean_variants as worker
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.render_e572_e598_h1_slide_mean_variants_job import (
    E563_FILES,
    E563_INPUT,
    JOB,
    OUTPUT,
    PAYLOAD_LIMIT,
    RESOURCES,
    SOURCES,
    WITNESS,
    render,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


H1_WIDTH, V2_WIDTH, CLS = 6, 8, 4
DRAWS = 40
PRIVATE = "synthetic-private"
HEADS = ("E578", "E581", "E582", "E594", "E598")


# ------------------------------------------------------------------ fixtures


def synthetic(n_families=40, per_family=3, n_val_families=10, seed=0):
    """Training families in five folds, validation families with one shared family."""
    rng = np.random.default_rng(seed)
    n = (n_families + n_val_families) * per_family
    family_index = np.repeat(np.arange(n_families + n_val_families), per_family)
    splits = np.where(family_index < n_families, "train", "val")
    records = [f"2024/{f:03d}-{i % per_family + 1}" for i, f in enumerate(family_index)]
    # The first validation slide shares a family with training family 000.
    first_val = int(np.flatnonzero(splits == "val")[0])
    records[first_val] = "2024/000-9"
    folds = np.where(splits == "train", 1 + family_index % 5, 0)
    latent = rng.normal(size=n)
    target = np.where(latent > 0, 1, -1) * (0.05 + np.abs(latent)) * 0.3
    counts = rng.integers(2, 15, size=n)
    bags, means = [], []
    for i in range(n):
        tiles = (
            rng.normal(size=(counts[i], H1_WIDTH)) + 2 * latent[i] * np.eye(H1_WIDTH)[0]
        )
        tiles = tiles.astype(np.float32)
        bags.append(tiles)
        means.append(
            (tiles.sum(axis=0, dtype=np.float64) / len(tiles)).astype(np.float32)
        )
    v2 = rng.normal(size=(n, V2_WIDTH))
    v2[:, 0] += 3 * latent
    v2[:, CLS] += 3 * latent
    ids = np.array([f"{PRIVATE}-{i:03d}" for i in range(n)])
    return {
        "ids": ids,
        "splits": splits,
        "records": np.array(records),
        "folds": folds,
        "target": target,
        "bags": bags,
        "h1": np.array(means),
        "v2": v2.astype(np.float32),
        "counts": counts.astype(np.int64),
    }


def families_of(data):
    return np.array([worker.canonical_family(r) for r in data["records"]])


def write_inputs(tmp_path, data):
    roster = ["slide_id,split,record_num,fold"]
    mapping = ["path,split,record_num,mammaprint_index"]
    for i, slide in enumerate(data["ids"]):
        split, record = data["splits"][i], data["records"][i]
        roster.append(f"{slide},{split},{record},{data['folds'][i]}")
        suffix = "tiff" if i % 4 == 0 else "mrxs"
        mapping.append(
            f"/slides/{slide}.{suffix},{split},{record},{float(data['target'][i])!r}"
        )
    pins = {}
    for name, rows in (("reference_roster", roster), ("data_mapping", mapping)):
        path = tmp_path / f"{name}.csv"
        path.write_text("\n".join(rows) + "\n")
        pins[name] = {"path": str(path), "sha256": file_digest(path)}
    return pins


def write_e563(directory, data):
    """A saved E563 output directory with the real file layout and manifest."""
    target, splits = data["target"], data["splits"]
    families, folds = families_of(data), data["folds"]
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    arms = {worker.H1: data["h1"], worker.V2: data["v2"]}
    scores = {
        arm: e563.score_cohorts(x, target, families, folds, train, val)
        for arm, x in arms.items()
    }
    directory.mkdir()
    for arm, x in arms.items():
        np.savez_compressed(
            directory / worker.POOLED[arm],
            slide_ids=data["ids"],
            counts=data["counts"],
            features=x,
        )
    np.savez_compressed(
        directory / worker.PREDICTIONS,
        train_ids=data["ids"][train],
        val_ids=data["ids"][val],
        **{f"{arm}__{c}": s for arm, per in scores.items() for c, s in per.items()},
    )
    witnesses, cohorts = {}, {}
    for cohort, rows in zip(worker.COHORTS, (train, val), strict=True):
        draws = stratified_record_draws(
            target[rows] >= 0, families[rows], DRAWS, worker.SEED
        )
        metrics = {
            arm: e563.arm_metrics(target[rows], s[cohort]) for arm, s in scores.items()
        }
        witnesses[cohort] = {"bootstrap_draw_sha256": e563.draw_digest(draws)} | {
            arm: {k: m[k] for k in ("auroc", "index_mae")} for arm, m in metrics.items()
        }
        cohorts[cohort] = {
            "arm_metrics": metrics,
            "bootstrap_draw_sha256": witnesses[cohort]["bootstrap_draw_sha256"],
        }
    head = "e" * 64
    write_json(
        directory / worker.AGGREGATE,
        {"experiment": "E563", "head_sha256": head, "cohorts": cohorts},
    )
    names = (*worker.POOLED.values(), worker.PREDICTIONS, worker.AGGREGATE)
    write_json(
        directory / worker.MANIFEST,
        {
            "experiment": "E563",
            "head_sha256": head,
            "roster_sha256": worker.ROSTER_SHA256,
            "mapping_sha256": worker.MAPPING_SHA256,
            "artifacts": {name: file_digest(directory / name) for name in names},
        },
    )
    return {
        "directory": str(directory),
        "manifest_sha256": file_digest(directory / worker.MANIFEST),
        "head_sha256": head,
    }, witnesses


def write_bags(tmp_path, data):
    uris = {}
    for split in ("train", "val"):
        folder = tmp_path / f"bags-{split}"
        folder.mkdir()
        uris[split] = str(folder)
        for i in np.flatnonzero(data["splits"] == split):
            tiles = data["bags"][i]
            pq.write_table(
                pa.table(
                    {
                        "x": np.arange(len(tiles), dtype=np.int64) * 224,
                        "y": np.zeros(len(tiles), dtype=np.int64),
                        "embedding": pa.array(
                            tiles.tolist(), type=pa.list_(pa.float32())
                        ),
                    }
                ),
                folder / f"{data['ids'][i]}.parquet",
            )
    return uris


@pytest.fixture
def saved(tmp_path, monkeypatch):
    data = synthetic()
    pins = write_inputs(tmp_path, data)
    counts = {
        "train": int((data["splits"] == "train").sum()),
        "val": int((data["splits"] == "val").sum()),
    }
    for name, value in (
        ("SPLIT_COUNTS", counts),
        ("WIDTHS", {worker.H1: H1_WIDTH, worker.V2: V2_WIDTH}),
        ("DRAWS", DRAWS),
        ("ROSTER_SHA256", pins["reference_roster"]["sha256"]),
        ("MAPPING_SHA256", pins["data_mapping"]["sha256"]),
        ("CLS_WIDTH", CLS),
        ("TILE_DOSE", 4),
        ("BAG_SIZE", 6),
        ("BAG_CURVE", (1, 3, 6)),
        ("THRESHOLDS", (3, 5, 8, 12)),
        ("PRIMARY_THRESHOLD", 5),
        ("MIN_LOW", 2),
        ("refuse_unpublished", lambda spec: None),
    ):
        monkeypatch.setattr(worker, name, value)
    e563_spec, witnesses = write_e563(tmp_path / "e563", data)
    config = pins | {"e563": e563_spec, "witnesses": witnesses}
    return config, data, tmp_path


# ------------------------------------------------------------------ copies of E563 helpers


def test_constants_and_copied_helpers_match_the_e563_originals():
    assert worker.ALPHA.tolist() == e563.ALPHA.tolist()
    for name in (
        "DRAWS",
        "SEED",
        "BLOCK_ROWS",
        "POOL_WORKERS",
        "SPLIT_COUNTS",
        "STRONG",
        "TOL",
        "ROSTER_SHA256",
        "COHORTS",
    ):
        assert getattr(worker, name) == getattr(e563, name), name
    assert {
        worker.H1: e563.WIDTHS["h_optimus_1"],
        worker.V2: e563.WIDTHS["virchow2"],
    } == worker.WIDTHS
    assert worker.ARCHIVE_URI.pattern == e563.ARCHIVE_URI.pattern
    data = synthetic()
    target, families, folds = data["target"], families_of(data), data["folds"]
    train, val = (
        np.flatnonzero(data["splits"] == "train"),
        np.flatnonzero(data["splits"] == "val"),
    )
    np.testing.assert_array_equal(
        worker.purged_indices(families, train, val),
        purged_indices(families, train, val),
    )
    for ours, theirs in zip(
        worker.cross_validation(train, folds, families, target),
        cross_validation(train, folds, families, target),
        strict=True,
    ):
        assert ours[0] == theirs[0]
        np.testing.assert_array_equal(ours[1], theirs[1])
        np.testing.assert_array_equal(ours[2], theirs[2])
    gram = worker.gram_of(data["h1"])
    alphas = np.array([0.1, 1.0, 10.0])
    for ours, theirs in zip(
        worker.dual_predictions(gram, target, train, val, alphas),
        dual_predictions(gram, target, train, val, alphas),
        strict=True,
    ):
        np.testing.assert_array_equal(ours, theirs)
    for arm in (worker.H1, worker.V2):
        key = "h1" if arm == worker.H1 else "v2"
        ours = worker.score_cohorts(data[key], target, families, folds, train, val)
        theirs = e563.score_cohorts(data[key], target, families, folds, train, val)
        for cohort in worker.COHORTS:
            np.testing.assert_array_equal(ours[cohort], theirs[cohort])
    score = ours[worker.COHORTS[1]]
    assert worker.arm_metrics(target[val], score) == e563.arm_metrics(
        target[val], score
    )
    draws = stratified_record_draws(target[val] >= 0, families[val], 30, 1)
    other = score + 0.05 * np.sin(np.arange(len(score)))
    assert worker.paired_contrast(
        target[val], other, score, draws
    ) == e563.paired_contrast(target[val], other, score, draws)
    assert worker.draw_digest(draws) == e563.draw_digest(draws)


def test_unpublished_or_test_archives_are_refused():
    good = (
        "mlflow-artifacts:/3/"
        + "a" * 32
        + "/artifacts/cancer_mask_5_h_optimus_1_qc_residual90/embeddings_{}"
    )
    worker.refuse_unpublished({"uris": {s: good.format(s) for s in ("train", "val")}})
    for bad in ("mlflow-artifacts:/3/<run_id>/artifacts/x_train", good.format("test")):
        with pytest.raises(ValueError, match="unpublished"):
            worker.refuse_unpublished(
                {"uris": {"train": bad, "val": good.format("val")}}
            )


# ------------------------------------------------------------------ custody and replay


def test_heads_job_replays_e563_and_reports_every_card_without_slide_ids(saved):
    config, _, _ = saved
    aggregate = worker.run(config | {"cards": list(HEADS)})
    text = json.dumps(aggregate, allow_nan=False)
    assert PRIVATE not in text
    assert aggregate["test_inputs"] == [] and "archive_inputs" not in aggregate
    for arm in (worker.H1, worker.V2):
        for replay in aggregate["e563_replay"][arm].values():
            assert replay["score_max_abs_difference"] <= worker.TOL
    assert set(aggregate["cards"]) == set(HEADS)
    for card, section in aggregate["cards"].items():
        decisions = [
            v for k, v in section.items() if k.startswith(("decision", "exploratory"))
        ]
        assert decisions, card
        primary = section["cohorts"][worker.COHORTS[0]]
        assert primary["arm_metrics"][worker.BASE]["auroc"] == pytest.approx(
            config["witnesses"][worker.COHORTS[0]][worker.H1]["auroc"], abs=worker.TOL
        )
        for contrast in primary["contrasts"].values():
            assert contrast["slides"] == worker.SPLIT_COUNTS["train"]
            assert len(contrast["delta_auroc_ci"]) == 2


def test_tile_summary_job_streams_bags_and_reproduces_the_e563_means(saved):
    config, data, tmp_path = saved
    uris = write_bags(tmp_path, data)
    roster = worker.load_reference_roster(config)
    _, inventory = worker.open_archives({"uris": uris}, roster)
    config = config | {
        "cards": list(worker.STREAMED),
        "archive": {"uris": uris, "inventory": inventory},
    }
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    aggregate = worker.run(config, scratch)
    assert PRIVATE not in json.dumps(aggregate, allow_nan=False)
    assert aggregate["bag_custody"]["tiles"] == int(data["counts"].sum())
    assert aggregate["bag_custody"]["mean_max_abs_difference"] == 0
    assert set(aggregate["cards"]) == set(worker.STREAMED)
    e572 = aggregate["cards"]["E572"]
    assert [p["partition"] for p in e572["per_partition"]] == [
        *(f"fold{k}" for k in range(1, 6)),
        "validation",
    ]
    assert len(e572["decision_primary_half"]["contrasts"]) == 3
    # A different inventory is refused before any bag is read.
    config["archive"]["inventory"]["val"]["members"] += 1
    with pytest.raises(ValueError, match="inventory changed"):
        worker.run(config, scratch)


def test_streamed_means_must_match_the_saved_pooled_means(saved, monkeypatch):
    config, data, tmp_path = saved
    data["bags"][3] = data["bags"][3] + np.float32(0.01)
    uris = write_bags(tmp_path, data)
    _, inventory = worker.open_archives(
        {"uris": uris}, worker.load_reference_roster(config)
    )
    config = config | {
        "cards": ["E572"],
        "archive": {"uris": uris, "inventory": inventory},
    }
    (tmp_path / "scratch").mkdir()
    with pytest.raises(ValueError, match="do not reproduce the E563 pooled means"):
        worker.run(config, tmp_path / "scratch")


def test_custody_failures_stop_before_scoring(saved):
    config, _, _ = saved
    config = config | {"cards": ["E594"]}
    bad = json.loads(json.dumps(config))
    bad["e563"]["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pinned digest"):
        worker.run(bad)
    bad = json.loads(json.dumps(config))
    bad["witnesses"][worker.COHORTS[0]][worker.H1]["auroc"] += 1e-6
    with pytest.raises(ValueError, match="differs from the grouped_oof_1428 witness"):
        worker.run(bad)
    with open(f"{config['e563']['directory']}/{worker.PREDICTIONS}", "ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        worker.run(config)


def test_replay_gate_rejects_scores_off_by_more_than_the_tolerance(saved):
    config, _, _ = saved
    d = worker.development(config)
    pooled, predictions, _, _ = worker.load_e563(config["e563"], (worker.H1,))
    worker.replay(d, worker.H1, pooled[worker.H1], predictions, config["witnesses"])
    key = f"{worker.H1}__{worker.COHORTS[1]}"
    predictions[key] = predictions[key] + 1e-9
    with pytest.raises(ValueError, match="replay failed"):
        worker.replay(d, worker.H1, pooled[worker.H1], predictions, config["witnesses"])


def test_card_selection_is_validated(saved):
    config, _, _ = saved
    for cards in ([], ["E999"], ["E594", "E594"]):
        with pytest.raises(ValueError, match="nonempty subset"):
            worker.run(config | {"cards": cards})
    with pytest.raises(ValueError, match="scratch"):
        worker.run(config | {"cards": ["E572"]})


# ------------------------------------------------------------------ prepared state


def prepared(config, data):
    d = worker.development(config)
    d.features = {worker.H1: data["h1"], worker.V2: data["v2"]}
    d.counts = data["counts"]
    d.base = worker.score_cohorts(
        data["h1"], d.target, d.families, d.folds, d.train, d.val
    )
    d.v2_base = worker.score_cohorts(
        data["v2"], d.target, d.families, d.folds, d.train, d.val
    )
    d.draws = {
        c: stratified_record_draws(d.target[r] >= 0, d.families[r], DRAWS, worker.SEED)
        for c, r in d.rows.items()
    }
    d.gram = worker.gram_of(data["h1"])
    return d


def held_fold_labels_do_not_move_their_scores(d, run_scores, arm):
    """Changing the labels of fold 3 leaves the fold-3 OOF scores unchanged."""
    before = run_scores(d)[arm][worker.COHORTS[0]]
    local = d.folds[d.train] == 3
    d.target = d.target.copy()
    d.target[d.train[local]] *= -3
    after = run_scores(d)[arm][worker.COHORTS[0]]
    np.testing.assert_allclose(before[local], after[local], atol=1e-9)
    assert not np.allclose(before[~local], after[~local])


# ------------------------------------------------------------------ E572


def test_subset_means_are_seed_locked_and_sized_by_kind(monkeypatch):
    monkeypatch.setattr(worker, "TILE_DOSE", 4)
    rng = np.random.default_rng(1)
    tiles = rng.normal(size=(10, 3)).astype(np.float32)
    subsets = worker.subset_means(tiles, "slide")
    x = tiles.astype(np.float64)
    assert subsets.shape == (3, 2, 16, 3)
    for i, seed in enumerate(worker.SUBSET_SEEDS):
        for j, kind in enumerate(worker.SUBSET_KINDS):
            rows = worker.subset_rows(10, "slide", seed, kind)
            assert all(
                len(r) == (5 if kind == "half" else 4) and len(set(r)) == len(r)
                for r in rows
            )
            expected = np.stack([x[r].mean(axis=0) for r in rows]).astype(np.float32)
            np.testing.assert_allclose(subsets[i, j], expected, rtol=1e-6)
    again = worker.subset_rows(10, "slide", worker.SUBSET_SEEDS[0], "half")
    assert all(
        np.array_equal(a, b)
        for a, b in zip(
            again,
            worker.subset_rows(10, "slide", worker.SUBSET_SEEDS[0], "half"),
            strict=True,
        )
    )
    assert not all(
        np.array_equal(a, b)
        for a, b in zip(
            again,
            worker.subset_rows(10, "other", worker.SUBSET_SEEDS[0], "half"),
            strict=True,
        )
    )
    assert [len(r) for r in worker.subset_rows(3, "s", 1, "tiles64")] == [3] * 16
    assert [len(r) for r in worker.subset_rows(1, "s", 1, "half")] == [1] * 16
    one = worker.subset_means(tiles[:1], "single")
    np.testing.assert_allclose(one, np.broadcast_to(tiles[0], one.shape))


def test_augmented_fit_is_leak_free_and_scores_the_full_mean(saved):
    config, data, _ = saved
    d = prepared(config, data)
    rng = np.random.default_rng(5)
    d.subsets = (
        data["h1"][:, None, None, None, :]
        + 0.1 * rng.normal(size=(len(d.ids), 3, 2, 16, H1_WIDTH))
    ).astype(np.float32)
    section = worker.run_e572(d)
    assert len(section["decision_primary_half"]["contrasts"]) == 3
    assert len(section["exploratory_tiles64"]["contrasts"]) == 3
    agreement = section["subset_scoring_agreement"][worker.COHORTS[0]]
    assert all(v["pearson"] > 0.9 for v in agreement.values())
    held_fold_labels_do_not_move_their_scores(
        d, lambda d: worker.e572_scores(d)[0], "half_seed20261211"
    )


def test_identical_augmented_rows_reproduce_the_e563_head(saved):
    config, data, _ = saved
    d = prepared(config, data)
    x = data["h1"].astype(np.float64)
    fit, held = d.train, d.val
    rows = np.repeat(x[fit], 16, axis=0)
    y = np.repeat(d.target[fit], 16)
    coef, bias = worker.weighted_rows_ridge(
        rows, y, np.full(len(rows), 1 / 16), worker.feature_energy(x, fit)
    )
    expected = dual_predictions(d.gram, d.target, fit, held, np.array([1.0]))[0][:, 0]
    np.testing.assert_allclose(x[held] @ coef + bias, expected, atol=1e-8)


# ------------------------------------------------------------------ E578


def test_cls_only_arm_uses_the_first_columns(saved):
    config, data, _ = saved
    d = prepared(config, data)
    section = worker.run_e578(d)
    expected = e563.score_cohorts(
        data["v2"][:, :CLS], d.target, d.families, d.folds, d.train, d.val
    )
    metrics = section["cohorts"][worker.COHORTS[0]]["arm_metrics"]["virchow2_cls_only"]
    assert metrics == e563.arm_metrics(d.target[d.train], expected[worker.COHORTS[0]])
    assert section["columns"] == {"cls": [1, CLS], "mean_patch": [CLS + 1, V2_WIDTH]}


# ------------------------------------------------------------------ E581


def test_inner_family_folds_keep_families_together():
    families = np.repeat([f"f{i}" for i in range(23)], 3)
    rows = np.arange(6, 6 + 60)
    folds = worker.family_folds(families, rows)
    assert len(folds) == 5
    held = np.concatenate([b for _, b in folds])
    np.testing.assert_array_equal(np.sort(held), np.arange(60))
    for a, b in folds:
        assert not set(families[rows[a]]) & set(families[rows[b]])
    again = worker.family_folds(families, rows)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(folds, again, strict=True))
    assert worker.jaccard([{1, 2}, {2, 3}, {2}]) == {
        "pairs": 3,
        "mean": pytest.approx((1 / 3 + 1 / 2 + 1 / 2) / 3),
        "min": pytest.approx(1 / 3),
    }


def test_elastic_net_reports_selection_per_partition(saved):
    config, data, _ = saved
    section = worker.run_e581(prepared(config, data))
    assert len(section["per_partition"]) == 6
    for part in section["per_partition"]:
        assert part["elastic_net"]["l1_ratio"] in worker.L1_RATIOS
        assert 0 < part["elastic_net"]["alpha_over_alpha_max"] <= 1
        assert part["l2_nested_standardized"]["normalized_alpha"] in worker.L2_GRID
    assert section["oof_support_jaccard"]["pairs"] == 10


# ------------------------------------------------------------------ E582


def test_weighted_kernel_ridge_matches_e563_and_row_duplication(saved):
    config, data, _ = saved
    d = prepared(config, data)
    fit, held = d.train, d.val
    scale = worker.energy(d.gram, fit)
    ones = np.ones(len(fit))
    expected = dual_predictions(d.gram, d.target, fit, held, np.array([2.0]))[0][:, 0]
    np.testing.assert_allclose(
        worker.weighted_dual(d.gram, d.target, fit, ones, held, 2.0, scale),
        expected,
        atol=1e-9,
    )
    weights = np.random.default_rng(0).integers(0, 3, size=len(fit)).astype(float)
    duplicated = np.repeat(fit, weights.astype(int))
    x = data["h1"].astype(np.float64)
    rows = x[duplicated]
    coef, bias = worker.weighted_rows_ridge(
        rows, d.target[duplicated], np.ones(len(rows)), scale, 2.0
    )
    np.testing.assert_allclose(
        worker.weighted_dual(d.gram, d.target, fit, weights, held, 2.0, scale),
        x[held] @ coef + bias,
        atol=1e-8,
    )


def test_bag_members_resample_whole_families(saved, monkeypatch):
    config, data, _ = saved
    monkeypatch.setattr(worker, "BAG_SIZE", 20)
    d = prepared(config, data)
    fit = d.train
    members = list(worker.bag_members(d.families, fit, 7, 2))
    assert len(members) == 20
    for weights, alpha in members:
        assert 0.3 <= alpha <= 30
        for family in set(d.families[fit]):
            assert len(set(weights[d.families[fit] == family])) == 1
        assert weights.sum() > 0
    again = list(worker.bag_members(d.families, fit, 7, 2))
    assert all(
        np.array_equal(a[0], b[0]) and a[1] == b[1]
        for a, b in zip(members, again, strict=True)
    )


def test_bag_section_reports_curve_spread_and_decomposition(saved):
    config, data, _ = saved
    section = worker.run_e582(prepared(config, data))
    assert set(section["ensemble_size_curve"]) == {"1", "3", "6"}
    assert section["drawn_alphas_primary_seed"]["count"] == 6 * 6
    arms = section["cohorts"][worker.COHORTS[0]]["arm_metrics"]
    assert {
        "bootstrap_alpha1",
        "alpha_draws_no_bootstrap",
        section["primary_bag"],
    } <= set(arms)
    assert len(section["bag_seed_metrics"][worker.COHORTS[0]]) == len(worker.BAG_SEEDS)


# ------------------------------------------------------------------ E594


def test_extremes_arm_ignores_middle_band_labels_and_matches_size(saved):
    config, data, _ = saved
    d = prepared(config, data)
    section = worker.run_e594(d)
    for part in section["per_partition"]:
        assert part["extreme_fit_slides"] < part["fit_slides"]
    scores, _ = worker.collect(
        d,
        lambda i, n, fit, held: (
            {
                "x": worker.ridge_rows(
                    d.gram, d, fit[np.abs(d.target[fit]) >= worker.STRONG], held
                )
            },
            {},
        ),
    )
    middle = np.abs(d.target) < worker.STRONG
    d.target = np.where(middle, d.target * 0.5, d.target)
    again, _ = worker.collect(
        d,
        lambda i, n, fit, held: (
            {
                "x": worker.ridge_rows(
                    d.gram, d, fit[np.abs(d.target[fit]) >= worker.STRONG], held
                )
            },
            {},
        ),
    )
    for cohort in worker.COHORTS:
        np.testing.assert_allclose(scores["x"][cohort], again["x"][cohort], atol=1e-10)
    assert section["middle_band"][worker.COHORTS[0]]["slides"] == int(
        middle[d.train].sum()
    )


# ------------------------------------------------------------------ E598


def test_low_count_rule_fits_on_kept_slides_and_scores_everyone(saved):
    config, data, _ = saved
    d = prepared(config, data)
    section = worker.run_e598(d)
    assert not section["stopped"]
    census = section["census"]["5"][worker.COHORTS[0]]
    assert census["slides_below"] == int((data["counts"][d.train] < 5).sum())
    assert sum(census["by_fold"].values()) == census["slides_below"]
    assert set(census["by_format"]) == {"mrxs", "tiff"}
    strata = section["strata"][worker.COHORTS[0]]
    assert strata["below_threshold"]["slides"] + strata["at_least_threshold"][
        "contrast"
    ]["slides"] == len(d.train)
    for part in section["per_partition"]:
        assert part["excluded_fit_slides_3"] <= part["excluded_fit_slides_12"]


def test_low_count_rule_stops_with_too_few_low_slides(saved, monkeypatch):
    config, data, _ = saved
    monkeypatch.setattr(worker, "MIN_LOW", 10_000)
    section = worker.run_e598(prepared(config, data))
    assert section["stopped"] and "cohorts" not in section


# ------------------------------------------------------------------ decisions


def test_go_rule_needs_gain_ci_and_mae_bound():
    good = {
        "delta_auroc": 0.006,
        "delta_auroc_ci": [0.001, 0.011],
        "delta_index_mae_ci": [-0.002, 0.0],
        "delta_strong_high_risk_misses": 0,
    }
    assert worker.go_rule(good)["passes"]
    for key, value in (
        ("delta_auroc", 0.0049),
        ("delta_auroc_ci", [0.0, 0.01]),
        ("delta_index_mae_ci", [-0.002, 0.0001]),
    ):
        assert not worker.go_rule(good | {key: value})["passes"], key
    flagged = good | {"delta_strong_high_risk_misses": 1}
    assert worker.go_rule(flagged)["passes"]
    result = {worker.COHORTS[0]: {"contrasts": {"a": good, "b": flagged}}}
    assert worker.decide(result, ["a", "b"])["go"]


# ------------------------------------------------------------------ manifest


def walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def payload_files(job):
    env = {
        item["name"]: item["value"]
        for item in job["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    return json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV]))), env


def test_offline_manifest_is_reproducible_and_follows_the_cluster_rules():
    job = render()
    assert (ROOT / OUTPUT).read_text() == json.dumps(job, indent=2) + "\n"
    assert job["kind"] == "Job"
    keys = {key for key, _ in walk(job)}
    assert "activeDeadlineSeconds" not in keys
    assert "ephemeral-storage" not in keys
    assert "sizeLimit" not in keys
    assert not any("gpu" in key.lower() for key in keys)
    recorded = json.loads((ROOT / WITNESS).read_bytes())
    e563_root = "mammaprint/magnification-mask-screen/mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210/"
    assert job["metadata"]["name"] == JOB and len(JOB) <= 63
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    assert job["spec"]["backoffLimit"] == 0
    pod = job["spec"]["template"]["spec"]
    assert pod["volumes"][0]["persistentVolumeClaim"] == {
        "claimName": "projects-rw",
        "readOnly": True,
    }
    assert pod["volumes"][1]["emptyDir"] == {}
    container = pod["containers"][0]
    assert container["resources"] == {"requests": RESOURCES, "limits": RESOURCES}
    results = [m for m in container["volumeMounts"] if m["name"] == "results"]
    assert all(m["readOnly"] for m in results)
    assert not any("test" in m["subPath"].split("/") for m in results)
    shared = {
        m["mountPath"]: m["subPath"]
        for m in results
        if m["mountPath"].startswith(E563_INPUT)
    }
    assert shared == {f"{E563_INPUT}/{n}": e563_root + n for n in E563_FILES}
    files, env = payload_files(job)
    assert len(env[PAYLOAD_ENV]) < PAYLOAD_LIMIT
    assert set(files) == {*SOURCES, CONFIG_NAME}
    config = json.loads(files[CONFIG_NAME])
    assert config["cards"] == list(worker.CARDS)
    assert config["e563"]["manifest_sha256"] == recorded["manifest_sha256"]
    witness = config["witnesses"]["grouped_oof_1428"]
    assert witness[worker.H1]["auroc"] == 0.8579017264276227
    assert witness[worker.V2]["auroc"] == 0.841876936697654
    assert config["archive"]["inventory"] == recorded["archive_inputs"][worker.H1]
    assert "MLFLOW_TRACKING_URI" in env
    assert "--scratch" in container["args"][0]


def test_payload_holds_every_repository_module_the_worker_imports(tmp_path):
    files, _ = payload_files(render())
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import scripts.ml.run_e572_e598_h1_slide_mean_variants;"
        "root = sys.argv[2];"
        "bad = [m.__file__ for m in list(sys.modules.values())"
        " if (getattr(m, '__file__', None) or '').startswith(root) and '.venv' not in m.__file__];"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(tmp_path), str(ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
