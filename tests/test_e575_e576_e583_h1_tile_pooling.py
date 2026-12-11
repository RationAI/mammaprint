"""Synthetic tests for the E575, E576 and E583 H1 tile workers and their offline Jobs.

Nothing here reads real slides, embeddings or labels.
"""

import base64
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from threadpoolctl import threadpool_limits

from scripts.ml import h1_tile_bag_common as common
from scripts.ml import run_e563_h1_residual90_ridge as e563
from scripts.ml import run_e575_h1_slide_kmeans_pooling as e575
from scripts.ml import run_e576_h1_tile_ridge_quantile as e576
from scripts.ml import run_e583_h1_risk_prototypes as e583
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import ALPHAS, dual_predictions
from scripts.ml.render_e575_e576_e583_h1_tile_jobs import (
    E563_ROOT,
    JOBS,
    WITNESS,
    job_name,
    manifest_path,
    render,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)


WIDTH = 4
DRAWS = 20
PRIVATE = "private-slide"


# ------------------------------------------------------------------ fixtures


def synthetic(n_families=90, per_family=2, seed=8):
    rng = np.random.default_rng(seed)
    families = np.repeat([f"fam{i:03d}" for i in range(n_families)], per_family)
    folds = np.repeat(np.arange(n_families) % 5 + 1, per_family)
    target = np.clip(rng.normal(0.0, 0.35, size=len(families)), -0.9, 0.9)
    return families, folds, target


def bags(target, seed=9, low=5, high=24):
    """Tile coordinates and vectors whose mean and spread track the target."""
    rng = np.random.default_rng(seed)
    result = []
    for t in target:
        n = int(rng.integers(low, high))
        cells = rng.choice(4096, size=n, replace=False)
        xy = np.column_stack((cells % 64, cells // 64)).astype(np.int64) * e563.STRIDE
        vectors = rng.normal(size=(n, WIDTH)) + np.array([t / 0.3, -t, 0.5, 0.0])
        vectors[: max(1, n // 4), 1] += 3 * min(t, 0)  # a few strong high-risk tiles
        result.append((xy, vectors.astype(np.float32)))
    return result


def table(xy, vectors):
    return pa.table(
        {
            "x": pa.array(xy[:, 0], pa.int64()),
            "y": pa.array(xy[:, 1], pa.int64()),
            "embedding": pa.array(list(vectors), pa.list_(pa.float32())),
        }
    )


def write_e563_root(root, ids, target, families, folds, train, val, slide_bags):
    """A synthetic E563 output root built with E563's own scoring functions."""
    pooled = np.array(
        [v.sum(axis=0, dtype=np.float64) / len(v) for _, v in slide_bags]
    ).astype(np.float32)
    scores = e563.score_cohorts(pooled, target, families, folds, train, val)
    weights, bias, _, _ = e563.affine_head(pooled, target, train)
    root.mkdir()
    np.savez(root / "reference-head.npz", weights=weights, intercept=np.float64(bias))
    np.savez_compressed(
        root / "pooled-h1_residual90.private.npz",
        slide_ids=ids,
        counts=np.array([len(xy) for xy, _ in slide_bags]),
        features=pooled,
    )
    np.savez_compressed(
        root / "predictions.private.npz",
        train_ids=ids[train],
        val_ids=ids[val],
        **{f"h1_residual90__{name}": value for name, value in scores.items()},
    )
    artifacts = {p.name: common.file_digest(p) for p in sorted(root.iterdir())}
    head_sha = artifacts["reference-head.npz"]
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "experiment": "E563",
                "head_sha256": head_sha,
                "roster_sha256": e563.ROSTER_SHA256,
                "artifacts": artifacts,
            }
        )
    )
    return scores, head_sha


@pytest.fixture
def world(tmp_path, monkeypatch):
    families, folds, target = synthetic()
    n = len(families)  # 180 slides: 150 train, 30 validation
    ids = np.array([f"{PRIVATE}-{i:03d}" for i in range(n)])
    splits = np.array(["train"] * 150 + ["val"] * 30)
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    folds = np.where(splits == "train", folds, 0)
    # One validation slide shares a family with a training slide.
    families = families.copy()
    families[val[0]] = families[train[0]]
    slide_bags = bags(target)
    roster = {
        s: {"split": sp, "record_num": f, "fold": int(k)}
        for s, sp, f, k in zip(ids, splits, families, folds, strict=True)
    }
    members = {
        s: SimpleNamespace(split=sp, record_num=f, target=float(t))
        for s, sp, f, t in zip(ids, splits, families, target, strict=True)
    }
    for scope in ("train", "val"):
        (tmp_path / "bags" / scope).mkdir(parents=True)
    for slide, split, (xy, vectors) in zip(ids, splits, slide_bags, strict=True):
        pq.write_table(
            table(xy, vectors), tmp_path / "bags" / split / f"{slide}.parquet"
        )
    root = tmp_path / "e563"
    scores, head_sha = write_e563_root(
        root, ids, target, families, folds, train, val, slide_bags
    )
    uris = {s: str(tmp_path / "bags" / s) for s in ("train", "val")}
    _, inventory = e563.open_archives({"uris": uris}, roster)
    expected = {}
    for cohort, rows in zip(e563.COHORTS, (train, val), strict=True):
        metrics = e563.arm_metrics(target[rows], scores[cohort])
        draws = stratified_record_draws(
            target[rows] >= 0, families[rows], DRAWS, e563.SEED
        )
        expected[cohort] = {k: metrics[k] for k in common.METRICS}
        expected[cohort]["bootstrap_draw_sha256"] = e563.draw_digest(draws)
    config = {
        "reference_roster": {"path": "roster", "sha256": e563.ROSTER_SHA256},
        "data_mapping": {"path": "mapping", "sha256": common.MAPPING_SHA256},
        "archive": {"uris": uris, "inventory": inventory},
        "e563": {
            "root": str(root),
            "manifest_sha256": common.file_digest(root / "manifest.json"),
            "head_sha256": head_sha,
        },
        "expected": expected,
    }
    for name, value in {
        "WIDTH": WIDTH,
        "SPLIT_COUNTS": {"train": 150, "val": 30},
        "DRAWS": DRAWS,
        "load_reference_roster": lambda config: roster,
        "load_membership": lambda path, labels: members,
        "check_file": lambda spec: spec["path"],
        "canonical_family": lambda record: record,
        "refuse_unpublished": lambda arms: None,
    }.items():
        monkeypatch.setattr(common, name, value)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (tmp_path / "out").mkdir()
    return SimpleNamespace(
        config=config,
        scratch=scratch,
        out=tmp_path / "out",
        target=target,
        families=families,
        train=train,
        val=val,
        bags=slide_bags,
        scores=scores,
        root=root,
    )


def check_aggregate(aggregate, primary):
    text = json.dumps(aggregate, allow_nan=False)
    assert PRIVATE not in text
    assert aggregate["test_inputs"] == []
    for replay in aggregate["e563_replay"].values():
        assert replay["score_max_abs_difference"] <= e563.TOL
    assert aggregate["bag_checks"]["max_relative_mean_difference"] <= common.MEAN_TOL
    oof = aggregate["cohorts"]["grouped_oof_1428"]
    assert oof["slides"] == 150
    decision = oof["contrasts"][f"{primary}_minus_e563"]["decision"]
    assert set(decision) >= {"go", "auroc_gain_with_ci_above_zero"}
    val = aggregate["cohorts"]["validation_304"]
    assert "decision" not in val["contrasts"][f"{primary}_minus_e563"]
    assert val["slides"] == 30


# ------------------------------------------------------------------ shared custody


def test_replay_gate_and_custody_refuse_tampering(world, tmp_path):
    dev = common.development(world.config)
    loaded, _ = common.load_e563(world.config["e563"])
    common.replay(dev, loaded, world.config["expected"])
    bad = json.loads(json.dumps(world.config["expected"]))
    bad["validation_304"]["index_mae"] += 1e-9
    with pytest.raises(ValueError, match="validation_304 replay failed"):
        common.replay(dev, loaded, bad)
    bad = json.loads(json.dumps(world.config["expected"]))
    bad["grouped_oof_1428"]["bootstrap_draw_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="bootstrap draws differ"):
        common.replay(dev, loaded, bad)
    with open(world.root / "predictions.private.npz", "ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="differs from its manifest"):
        common.load_e563(world.config["e563"])


def test_bags_must_reproduce_the_stored_e563_means(world):
    dev = common.development(world.config)
    loaded, _ = common.load_e563(world.config["e563"])
    features, counts, *_ = common.replay(dev, loaded, world.config["expected"])
    bags = common.Bags(world.config["archive"], dev, world.scratch, features, counts)
    seen = dict(bags.map(lambda p, s, v: len(v), range(6), "t", workers=2))
    assert seen == {p: int(counts[p]) for p in range(6)}
    assert bags.tiles_read == int(counts[:6].sum())
    shifted = features.copy()
    shifted[3, 0] += 1e-3
    bags = common.Bags(world.config["archive"], dev, world.scratch, shifted, counts)
    with pytest.raises(ValueError, match="stored E563 mean"):
        list(bags.map(lambda p, s, v: 0, range(6), "t", workers=2))


def test_partitions_are_family_honest(world):
    dev = common.development(world.config)
    parts = common.partitions(dev)
    assert [p.name for p in parts][-1] == "validation"
    for part in parts:
        assert not set(dev.families[part.fit]) & set(dev.families[part.assess])
        for _, fit, held in part.inner:
            assert not set(dev.families[fit]) & set(dev.families[held])
            assert set(fit) <= set(part.fit) and set(held) <= set(part.fit)
    # The validation fit drops both training slides of the family shared with validation.
    assert len(parts[-1].fit) == 148


def test_decision_rule_needs_gain_ci_mae_bound_and_no_new_strong_miss():
    good = {
        "delta_auroc": 0.006,
        "delta_auroc_ci": [0.001, 0.011],
        "delta_index_mae_ci": [-0.002, 0.0],
        "delta_strong_high_risk_misses": 0,
    }
    assert common.decision(good)["go"]
    for key, value in (
        ("delta_auroc", 0.0049),
        ("delta_auroc_ci", [0.0, 0.01]),
        ("delta_index_mae_ci", [-0.002, 0.0001]),
        ("delta_strong_high_risk_misses", 1),
    ):
        assert not common.decision(good | {key: value})["go"], key


# ------------------------------------------------------------------ E575


def test_k_rule_and_round_robin_representatives():
    assert [e575.cluster_count(n) for n in (1, 9, 10, 499, 500, 3000)] == [
        1,
        1,
        2,
        99,
        100,
        100,
    ]
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(100), 30)
    distance = rng.random(len(labels))
    chosen = e575.representatives(labels, distance)
    assert len(chosen) == 200
    assert np.bincount(labels[chosen], minlength=100).tolist() == [2] * 100
    for k in (0, 57):
        rows = np.flatnonzero(labels == k)
        nearest = rows[np.argsort(distance[rows])[:2]]
        assert set(nearest) <= set(chosen)
    # Uneven clusters: singletons give one tile, the rest fill later rounds.
    labels = np.r_[np.arange(150), np.full(300, 150)]
    chosen = e575.representatives(labels, rng.random(len(labels)))
    assert len(chosen) == 200 and (labels[chosen] == 150).sum() == 50
    assert np.array_equal(
        e575.representatives(labels[:150], distance[:150]), np.arange(150)
    )


def test_bag_summary_is_deterministic_and_falls_back_to_the_mean():
    rng = np.random.default_rng(3)
    small = rng.normal(size=(9, WIDTH)).astype(np.float32)
    vectors, k, _ = e575.summarize_bag("s", small)
    assert k == 1
    for arm in e575.ARMS:
        assert np.allclose(vectors[arm], small.mean(axis=0, dtype=np.float64))
    big = rng.normal(size=(1200, WIDTH)).astype(np.float32)
    # The worker runs each k-means on one thread, which makes it bitwise repeatable.
    with threadpool_limits(limits=1):
        first, k, _ = e575.summarize_bag("s", big)
        again, _, _ = e575.summarize_bag("s", big)
    assert k == 100
    for arm in e575.ARMS:
        np.testing.assert_array_equal(first[arm], again[arm])
    assert not np.allclose(first["representative_200"], first["random_200"])


def test_e575_end_to_end(world, monkeypatch):
    monkeypatch.setattr(e575, "BUDGET", 8)
    out = world.out / "e575"
    aggregate = e575.run(world.config, out, world.scratch, threads=2)
    check_aggregate(aggregate, "centroid_mean")
    clustering = aggregate["cohorts"]["grouped_oof_1428"]["clustering"]
    assert clustering["slides"] == 150 and clustering["k_equals_1_fallback_slides"] > 0
    with np.load(out / "predictions.private.npz") as data:
        assert np.allclose(
            data["e563__grouped_oof_1428"], world.scores["grouped_oof_1428"]
        )
        assert data["centroid_mean__validation_304"].shape == (30,)
    with pytest.raises(ValueError, match="new output"):
        e575.run(world.config, out, world.scratch, threads=1)


# ------------------------------------------------------------------ E576


def test_tile_ridge_equals_slide_ridge_with_one_tile_per_slide():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(40, WIDTH))
    y = x[:, 0] * 0.3 + rng.normal(scale=0.1, size=40)
    fit, held = np.arange(30), np.arange(30, 40)
    stats = e576.Moments([fit])
    for row in fit:
        stats.add(int(row), y[row], *e576.moments(x[row : row + 1]))
    weights, bias = stats.head(0, e576.energy(x, fit))
    gram = x @ x.T
    expected = dual_predictions(gram, y, fit, held, ALPHAS)[0]
    assert np.max(np.abs(x[held] @ weights + bias - expected)) <= 1e-10


def test_tile_ridge_solves_the_weighted_tile_objective():
    rng = np.random.default_rng(6)
    sizes = rng.integers(2, 9, size=25)
    tiles = [rng.normal(size=(n, WIDTH)) for n in sizes]
    y = rng.normal(size=25)
    stats = e576.Moments([np.arange(25)])
    for i, t in enumerate(tiles):
        stats.add(i, y[i], *e576.moments(t))
    means = np.array([t.mean(axis=0) for t in tiles])
    scale = e576.energy(means, np.arange(25))
    weights, bias = stats.head(0, scale)
    x = np.vstack(tiles)
    w = np.concatenate([np.full(n, 1 / n) for n in sizes])
    target = np.repeat(y, sizes)
    for a, alpha in enumerate(ALPHAS):
        mu = w @ x / w.sum()
        xc, yc = x - mu, target - w @ target / w.sum()
        direct = np.linalg.solve(
            xc.T @ (w[:, None] * xc) + alpha * scale * np.eye(WIDTH), xc.T @ (w * yc)
        )
        assert np.allclose(weights[:, a], direct, atol=1e-10)
        assert bias[a] == pytest.approx(w @ target / w.sum() - mu @ direct, abs=1e-10)


def test_tile_pooling_statistics():
    scores = np.array(
        [
            [0.4],
            [-0.2],
            [0.1],
            [-0.6],
            [0.3],
            [0.0],
            [0.2],
            [-0.1],
            [0.5],
            [0.6],
            [-0.3],
        ]
    )
    pooled = e576.pool_tiles(scores)[0]
    t = scores[:, 0]
    assert pooled[0] == pytest.approx(t.mean())
    # The 25th percentile of the index is the negated 75th percentile of -index.
    assert pooled[1] == pytest.approx(-np.quantile(-t, 0.75))
    assert pooled[2] == pytest.approx(np.median(t))
    assert pooled[3] == pytest.approx(np.quantile(t, 0.75))
    assert pooled[4] == pytest.approx(np.sort(t)[:2].mean())  # ceil(0.1 * 11) = 2
    assert e576.fit_rows("a", 600).shape == (512,)
    np.testing.assert_array_equal(e576.fit_rows("a", 600), e576.fit_rows("a", 600))
    np.testing.assert_array_equal(e576.fit_rows("a", 30), np.arange(30))


def test_e576_end_to_end(world, monkeypatch):
    monkeypatch.setattr(e576, "FIT_TILES", 7)
    out = world.out / "e576"
    aggregate = e576.run(world.config, out, world.scratch, threads=2)
    check_aggregate(aggregate, e576.PRIMARY)
    assert len(aggregate["partitions"]) == 6
    assert all(p["tile_alpha"] in ALPHAS for p in aggregate["partitions"])
    contrasts = aggregate["cohorts"]["grouped_oof_1428"]["contrasts"]
    assert "tile_mean_raw_minus_slide_mean_nested" in contrasts
    assert "tile_q75_high_risk_minus_tile_mean" in contrasts
    assert aggregate["fit_tiles_sampled"] == int(
        sum(min(7, len(world.bags[i][1])) for i in world.train)
    )
    with np.load(out / "heads.npz") as heads:
        assert heads["weights"].shape == (31, WIDTH, len(ALPHAS))


# ------------------------------------------------------------------ E583


def test_mean_block_alone_reproduces_the_e563_dual_head():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(50, WIDTH))
    y = x[:, 1] * 0.2 + rng.normal(scale=0.1, size=50)
    fit, held = np.arange(40), np.arange(40, 50)
    gram = x @ x.T
    expected = dual_predictions(gram, y, fit, held, e563.ALPHA)[0][:, 0]
    empty = np.zeros((40, 0)), np.zeros((10, 0))
    scores, _ = e583.augmented_scores(gram, y, fit, held, *empty)
    assert np.max(np.abs(scores - expected)) <= 1e-12
    z_fit = rng.normal(size=(40, 2))
    z_held = rng.normal(size=(10, 2))
    scores, w = e583.augmented_scores(gram, y, fit, held, z_fit, z_held)
    # Same model in the primal: [mean / sqrt(energy), z] with alpha 1.
    variance = float(np.square(x[fit] - x[fit].mean(0)).sum(1).mean())
    design = np.hstack((x / np.sqrt(variance), np.vstack((z_fit, z_held))))
    d = design[fit] - design[fit].mean(0)
    beta = np.linalg.solve(
        d.T @ d + np.eye(design.shape[1]), d.T @ (y[fit] - y[fit].mean())
    )
    primal = (design[held] - design[fit].mean(0)) @ beta + y[fit].mean()
    assert np.allclose(scores, primal, atol=1e-10)
    assert np.allclose(w, beta[WIDTH:], atol=1e-10)


def test_similarity_scalars_and_prototypes():
    protos = e583.prototypes(
        np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [2.0, 0, 0, 0]]),
        np.array([-0.5, 0.5, -0.4]),
    )
    np.testing.assert_allclose(protos, [[1, 0, 0, 0], [0, 1, 0, 0]])
    units = e583.unit_rows(np.array([[1.0, 0, 0, 0], [1.0, 1.0, 0, 0], [0, 1.0, 0, 0]]))
    values = e583.similarity_scalars(units, protos, tops=(1, 50))
    h = 1 / np.sqrt(2)
    np.testing.assert_allclose(values, [1.0, (1 + h) / 3, 1.0, (1 + h) / 3])
    with pytest.raises(ValueError, match="no eligible"):
        e583.prototypes(np.ones((2, 4)), np.array([0.1, 0.5]))


def test_e583_end_to_end(world):
    out = world.out / "e583"
    aggregate = e583.run(world.config, out, world.scratch, threads=2)
    check_aggregate(aggregate, "mean_plus_prototypes")
    assert max(aggregate["mean_block_replay_max_abs_difference"].values()) <= e563.TOL
    ledger = aggregate["partitions"]
    assert len(ledger) == 6
    assert set(ledger[0]["leakage_check"]) == set(e583.SCALARS)
    assert set(ledger[0]["scalar_weights"]["mean_plus_top5"]) == {
        "high_top5",
        "low_top5",
    }
    with np.load(out / "scalars.private.npz") as data:
        fold = data["fold_1"]
        assert np.isfinite(fold[world.train]).all()
        assert np.isnan(fold[world.val]).all()


def test_e583_prototypes_ignore_the_labels_they_score(world):
    """Outer prototypes ignore held labels; inner ones ignore their own fold's labels."""
    rng = np.random.default_rng(1)
    directions = rng.normal(size=(180, WIDTH))
    dev = common.development(world.config)
    part = common.partitions(dev)[0]
    changed = dev.target.copy()
    changed[part.assess] *= -1
    np.testing.assert_array_equal(
        e583.prototypes(directions[part.fit], dev.target[part.fit]),
        e583.prototypes(directions[part.fit], changed[part.fit]),
    )
    for _, fit, held in part.inner:
        assert not set(fit) & set(held)
        changed = dev.target.copy()
        changed[held] *= -1
        np.testing.assert_array_equal(
            e583.prototypes(directions[fit], dev.target[fit]),
            e583.prototypes(directions[fit], changed[fit]),
        )


# ------------------------------------------------------------------ manifests


def walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


@pytest.mark.parametrize("experiment", sorted(JOBS))
def test_offline_manifests_are_reproducible_and_follow_the_cluster_rules(experiment):
    job = render(experiment)
    assert (ROOT / manifest_path(experiment)).read_text() == json.dumps(
        job, indent=2
    ) + "\n"
    name = job_name(experiment)
    assert job["metadata"]["name"] == name and len(name) <= 63
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    keys = {key for key, _ in walk(job)}
    assert not keys & {"activeDeadlineSeconds", "ephemeral-storage", "sizeLimit"}
    assert not any("gpu" in key.lower() for key in keys)
    assert job["spec"]["backoffLimit"] == 0
    pod = job["spec"]["template"]["spec"]
    assert pod["volumes"][1]["emptyDir"] == {}
    container = pod["containers"][0]
    assert container["resources"] == {
        "requests": {"cpu": "4", "memory": "8Gi"},
        "limits": {"cpu": "4", "memory": "8Gi"},
    }
    mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
    assert mounts[E563_ROOT]["readOnly"] and mounts[E563_ROOT]["subPath"].endswith(
        "mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210"
    )
    assert not mounts["/fit-output"].get("readOnly")
    assert not any("test" in m.get("subPath", "").split("/") for m in mounts.values())
    env = {item["name"]: item["value"] for item in container["env"]}
    assert len(env[PAYLOAD_ENV]) <= 120 * 1024
    files = json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))
    assert "scripts/ml/h1_tile_bag_common.py" in files
    assert JOBS[experiment][1].replace(".", "/") + ".py" in files
    config = json.loads(files[CONFIG_NAME])
    recorded = json.loads((ROOT / WITNESS).read_bytes())
    assert config["e563"]["manifest_sha256"] == recorded["manifest_sha256"]
    assert config["e563"]["head_sha256"] == recorded["head_sha256"]
    assert config["expected"]["grouped_oof_1428"]["auroc"] == 0.8579017264276227
    assert set(config["archive"]["uris"]) == {"train", "val"}
    assert f"/fit-output/{name}" in container["args"][0]
