import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ml import render_e551_midnight_encoder_swap_job as renderer
from scripts.ml import run_e551_midnight_encoder_swap as e551


def synthetic(n_families=40, per_family=3, seed=0):
    rng = np.random.default_rng(seed)
    families = np.repeat([f"2024/{i}" for i in range(n_families)], per_family)
    # Original folds are assigned by family, as in the frozen roster.
    fold_by_family = {f: 1 + i % 5 for i, f in enumerate(dict.fromkeys(families))}
    folds = np.array([fold_by_family[f] for f in families])
    latent = rng.normal(size=len(families))
    target = np.where(latent > 0, 1, -1) * (0.05 + np.abs(latent)) * 0.3
    x = rng.normal(size=(len(families), 6))
    x[:, 0] += 3 * latent
    return families, folds, target, x


def test_fold_partitions_never_split_a_family_and_cover_every_row():
    families, folds, target, _ = synthetic()
    plan = e551.fold_partitions(families, folds, target)
    assert sorted(k for k, _, _ in plan) == [1, 2, 3, 4, 5]
    seen = np.sort(np.concatenate([held for _, _, held in plan]))
    assert np.array_equal(seen, np.arange(len(target)))
    for fold, fit, held in plan:
        assert not set(families[fit]) & set(families[held])
        assert set(folds[held]) == {fold}
        assert fold not in set(folds[fit])


def test_oof_scores_do_not_depend_on_held_targets():
    # Changing a held fold's targets must not change that fold's own OOF scores.
    families, folds, target, x = synthetic()
    gram = x @ x.T
    base = e551.grouped_oof(gram, target, families, folds)
    changed = target.copy()
    changed[folds == 3] = -changed[folds == 3] * 7
    again = e551.grouped_oof(gram, changed, families, folds)
    assert np.allclose(base[folds == 3], again[folds == 3], atol=1e-10)
    assert not np.allclose(base[folds != 3], again[folds != 3])


def test_transport_partitions_purge_shared_families():
    families, _, _, _ = synthetic()
    n = len(families)
    formats = np.where(np.arange(n) % 7 == 0, "tiff", "mrxs").astype("<U4")
    years = np.where(np.arange(n) % 5 < 2, 2025, 2024).astype("<i8")
    parts = e551.cohort_partitions(families, formats, years, production=False)
    for fit, held in parts.values():
        assert fit.size and held.size
        assert not set(families[fit]) & set(families[held])
    fit, held = parts["mrxs_fit_tiff_230"]
    assert set(formats[fit]) == {"mrxs"} and set(formats[held]) == {"tiff"}
    fit, held = parts["accession_2025_581"]
    assert set(years[fit]) <= {2023, 2024} and set(years[held]) == {2025}
    with pytest.raises(ValueError, match="Locked transport"):
        e551.cohort_partitions(families, formats, years)


def test_years_come_from_the_family_prefix():
    assert e551.years_from_families(np.array(["2023/17", "2026/4"])).tolist() == [
        2023,
        2026,
    ]


def test_paired_bootstrap_is_zero_for_identical_scores_and_positive_for_better():
    families, _, target, _ = synthetic(n_families=60)
    noise = np.random.default_rng(1).normal(size=len(target))
    good = target + 0.01 * noise
    bad = target + 0.5 * noise
    draws = e551.stratified_record_draws(target >= 0, families, 200, e551.SEED)
    same = e551.paired_contrast(target, good, good, draws)
    assert same["delta_auroc"] == 0 and same["delta_auroc_ci"] == [0.0, 0.0]
    assert same["delta_index_mae_ci"] == [0.0, 0.0]
    better = e551.paired_contrast(target, good, bad, draws)
    assert better["delta_auroc"] > 0
    assert better["delta_index_mae"] < 0 and better["delta_index_mae_ci"][1] < 0
    assert (
        better["delta_auroc_ci"][0]
        <= better["delta_auroc"]
        <= better["delta_auroc_ci"][1]
    )
    # Same seed, same draws: reproducible.
    again = e551.stratified_record_draws(target >= 0, families, 200, e551.SEED)
    assert all(np.array_equal(a, b) for a, b in zip(draws, again, strict=True))
    # Draws resample whole families.
    for draw in draws[:20]:
        counts = {f: (families[draw] == f).sum() for f in set(families[draw])}
        assert all(c % 3 == 0 for c in counts.values())


def test_strong_high_risk_miss_accounting():
    target = np.array([-0.5, -0.4, -0.1, 0.4, 0.5, -0.35])
    baseline = np.array([-1.0, 1.0, -1.0, 1.0, 1.0, 1.0])
    candidate = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0])
    draws = [np.arange(6)]
    row = e551.paired_contrast(target, candidate, baseline, draws)
    assert row["strong_high_risk_eligible"] == 3
    assert row["strong_high_risk_misses_baseline"] == 2
    assert row["strong_high_risk_misses_candidate"] == 2
    assert row["strong_high_risk_introduced"] == 1
    assert row["strong_high_risk_corrected"] == 1
    assert row["strong_low_risk_misses_candidate"] == 1


def test_advancement_requires_gain_lower_bound_and_mae():
    row = {
        "delta_auroc": 0.006,
        "delta_auroc_ci": [0.001, 0.011],
        "delta_index_mae_ci": [-0.004, -0.0001],
        "strong_high_risk_misses_candidate": 25,
        "strong_high_risk_misses_baseline": 24,
    }
    result = e551.advancement(row)
    assert result["passes"] and result["strong_high_risk_net_increase_flag"]
    assert not e551.advancement(row | {"delta_auroc": 0.004})["passes"]
    assert not e551.advancement(row | {"delta_auroc_ci": [-0.001, 0.01]})["passes"]
    assert not e551.advancement(row | {"delta_index_mae_ci": [-0.004, 0.0003]})[
        "passes"
    ]


def test_embedding_schema_contract():
    ok = pa.schema(
        [
            ("x", pa.int64()),
            ("y", pa.int64()),
            ("embedding", pa.list_(pa.float32(), 3072)),
        ]
    )
    e551.check_embedding_schema(ok, 3072)
    with pytest.raises(ValueError):
        e551.check_embedding_schema(ok, 1536)
    wrong_type = pa.schema(
        [("x", pa.int64()), ("y", pa.int64()), ("embedding", pa.list_(pa.float64()))]
    )
    with pytest.raises(ValueError):
        e551.check_embedding_schema(wrong_type, 3072)
    missing = pa.schema([("x", pa.int64()), ("embedding", pa.list_(pa.float32()))])
    with pytest.raises(ValueError):
        e551.check_embedding_schema(missing, 3072)


def test_coordinate_digest_ignores_tile_order_but_not_membership():
    xy = np.array([[0, 224], [224, 0], [448, 224]], dtype=np.int64)
    one, two, three = (e551.CoordinateDigest() for _ in range(3))
    one.update(xy)
    two.update(xy[::-1])
    three.update(xy[:2])
    assert one.hexdigest() == two.hexdigest() != three.hexdigest()
    manual = hashlib.sha256()
    manual.update(np.asarray((len(xy),), dtype="<i8").tobytes())
    manual.update(xy[np.lexsort((xy[:, 1], xy[:, 0]))].astype("<i8").tobytes())
    assert one.hexdigest() == manual.hexdigest()


def test_bag_mean_uses_native_strict_residual90(tmp_path):
    parquet = tmp_path / "bag.parquet"
    table = pa.table(
        {
            "x": [0, 224, 448, 672],
            "y": [224, 0, 0, 224],
            "embedding": pa.array(
                [[50, 50], [1, 3], [3, 5], [90, 90]], type=pa.list_(pa.float32(), 2)
            ),
            "residual_overlap": [0.90, np.nextafter(0.90, 1.0), 0.94, 0.88],
        }
    )
    pq.write_table(table, parquet)
    xy, mean = e551.bag_mean(parquet, 2)
    np.testing.assert_array_equal(xy, [[224, 0], [448, 0]])
    np.testing.assert_array_equal(mean, [2, 4])
    pq.write_table(
        table.set_column(
            3, "residual_overlap", pa.array([0.95] * 4, type=pa.float32())
        ),
        parquet,
    )
    with pytest.raises(ValueError, match="float64 residual_overlap"):
        e551.bag_mean(parquet, 2)


def test_e563_pool_requires_its_manifest_and_exact_order(tmp_path):
    pool, manifest = (
        tmp_path / name for name in (e551.E563_POOL_NAME, "manifest.json")
    )
    ids = np.array(["a", "b"])
    features = np.zeros((2, e551.H1_WIDTH), np.float32)
    np.savez(pool, slide_ids=ids, counts=[10, 20], features=features)
    manifest.write_text(
        json.dumps(
            {
                "experiment": "E563",
                "roster_sha256": "roster",
                "mapping_sha256": "mapping",
                "artifacts": {pool.name: e551.file_digest(pool)},
            }
        )
    )
    spec = {
        "path": pool,
        "manifest": {"path": manifest, "sha256": e551.file_digest(manifest)},
    }
    read_features, counts = e551.load_e563_pool(spec, ids, "mapping", "roster")
    np.testing.assert_array_equal(read_features, features)
    np.testing.assert_array_equal(counts, [10, 20])
    with pytest.raises(ValueError, match="exact roster"):
        e551.load_e563_pool(spec, ids[::-1], "mapping", "roster")
    np.savez(pool, slide_ids=ids, counts=[10, 20], features=features + 1)
    with pytest.raises(ValueError, match="Checksum"):
        e551.load_e563_pool(spec, ids, "mapping", "roster")


def test_require_published_needs_both_verified_cards(monkeypatch):
    def card_uris(arm):
        run = "a" * 32 if arm == e551.ARMS[0] else "<run_id>"
        return {
            split: f"mlflow-artifacts:/3/{run}/artifacts/{arm}_{split}"
            for split in e551.SPLIT_COUNTS
        }, None

    monkeypatch.setattr(renderer, "card_uris", card_uris)
    draft = renderer.render()
    assert (
        draft["metadata"]["annotations"][renderer.PREFIX + "input-cards-published"]
        == "false"
    )
    with pytest.raises(ValueError, match="midnight_12k_spectra"):
        renderer.render(require_published=True)


def test_unpublished_or_test_archive_uris_are_refused():
    roster = {"a": {"split": "train"}}
    for uri in (
        "mlflow-artifacts:/3/<run_id>/artifacts/l1_midnight_embed_train",
        "mlflow-artifacts:/3/" + "a" * 32 + "/artifacts/test/l1_embed_train",
    ):
        spec = {"uris": {"train": uri, "val": uri.replace("train", "val")}}
        with pytest.raises(ValueError, match="URI"):
            e551.open_archives(spec, roster)


def test_score_cohorts_and_report_run_end_to_end_on_synthetic_slides():
    families, folds, target, x = synthetic(n_families=60)
    n = len(families)
    split = np.where(np.isin(folds, (1, 2)) & (np.arange(n) % 2 == 0), "val", "train")
    # Keep validation families disjoint from training families except where purged.
    train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    formats = np.where(np.arange(len(train)) % 9 == 0, "tiff", "mrxs").astype("<U4")
    years = np.where(np.arange(len(train)) % 4 < 1, 2025, 2024).astype("<i8")
    parts = e551.cohort_partitions(families[train], formats, years, production=False)
    gram = x @ x.T
    scores = e551.score_cohorts(gram, target, families, folds, train, val, parts)
    assert set(scores) == set(e551.COHORTS)
    assert scores["grouped_oof_1428"].shape == (len(train),)
    assert scores["validation_304"].shape == (len(val),)
    for name, (_, held) in parts.items():
        assert scores[name].shape == held.shape
    y, fam = e551.cohort_context("validation_304", target, families, train, val, parts)
    noisy = scores["validation_304"] + np.random.default_rng(3).normal(size=len(val))
    report = e551.report_cohort(
        "validation_304",
        y,
        fam,
        {e551.BASELINE: scores["validation_304"], "midnight_12k": noisy},
        primary_arms=("midnight_12k",),
    )
    assert "midnight_12k_vs_h_optimus_1" in report["contrasts"]
    assert "advancement" not in report["contrasts"]["midnight_12k_vs_h_optimus_1"]
