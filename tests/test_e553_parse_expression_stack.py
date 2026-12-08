import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ml import run_e553_parse_expression_stack as e553
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws


def table(path, genes=("MKI67", "TOP2A", "BIRC5"), n=12, drop_q90=None, extra=None):
    rng = np.random.default_rng(0)
    columns = {"slide_id": [f"s{i}" for i in range(n)], "n_tiles": [100] * n}
    for gene in genes:
        columns[f"mean_{gene}"] = rng.normal(size=n)
        if gene != drop_q90:
            columns[f"q90_{gene}"] = rng.normal(size=n)
    columns.update(extra or {})
    pq.write_table(pa.table(columns), path)
    return path


def test_parse_column_contract_accepts_paired_gene_columns():
    genes, means, q90s = e553.parse_columns(
        ["slide_id", "n_tiles", "mean_TOP2A", "q90_TOP2A", "mean_MKI67", "q90_MKI67"]
    )
    assert genes == ["MKI67", "TOP2A"]
    assert means == ["mean_MKI67", "mean_TOP2A"]
    assert q90s == ["q90_MKI67", "q90_TOP2A"]


@pytest.mark.parametrize(
    "names",
    [
        ["n_tiles", "mean_A", "q90_A"],
        ["slide_id", "mean_A", "q90_A"],
        ["slide_id", "n_tiles", "mean_A"],
        ["slide_id", "n_tiles", "mean_A", "q90_B"],
        ["slide_id", "n_tiles", "mean_A", "q90_A", "median_A"],
        ["slide_id", "n_tiles", "mean_", "q90_"],
        ["slide_id", "n_tiles"],
        ["slide_id", "n_tiles", "mean_A", "q90_A", "mean_A"],
    ],
)
def test_parse_column_contract_rejects_bad_tables(names):
    with pytest.raises(ValueError):
        e553.parse_columns(names)


def test_load_parse_table_aligns_ids_and_reports_missing_rows(tmp_path):
    path = table(tmp_path / "p.parquet")
    ids = ["s3", "s0", "absent"]
    parse = e553.load_parse_table(path, ids)
    assert parse["present"].tolist() == [True, True, False]
    assert np.isnan(parse["all"][2]).all() and np.isfinite(parse["all"][:2]).all()
    assert parse["all"].shape == (3, 6) and parse["mean"].shape == (3, 3)
    assert parse["rows_outside_roster"] == 10


def test_load_parse_table_rejects_bad_values_and_duplicates(tmp_path):
    with pytest.raises(ValueError):
        e553.load_parse_table(
            table(tmp_path / "a.parquet", drop_q90="TOP2A"), ["s0"]
        )
    pq.write_table(
        pa.table({"slide_id": ["a", "a"], "n_tiles": [1, 1], "mean_A": [1.0, 2.0], "q90_A": [1.0, 2.0]}),
        tmp_path / "dup.parquet",
    )
    with pytest.raises(ValueError):
        e553.load_parse_table(tmp_path / "dup.parquet", ["a"])
    pq.write_table(
        pa.table({"slide_id": ["a"], "n_tiles": [1], "mean_A": [np.nan], "q90_A": [1.0]}),
        tmp_path / "nan.parquet",
    )
    with pytest.raises(ValueError):
        e553.load_parse_table(tmp_path / "nan.parquet", ["a"])


def synthetic_context(n_families=50, per_family=3, genes=4, seed=0):
    rng = np.random.default_rng(seed)
    families = np.repeat([f"2024/{i}" for i in range(n_families)], per_family)
    fold_of = {f: 1 + i % 5 for i, f in enumerate(dict.fromkeys(families))}
    folds = np.array([fold_of[f] for f in families])
    latent = rng.normal(size=len(families))
    y = np.where(latent > 0, 1, -1) * (0.05 + np.abs(latent)) * 0.3
    x = rng.normal(size=(len(families), 8))
    x[:, 0] += 2 * latent
    gene_mean = rng.normal(size=(len(families), genes)) + latent[:, None]
    full = np.column_stack([gene_mean, rng.normal(size=gene_mean.shape)])
    return {
        "y": y,
        "gram": x @ x.T,
        "folds": folds,
        "families": families,
        "density": np.abs(rng.normal(size=len(y))),
        "parse": {"all": full, "mean": gene_mean},
    }


def test_nested_scores_do_not_use_held_targets_or_other_held_features():
    ctx = synthetic_context()
    train = np.arange(len(ctx["y"]))
    plan = e553.cross_validation(train, ctx["folds"], ctx["families"], ctx["y"])
    _, fit, held = plan[0]
    base = e553.nested_scores(ctx, fit, held)
    assert {
        e553.BASE,
        e553.FCOS,
        e553.PARSE_STACK,
        e553.SIGNATURE_STACK,
        e553.PARSE_ALONE,
        e553.SIGNATURE_ALONE,
    } <= set(base)
    changed = dict(ctx)
    y = ctx["y"].copy()
    y[held] = -y[held] * 11  # held outcomes must not influence held predictions
    changed["y"] = y
    parse = {k: v.copy() for k, v in ctx["parse"].items()}
    parse["all"][held[1:]] += 9.0  # another held row's features must not matter
    parse["mean"][held[1:]] += 9.0
    changed["parse"] = parse
    after = e553.nested_scores(changed, fit, held)
    for arm, score in base.items():
        assert np.allclose(score[0], after[arm][0], atol=1e-9), arm
    # Fit-row outcomes do matter, so the check above is not vacuous.
    fit_changed = dict(ctx)
    y2 = ctx["y"].copy()
    y2[fit] = -y2[fit]
    fit_changed["y"] = y2
    flipped = e553.nested_scores(fit_changed, fit, held)
    assert not np.allclose(base[e553.BASE], flipped[e553.BASE])


def test_outer_folds_exclude_families_and_cover_training_rows_once():
    ctx = synthetic_context()
    train = np.arange(len(ctx["y"]))
    oof, plan = e553.grouped_oof(ctx, train)
    assert sorted(k for k, _, _ in plan) == [1, 2, 3, 4, 5]
    held_rows = np.sort(np.concatenate([held for _, _, held in plan]))
    assert np.array_equal(held_rows, train)
    for _, fit, held in plan:
        assert not set(ctx["families"][fit]) & set(ctx["families"][held])
    for arm, score in oof.items():
        assert np.isfinite(score).all(), arm


def test_fold_fitted_heads_use_only_fit_rows():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, 5))
    y = x[:, 0] + 0.1 * rng.normal(size=40)
    fit, held = np.arange(30), np.arange(30, 40)
    ridge = e553.parse_ridge_predict(x, y, fit, held, 10.0)
    signature = e553.signature_predict(x, y, fit, held)
    x2, y2 = x.copy(), y.copy()
    x2[held[1:]] += 5
    y2[held] = 99
    assert np.isclose(e553.parse_ridge_predict(x2, y2, fit, held, 10.0)[0], ridge[0])
    assert np.isclose(e553.signature_predict(x2, y2, fit, held)[0], signature[0])
    assert np.corrcoef(ridge, y[held])[0, 1] > 0.5
    assert np.corrcoef(signature, y[held])[0, 1] > 0.3


def test_stacker_reports_paired_contrasts_and_advancement_on_primary_cohort():
    ctx = synthetic_context(n_families=70)
    train = np.arange(len(ctx["y"]))
    oof, _ = e553.grouped_oof(ctx, train)
    result = e553.report("grouped_oof_1428", ctx["y"], ctx["families"], oof)
    key = f"{e553.PARSE_STACK}_vs_{e553.BASE}"
    assert key in result["contrasts"]
    assert "advancement" in result["contrasts"][key]
    reference = result["contrasts"][f"{e553.FCOS}_vs_{e553.BASE}"]
    assert reference["kind"] == "reference" and "advancement" not in reference
    assert set(result["standalone_intervals"]) == {e553.PARSE_ALONE, e553.SIGNATURE_ALONE}
    validation = e553.report("validation_304", ctx["y"], ctx["families"], oof)
    assert "advancement" not in validation["contrasts"][key]
    # Parse-dependent arms disappear when the table does not cover a cohort.
    ctx_no_parse = ctx | {"parse": None}
    plan = e553.cross_validation(train, ctx["folds"], ctx["families"], ctx["y"])
    scores = e553.nested_scores(ctx_no_parse, plan[0][1], plan[0][2])
    assert set(scores) == {e553.BASE, e553.FCOS}


def test_paired_draws_resample_whole_families_with_fixed_seed():
    ctx = synthetic_context()
    draws = stratified_record_draws(ctx["y"] >= 0, ctx["families"], 20, e553.SEED)
    again = stratified_record_draws(ctx["y"] >= 0, ctx["families"], 20, e553.SEED)
    assert all(np.array_equal(a, b) for a, b in zip(draws, again, strict=True))
    for draw in draws:
        families = ctx["families"][draw]
        assert all((families == f).sum() % 3 == 0 for f in set(families))
