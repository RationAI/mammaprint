"""Stack PARSE predicted-expression features on the metadata-free H-optimus-1 stacker.

All arms use nested fitting inside the original family-excluded folds. Standardization,
ridge heads and the signature score are fitted only on the rows a fold may fit. The
stacker slopes are fitted on inner out-of-fold scores, as in E492 and E542.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
)
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e551_midnight_encoder_swap import (
    DRAWS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    advancement,
    load_h1_pool,
    paired_contrast,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E553"
H1_KEY = "l1_optimus_1"
BASE = "h1_stacker_metadata_free"
FCOS = "h1_fcos_stacker_metadata_free"
PARSE_STACK = "h1_stacker_plus_parse_gene_ridge"
SIGNATURE_STACK = "h1_stacker_plus_parse_signature_score"
PARSE_ALONE = "parse_gene_ridge_alone"
SIGNATURE_ALONE = "parse_signature_score_alone_calibrated"
PRIMARY = (PARSE_STACK, SIGNATURE_STACK)
ALPHA_PRIMARY = 100.0
ALPHA_SENSITIVITY = (10.0, 1000.0)
GENE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# Recorded E542 training OOF witnesses for the metadata-free H1 stackers.
E542_REPLAY = {
    BASE: (0.8579292705720328, 0.15979033041280477, 24),
    FCOS: (0.8640421031921697, 0.15808370160291912, 27),
}
REPLAY_TOLERANCE = 1e-9


def sensitivity_arm(alpha):
    return f"exploratory_{PARSE_STACK}_alpha_{alpha:g}"


# ------------------------------------------------------------------ PARSE column contract


def parse_columns(names):
    """Validate `slide_id`, `n_tiles` and paired `mean_<SYMBOL>` / `q90_<SYMBOL>` columns."""
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate PARSE column names")
    for required in ("slide_id", "n_tiles"):
        if required not in names:
            raise ValueError(f"PARSE table lacks {required}")
    means, q90s = {}, {}
    for name in names:
        if name in ("slide_id", "n_tiles"):
            continue
        prefix, _, symbol = name.partition("_")
        if prefix not in ("mean", "q90") or not GENE.fullmatch(symbol):
            raise ValueError(f"Unexpected PARSE column {name!r}")
        (means if prefix == "mean" else q90s)[symbol] = name
    if not means or set(means) != set(q90s):
        raise ValueError("Every PARSE gene needs both a mean_ and a q90_ column")
    genes = sorted(means)
    return genes, [means[g] for g in genes], [q90s[g] for g in genes]


def load_parse_table(path, ids, sha256=None):
    """Align the per-slide PARSE table to `ids`; rows outside `ids` are never read into the matrix."""
    path = Path(path)
    if sha256 is not None:
        check_file({"path": str(path), "sha256": sha256})
    table = pq.read_table(path, use_threads=False)
    genes, mean_cols, q90_cols = parse_columns(table.column_names)
    slide_ids = table["slide_id"].to_pylist()
    if len(set(slide_ids)) != len(slide_ids) or not all(
        isinstance(s, str) and s for s in slide_ids
    ):
        raise ValueError("PARSE slide_id must be unique non-empty strings")
    position = {slide: i for i, slide in enumerate(slide_ids)}
    wanted = [position.get(slide, -1) for slide in ids]
    present = np.array([w >= 0 for w in wanted])
    values = np.full((len(ids), 2 * len(genes)), np.nan)
    if present.any():
        rows = np.array([w for w in wanted if w >= 0])
        block = np.column_stack(
            [
                np.asarray(table[c].to_numpy(zero_copy_only=False), dtype=np.float64)
                for c in (*mean_cols, *q90_cols)
            ]
        )
        values[present] = block[rows]
        tiles = np.asarray(table["n_tiles"].to_numpy(zero_copy_only=False))
        if (tiles[rows] <= 0).any() or not np.isfinite(values[present]).all():
            raise ValueError("PARSE rows need positive n_tiles and finite gene values")
    return {
        "genes": genes,
        "mean": values[:, : len(genes)],
        "all": values,
        "present": present,
        "table_rows": len(slide_ids),
        "rows_outside_roster": int(len(slide_ids) - present.sum()),
    }


# ------------------------------------------------------------------ fold-fitted heads


def standardizer(x, rows):
    mean = x[rows].mean(axis=0)
    scale = x[rows].std(axis=0)
    return mean, np.where(scale > 0, scale, 1.0)


def parse_ridge_predict(x, y, fit, held, alpha):
    """Ridge on z-scored PARSE columns; scaling and intercept come from `fit` rows only."""
    mean, scale = standardizer(x, fit)
    z = (x[fit] - mean) / scale
    y_mean = y[fit].mean()
    weights = np.linalg.solve(
        z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y[fit] - y_mean)
    )
    return ((x[held] - mean) / scale) @ weights + y_mean


def signature_predict(mean_features, y, fit, held):
    """Mean of z-scored gene means, each oriented by its covariance sign with the fit target."""
    mean, scale = standardizer(mean_features, fit)
    z_fit = (mean_features[fit] - mean) / scale
    orientation = np.where(z_fit.T @ (y[fit] - y[fit].mean()) >= 0, 1.0, -1.0)
    return (((mean_features[held] - mean) / scale) * orientation).mean(axis=1)


def stack_predict(fit_columns, held_columns, y_fit):
    """Ordinary least squares with an intercept column and the original rank check."""
    design = np.column_stack([np.ones(len(y_fit)), *fit_columns])
    weights, _, rank, _ = np.linalg.lstsq(design, y_fit, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Degenerate stacker design")
    return np.column_stack([np.ones(len(held_columns[0])), *held_columns]) @ weights


def nested_scores(ctx, fit, held):
    """Score `held` from `fit`; every learned quantity sees only `fit` rows and inner folds of it."""
    y, gram = ctx["y"], ctx["gram"]
    inner = cross_validation(fit, ctx["folds"], ctx["families"], y)
    if not np.array_equal(
        np.sort(np.concatenate([rows for _, _, rows in inner])), np.sort(fit)
    ):
        raise ValueError("Inner assessments must partition the fitting rows")
    use_parse = ctx["parse"] is not None
    use_density = bool(
        np.isfinite(ctx["density"][fit]).all() and np.isfinite(ctx["density"][held]).all()
    )
    n = len(y)
    h1_inner = np.full(n, np.nan)
    parse_inner = {a: np.full(n, np.nan) for a in (ALPHA_PRIMARY, *ALPHA_SENSITIVITY)}
    signature_inner = np.full(n, np.nan)
    for _, inner_fit, inner_held in inner:
        h1_inner[inner_held] = dual_predictions(
            gram, y, inner_fit, inner_held, (1.0,)
        )[0][:, 0]
        if use_parse:
            for alpha, store in parse_inner.items():
                store[inner_held] = parse_ridge_predict(
                    ctx["parse"]["all"], y, inner_fit, inner_held, alpha
                )
            signature_inner[inner_held] = signature_predict(
                ctx["parse"]["mean"], y, inner_fit, inner_held
            )
    h1_held = dual_predictions(gram, y, fit, held, (1.0,))[0][:, 0]
    scores = {BASE: stack_predict([h1_inner[fit]], [h1_held], y[fit])}
    if use_density:
        scores[FCOS] = stack_predict(
            [h1_inner[fit], ctx["density"][fit]], [h1_held, ctx["density"][held]], y[fit]
        )
    if use_parse:
        parse = ctx["parse"]
        parse_held = {
            a: parse_ridge_predict(parse["all"], y, fit, held, a) for a in parse_inner
        }
        signature_held = signature_predict(parse["mean"], y, fit, held)
        scores[PARSE_STACK] = stack_predict(
            [h1_inner[fit], parse_inner[ALPHA_PRIMARY][fit]],
            [h1_held, parse_held[ALPHA_PRIMARY]],
            y[fit],
        )
        scores[SIGNATURE_STACK] = stack_predict(
            [h1_inner[fit], signature_inner[fit]], [h1_held, signature_held], y[fit]
        )
        scores[PARSE_ALONE] = parse_held[ALPHA_PRIMARY]
        scores[SIGNATURE_ALONE] = stack_predict(
            [signature_inner[fit]], [signature_held], y[fit]
        )
        for alpha in ALPHA_SENSITIVITY:
            scores[sensitivity_arm(alpha)] = stack_predict(
                [h1_inner[fit], parse_inner[alpha][fit]],
                [h1_held, parse_held[alpha]],
                y[fit],
            )
    return scores


def grouped_oof(ctx, train):
    """Original five outer folds with family exclusion over the training rows."""
    plan = cross_validation(train, ctx["folds"], ctx["families"], ctx["y"])
    out = {}
    for _, fit, held in plan:
        for arm, score in nested_scores(ctx, fit, held).items():
            out.setdefault(arm, np.full(len(ctx["y"]), np.nan))[held] = score
    return {arm: score[train] for arm, score in out.items()}, plan


# ------------------------------------------------------------------ reporting


CONTRASTS = (
    (PARSE_STACK, BASE, "primary"),
    (SIGNATURE_STACK, BASE, "primary"),
    (FCOS, BASE, "reference"),
    (PARSE_STACK, FCOS, "descriptive"),
    (SIGNATURE_STACK, FCOS, "descriptive"),
    (PARSE_ALONE, BASE, "descriptive"),
    (SIGNATURE_ALONE, BASE, "descriptive"),
    *((sensitivity_arm(a), BASE, "exploratory") for a in ALPHA_SENSITIVITY),
)


def report(cohort, target, families, scores):
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    labels = target >= 0
    result = {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "arm_metrics": {arm: point_estimates(target, s) for arm, s in scores.items()},
        "standalone_intervals": {},
        "contrasts": {},
    }
    for arm in (PARSE_ALONE, SIGNATURE_ALONE):
        if arm in scores:
            auc = auc_draws(labels, scores[arm], draws)
            err = np.abs(scores[arm] - target)
            mae = np.array([err[d].mean() for d in draws])
            result["standalone_intervals"][arm] = {
                "auroc_ci": [float(q) for q in np.quantile(auc, (0.025, 0.975))],
                "index_mae_ci": [float(q) for q in np.quantile(mae, (0.025, 0.975))],
            }
    for candidate, baseline, kind in CONTRASTS:
        if candidate not in scores or baseline not in scores:
            continue
        row = paired_contrast(target, scores[candidate], scores[baseline], draws)
        row["kind"] = kind
        if kind == "primary" and cohort == "grouped_oof_1428":
            row["advancement"] = advancement(row)
        result["contrasts"][f"{candidate}_vs_{baseline}"] = row
    return result


def verify_e542_replay(target, scores):
    receipts = {}
    for arm, (auroc, mae, misses) in E542_REPLAY.items():
        points = point_estimates(target, scores[arm])
        delta = max(abs(points["auroc"] - auroc), abs(points["index_mae"] - mae))
        if delta > REPLAY_TOLERANCE or points["strong_false_highs"] != misses:
            raise ValueError(f"The {arm} replay failed its recorded E542 witness")
        receipts[arm] = {"max_abs_difference": delta, "strong_high_risk_misses": misses}
    return receipts


# ------------------------------------------------------------------ run


def build_context(config, work):
    from scripts.ml import run_e492_nested_optimus_mitosis as e492
    from scripts.ml.assemble_e492_train_inputs import LOCK_SHA
    from scripts.ml.run_e492_protected_fit import build_fit_inputs

    from preprocessing.slide_statistics import load_membership

    data, lock_sha = e492.load_inputs(build_fit_inputs(config, work))
    if lock_sha != LOCK_SHA:
        raise ValueError("Bound data differs from E492")
    roster = load_reference_roster(config)
    if roster is None or config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Supply the pinned development roster")
    pool = load_h1_pool(config["e90_pool"], roster, ROSTER_SHA256)
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    order = np.argsort(np.array(pool["order"]), kind="stable")
    h1 = pool["features"][order]
    if not (
        np.array_equal(ids[train], data.ids)
        and np.array_equal(h1[train], data.features[H1_KEY])
    ):
        raise ValueError("The E90 pool and the E492 training bundle disagree")
    records = np.array([roster[s]["record_num"] for s in ids])
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    if not np.array_equal(target[train], data.target):
        raise ValueError("Mapping targets differ from the E492 bundle")
    density = np.full(len(ids), np.nan)
    density[train] = np.log1p(data.density.astype(float))
    parse = load_parse_table(
        config["parse_table"]["path"], ids, config["parse_table"].get("sha256")
    )
    if not parse["present"][train].all():
        raise ValueError("The PARSE table must cover all 1,428 training slides")
    parse_val = bool(parse["present"][val].all())
    x = h1.astype(np.float64)
    ctx = {
        "y": target,
        "gram": x @ x.T,
        "folds": np.array([roster[s]["fold"] for s in ids]),
        "families": np.array([canonical_family(r) for r in records]),
        "density": density,
        "parse": parse,
    }
    return ctx, train, val, parse_val, {"lock_sha256": lock_sha}


def run(config, scratch):
    with TemporaryDirectory(prefix="e553-inputs-", dir=scratch) as work:
        ctx, train, val, parse_val, provenance = build_context(config, Path(work))
        with threadpool_limits(limits=4, user_api="blas"):
            oof, plan = grouped_oof(ctx, train)
            replay = verify_e542_replay(ctx["y"][train], oof)
            cohorts = {
                "grouped_oof_1428": report(
                    "grouped_oof_1428", ctx["y"][train], ctx["families"][train], oof
                )
            }
            final_fit = purged_indices(ctx["families"], train, val)
            validation_ctx = ctx if parse_val else ctx | {"parse": None}
            held_scores = nested_scores(validation_ctx, final_fit, val)
            cohorts["validation_304"] = report(
                "validation_304", ctx["y"][val], ctx["families"][val], held_scores
            )
    return {
        "experiment": EXPERIMENT,
        "baseline": "E542 metadata-free H-optimus-1 stacker",
        "parse_genes": ctx["parse"]["genes"],
        "parse_table_rows": ctx["parse"]["table_rows"],
        "parse_rows_outside_development_roster": ctx["parse"]["rows_outside_roster"],
        "parse_validation_coverage": "complete" if parse_val else "incomplete_skipped",
        "fcos_validation": "not_available_training_only_feature",
        "e542_replay": replay,
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "archive_inputs": [],
        "test_inputs": [],
        "primary_cohort": "grouped_oof_1428",
        "outer_folds": [int(k) for k, _, _ in plan],
        "input_provenance": provenance,
        "cohorts": cohorts,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        report_ = run(json.loads(args.config.read_bytes()), args.scratch)
        print(json.dumps(report_, allow_nan=False, sort_keys=True), flush=True)
    except OSError as exc:
        parser.exit(1, f"E553 storage access failed with errno {exc.errno}\n")
    except (ValueError, KeyError, TypeError, AttributeError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"E553 invalid input, replay, fit or evaluation: {exc}\n")


if __name__ == "__main__":
    main()
