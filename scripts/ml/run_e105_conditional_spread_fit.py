"""Compile family-safe assay/pupil projections and fit E105's fixed scalar arms."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import check_file, load_l2
from scripts.ml.run_l1_or_validation import load_cohorts
from scripts.ml.run_l2_cm5_compartment_summary import (
    STAGE_TWO_ALPHA,
    blas_configuration,
    strong_counts,
)
from scripts.ml.run_l2_cm5_mutils_context import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family, json_lock, publish
from scripts.ml.run_l2_cm5_mutils_til_context import evaluate
from scripts.ml.run_l2_cm5_soft_sign import ALPHA, base_heads


LOCKED_E67_SHA = "40a9c25a9bddc931dfd726b52775add2d99a913d26bce7d6cacfc8e2249d6190"
LOCKED_E67_PRED_SHA = "7472c5f5638ae6bdec2616999d25ee66fac884f12f3d52eb861689cf00ef828d"
SHAMS = ("sham_20261205", "sham_20261206", "sham_20261207")
FEATURES = (
    "base_score",
    "pupil_mean",
    "pupil_sd",
    "total_spread",
    "covariance",
    "conditional_spread",
    *SHAMS,
)
RAW, CAL, BASELINE, REAL = (
    "l2_cm5",
    "calibrated_mean",
    "composition_spread_covariance",
    "conditional_spread",
)
BASE_COLUMNS = tuple(range(5))
ARMS = {
    CAL: (0,),
    BASELINE: BASE_COLUMNS,
    REAL: (*BASE_COLUMNS, 5),
    **{name: (*BASE_COLUMNS, FEATURES.index(name)) for name in SHAMS},
}
PAIRS = ((REAL, BASELINE), *((REAL, name) for name in SHAMS), (BASELINE, CAL))


@dataclass(frozen=True)
class Projection:
    name: str
    source: np.ndarray
    held: np.ndarray
    forbidden: np.ndarray


@dataclass(frozen=True)
class Context:
    outer: Projection
    inner: tuple[Projection, ...]


@dataclass(frozen=True)
class Cohort:
    slides: np.ndarray
    splits: np.ndarray
    folds: np.ndarray
    records: np.ndarray
    families: np.ndarray
    labels: np.ndarray


def build_plan(cohort):
    train = np.flatnonzero(cohort.splits == "train")
    archive = np.flatnonzero(cohort.splits == "val")
    if len(train) + len(archive) != len(cohort.slides) or np.any(
        cohort.folds[archive] != 0
    ):
        raise ValueError("Only frozen training/archived-validation rows are supported")
    training = reference_training_folds(cohort.labels[train], cohort.folds[train], 5)
    assessments = [
        (f"o{i}", train[fit], train[held]) for i, (fit, held) in enumerate(training, 1)
    ]
    assessments.append(("a", train, archive))
    contexts = []
    for name, candidates, held in assessments:
        exterior = np.unique(cohort.families[held])
        fit = candidates[~np.isin(cohort.families[candidates], exterior)]
        inner = []
        for fold in np.unique(cohort.folds[fit]):
            same_fold = cohort.folds[fit] == fold
            inner_held = fit[same_fold]
            excluded = np.union1d(exterior, cohort.families[inner_held])
            possible = fit[~same_fold]
            inner_fit = possible[~np.isin(cohort.families[possible], excluded)]
            inner.append(Projection(f"{name}_i{fold}", inner_fit, inner_held, excluded))
        contexts.append(Context(Projection(name, fit, held, exterior), tuple(inner)))
    for part in projections(contexts):
        if (
            not len(part.source)
            or not len(part.held)
            or np.any(cohort.splits[part.source] != "train")
            or np.isin(cohort.families[part.source], part.forbidden).any()
            or not np.isin(cohort.families[part.held], part.forbidden).all()
        ):
            raise ValueError(f"Invalid family assessment boundary for {part.name}")
    return tuple(contexts)


def projections(contexts):
    return tuple(ctx.outer for ctx in contexts) + tuple(
        p for ctx in contexts for p in ctx.inner
    )


def allowed_rows(cohort, plan):
    allowed = np.zeros((len(cohort.slides), len(plan)), dtype=bool)
    for column, part in enumerate(plan):
        allowed[part.held, column] = True
    return allowed


def pupil_direction(tile_x, tile_y):
    """Use E67's centered dual ridge with fixed alpha one and free intercept."""
    center = tile_x.mean(axis=0)
    centered = tile_x - center
    system = centered @ centered.T
    system.flat[:: len(system) + 1] += 1.0
    mean = tile_y.mean()
    w = centered.T @ cho_solve(
        cho_factor(system, check_finite=False), tile_y - mean, check_finite=False
    )
    return w, mean - center @ w


def index_sha(rows):
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def compile_heads(cohort, contexts, means, counts, teachers):
    tile_x, tile_y, tile_family = teachers
    if (
        means.shape != (len(cohort.slides), tile_x.shape[1])
        or counts.shape != cohort.slides.shape
        or tile_y.shape != tile_family.shape
        or tile_x.shape[0] != len(tile_y)
        or not np.isfinite(tile_x).all()
        or not np.isfinite(means).all()
        or not np.isfinite(tile_y).all()
        or not ((tile_y >= 0) & (tile_y <= 1)).all()
        or counts.dtype.kind not in "iu"
        or (counts <= 0).any()
    ):
        raise ValueError("Nonfinite or incompatible CM5 and teacher input arrays")
    gram = means @ means.T
    plan = projections(contexts)
    assay_w, pupil_w, assay_b, pupil_b, rows = [], [], [], [], []
    for part in plan:
        eligible = np.flatnonzero(~np.isin(tile_family, part.forbidden))
        if len(eligible) < 20:
            raise ValueError(
                f"Fewer than 20 morphology training fields for {part.name}"
            )
        w, b = base_heads(means, gram, cohort.labels[:, None], part.source)
        pw, pb = pupil_direction(tile_x[eligible], tile_y[eligible])
        assay_w.append(w[:, 0])
        assay_b.append(b[0])
        pupil_w.append(pw)
        pupil_b.append(pb)
        rows.append(
            {
                "head": part.name,
                "assay_fitting_slides": len(part.source),
                "assay_assessment_slides": len(part.held),
                "forbidden_families": len(part.forbidden),
                "eligible_morphology_fields": len(eligible),
                "assay_fitting_index_sha256": index_sha(part.source),
                "assay_assessment_index_sha256": index_sha(part.held),
                "morphology_fitting_index_sha256": index_sha(eligible),
            }
        )
    result = {
        "slide_ids": cohort.slides,
        "splits": cohort.splits,
        "folds": cohort.folds,
        "counts": counts,
        "mean_reference": means.astype(np.float32),
        "head_names": np.array([part.name for part in plan]),
        "assay_w": np.stack(assay_w),
        "pupil_w": np.stack(pupil_w),
        "assay_b": np.array(assay_b),
        "pupil_b": np.array(pupil_b),
        "allowed": allowed_rows(cohort, plan),
    }
    return result, rows


def read_npz(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def validate_pooled(data, bundle):
    for key in ("slide_ids", "splits", "folds", "head_names", "counts", "allowed"):
        np.testing.assert_array_equal(
            data[key], bundle[key], err_msg=f"Pool differs on {key}"
        )
    np.testing.assert_array_equal(data["feature_names"], FEATURES)
    allowed = bundle["allowed"]
    values = data["features"]
    if (
        values.shape != (*allowed.shape, len(FEATURES))
        or values.dtype != np.float64
        or not np.isfinite(values[allowed]).all()
        or not np.isnan(values[~allowed]).all()
        or (values[allowed][:, [2, 3]] < 0).any()
    ):
        raise ValueError(
            "Pool is missing allowed projections, exposes other rows, or has invalid spread"
        )
    expected = raw_assay_scores(bundle)
    np.testing.assert_allclose(
        values[:, :, 0][allowed], expected[allowed], rtol=0, atol=1e-11
    )
    return float(np.max(np.abs(values[:, :, 0][allowed] - expected[allowed])))


def raw_assay_scores(bundle):
    return (
        bundle["mean_reference"].astype(np.float64) @ bundle["assay_w"].T
        + bundle["assay_b"]
    )


def crossfit_feature_rows(ctx, values, names):
    positions = np.searchsorted(
        ctx.outer.source, np.concatenate([p.held for p in ctx.inner])
    )
    if not np.array_equal(np.sort(positions), np.arange(len(ctx.outer.source))):
        raise ValueError(f"Incomplete inner coverage for {ctx.outer.name}")
    train = np.empty((len(positions), values.shape[2]))
    train[positions] = np.concatenate(
        [values[p.held, names[p.name]] for p in ctx.inner]
    )
    return train, values[ctx.outer.held, names[ctx.outer.name]]


def fit_scalar_arms(training, held, y):
    center, stdev = training.mean(axis=0), training.std(axis=0)
    if (
        not np.isfinite(training).all()
        or not np.isfinite(held).all()
        or (stdev < 1e-12).any()
    ):
        raise ValueError(
            "A prescribed scalar has missing rows or no usable training variation"
        )
    z0, z1 = (training - center) / stdev, (held - center) / stdev
    scores = {RAW: held[:, 0]}
    coefficients = []
    for arm, columns in ARMS.items():
        w, b = ridge_path(z0[:, columns], y, (STAGE_TWO_ALPHA,))
        scores[arm] = (z1[:, columns] @ w + b)[:, 0]
        coefficients.extend(
            {
                "arm": arm,
                "feature": FEATURES[col],
                "fit_center": float(center[col]),
                "fit_stdev": float(stdev[col]),
                "standardized_coefficient": float(w[j, 0]),
            }
            for j, col in enumerate(columns)
        )
    return scores, coefficients


def fit_contexts(cohort, contexts, values, names):
    scores = {arm: np.full(len(cohort.slides), np.nan) for arm in (RAW, *ARMS)}
    projections_by_name = {str(name): col for col, name in enumerate(names)}
    scopes, coefficients = [], []
    for ctx in contexts:
        name, fit, held = ctx.outer.name, ctx.outer.source, ctx.outer.held
        train_features, held_features = crossfit_feature_rows(
            ctx, values, projections_by_name
        )
        prediction, rows = fit_scalar_arms(
            train_features, held_features, cohort.labels[fit]
        )
        for arm, values_by_arm in prediction.items():
            if np.isfinite(scores[arm][held]).any():
                raise ValueError("Duplicate held predictions")
            scores[arm][held] = values_by_arm
        scope = "archived_val" if name == "a" else f"train_fold_{name[1:]}"
        scopes.append((scope, cohort.labels[held], cohort.families[held], prediction))
        coefficients.extend({"scope": scope, **row} for row in rows)
    if any(not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Incomplete grouped assessment predictions")
    train = cohort.splits == "train"
    scopes.append(
        (
            "train_oof",
            cohort.labels[train],
            cohort.families[train],
            {a: v[train] for a, v in scores.items()},
        )
    )
    return scores, scopes, coefficients


def prior_parity(path, cohort, scores):
    check_file({"path": str(path), "sha256": LOCKED_E67_PRED_SHA})
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for key, actual in (
        ("slide_id", cohort.slides),
        ("split", cohort.splits),
        ("record_num", cohort.records),
    ):
        np.testing.assert_array_equal(actual, [r[key] for r in rows])
    np.testing.assert_array_equal(cohort.folds, [int(r["fold"]) for r in rows])
    np.testing.assert_array_equal(cohort.labels, [float(r["target"]) for r in rows])
    diff = {}
    for name in (RAW, CAL):
        expected = np.array([float(row[name]) for row in rows])
        np.testing.assert_allclose(scores[name], expected, rtol=0, atol=1e-11)
        diff[name] = float(np.max(np.abs(scores[name] - expected)))
    return diff


def load_cohort(path):
    check_file({"path": str(path), "sha256": LOCKED_E67_SHA})
    files = json.loads(path.read_bytes())["files"]
    base = json_lock(files["base_lock"])
    roster = load_reference_roster(base)
    cohorts = load_cohorts(base, roster)
    counts = tuple(len(cohorts[s].slides) for s in ("train", "val"))
    if counts != (1428, 304):
        raise ValueError("Frozen development cohort size differs")
    slides = np.array(cohorts["train"].slides + cohorts["val"].slides)
    records = np.r_[cohorts["train"].records, cohorts["val"].records]
    groups = np.array([canonical_family(s) for s in records])
    labels = np.r_[cohorts["train"].target, cohorts["val"].target]
    return (
        base,
        files,
        roster,
        Cohort(
            slides,
            np.repeat(("train", "val"), counts),
            np.array([roster[s]["fold"] for s in slides]),
            records,
            groups,
            labels,
        ),
    )


def load_teachers(files, roster):
    for name in (
        "e11_tile_ledger",
        "teacher_embeddings",
        "mutils_targets",
        "beetle_targets",
    ):
        check_file(files[name])
    worker = check_file(files["worker"])
    spec = importlib.util.spec_from_file_location("e67_locked_worker", worker)
    e67 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e67)
    x, y, families, evidence = e67.teacher_data(files, roster)
    return (x, y[:, 1], families), evidence


def compile_command(args, base, files, roster, cohort, contexts):
    x, counts = load_l2(
        base["l2_cm5_cache"],
        cohort.slides,
        cohort.records,
        cohort.labels,
        cohort.splits,
        base["embedding_width"],
    )
    if int(counts.sum()) != 13_758_132:
        raise ValueError("Frozen development tile total differs")
    teachers, teacher_qa = load_teachers(files, roster)
    bundle, rows = compile_heads(cohort, contexts, x, counts, teachers)
    expect = raw_assay_scores(bundle)
    names = {str(name): col for col, name in enumerate(bundle["head_names"])}
    scores = {key: np.full(len(cohort.slides), np.nan) for key in (RAW, CAL)}
    for ctx in contexts:
        train, held = crossfit_feature_rows(ctx, expect[:, :, None], names)
        center, scale = train.mean(axis=0), train.std(axis=0)
        w, b = ridge_path(
            (train - center) / scale,
            cohort.labels[ctx.outer.source],
            (STAGE_TWO_ALPHA,),
        )
        scores[RAW][ctx.outer.held] = held[:, 0]
        scores[CAL][ctx.outer.held] = (((held - center) / scale) @ w + b)[:, 0]
    parity = prior_parity(args.prior_predictions, cohort, scores)
    with np.load(
        check_file(files["e66_broad_head_qa_only"]), allow_pickle=False
    ) as frozen:
        archive = names["a"]
        np.testing.assert_allclose(
            bundle["pupil_w"][archive], frozen["weights"], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            bundle["pupil_b"][archive], frozen["intercept"], atol=1e-12, rtol=0
        )
        teacher_qa["archive_pupil_max_abs_parity_error"] = float(
            max(
                abs(bundle["pupil_b"][archive] - frozen["intercept"]),
                np.max(np.abs(bundle["pupil_w"][archive] - frozen["weights"])),
            )
        )

    def write(stage):
        np.savez(stage / "heads.npz", **bundle)
        write_rows(stage / "head_fold_audit.csv", rows)

    publish(
        args.output,
        {
            "experiment": "E105",
            "stage": "projection_compile_only",
            "heads": len(rows),
            "e67_input_lock_sha256": LOCKED_E67_SHA,
            "prior_predictions_sha256": LOCKED_E67_PRED_SHA,
            "worker_sha256": file_digest(Path(__file__)),
            "roster_sha256": base["reference_roster"]["sha256"],
            "archive_l2_mean_cache_sha256": base["l2_cm5_cache"]["sha256"],
            "train_slides": 1428,
            "archived_val_slides": 304,
            "total_tiles": int(counts.sum()),
            "allowed_projection_pairs": int(bundle["allowed"].sum()),
            "excluded_cross_split_assay_relatives": 1428
            - len(contexts[-1].outer.source),
            "prior_numeric_max_abs_errors": parity,
            "teacher_qa": teacher_qa,
            "numpy": np.__version__,
            "npz_key_order": list(bundle),
            "head_arrays": {
                key: {
                    "shape": value.shape,
                    "dtype": value.dtype.str,
                    "c_order_data_sha256": hashlib.sha256(
                        value.tobytes(order="C")
                    ).hexdigest(),
                }
                for key, value in bundle.items()
            },
            "morphology_input_hashes": {
                key: files[key]["sha256"]
                for key in (
                    "teacher_embeddings",
                    "beetle_targets",
                    "e11_tile_ledger",
                    "mutils_targets",
                )
            },
            "test_read": False,
            "full_bag_stream_run": False,
        },
        write,
    )


def strong_changes(scopes):
    rows = []
    for scope, y, _, scores in scopes:
        if scope not in {"train_oof", "archived_val"}:
            continue
        signs = y >= 0
        strong = np.abs(y) >= 0.30
        for candidate, reference in PAIRS:
            new = (scores[candidate] >= 0) == signs
            old = (scores[reference] >= 0) == signs
            for name, direction in (("A", signs), ("B", ~signs)):
                eligible = strong & direction
                rows.append(
                    {
                        "scope": scope,
                        "candidate": candidate,
                        "reference": reference,
                        "strong_sign": name,
                        "eligible": int(eligible.sum()),
                        "corrected": int((eligible & new & ~old).sum()),
                        "introduced": int((eligible & ~new & old).sum()),
                    }
                )
    return rows


def fit_command(args, cohort, contexts):
    manifest_path = check_file(
        {"path": str(args.pool_manifest), "sha256": args.pool_manifest_sha256}
    )
    manifest = json.loads(manifest_path.read_bytes())
    compile_manifest_path = check_file(
        {"path": str(args.head_plan_manifest), "sha256": args.head_plan_manifest_sha256}
    )
    compile_manifest = json.loads(compile_manifest_path.read_bytes())
    if compile_manifest["artifacts"]["heads.npz"] != manifest["head_sha256"]:
        raise ValueError("Pool was generated with a different projection bank")
    head_path = check_file({"path": str(args.heads), "sha256": manifest["head_sha256"]})
    pool_path = check_file(
        {"path": str(args.pooled), "sha256": manifest["pooled_sha256"]}
    )
    bundle, data = read_npz(head_path), read_npz(pool_path)
    plan = projections(contexts)
    for key, expected in (
        ("slide_ids", cohort.slides),
        ("splits", cohort.splits),
        ("folds", cohort.folds),
        ("head_names", [p.name for p in plan]),
        ("allowed", allowed_rows(cohort, plan)),
    ):
        np.testing.assert_array_equal(
            bundle[key], expected, err_msg=f"Invalid frozen plan {key}"
        )
    if (
        manifest["admitted_slides"] != len(cohort.slides)
        or manifest["embedding_rows"] != 13_758_132
        or manifest["allowed_projection_pairs"] != int(bundle["allowed"].sum())
        or int(bundle["counts"].sum()) != manifest["embedding_rows"]
    ):
        raise ValueError("Pool coverage differs from frozen plan")
    pool_parity = validate_pooled(data, bundle)
    # Validate canonical metadata and all base predictions before reading any result.
    scores, scopes, coefficients = fit_contexts(
        cohort, contexts, data["features"], bundle["head_names"]
    )
    prior = prior_parity(args.prior_predictions, cohort, scores)
    metrics, comparisons = evaluate(scopes, PAIRS)
    strong = [
        row
        for scope, y, _, prediction in scopes
        if scope in {"train_oof", "archived_val"}
        for row in strong_counts(scope, y, prediction)
    ]

    def write(stage):
        for name, rows in (
            ("metrics", metrics),
            ("comparisons", comparisons),
            ("strong", strong),
            ("strong_changes", strong_changes(scopes)),
            ("coefficients", coefficients),
        ):
            write_rows(stage / f"{name}.csv", rows)
        np.savez_compressed(
            stage / "predictions.private.npz",
            slides=cohort.slides,
            splits=cohort.splits,
            labels=cohort.labels,
            **scores,
        )

    publish(
        args.output,
        {
            "experiment": "E105",
            "stage": "fixed_head_fit",
            "worker_sha256": file_digest(Path(__file__)),
            "e67_input_lock_sha256": LOCKED_E67_SHA,
            "pool_manifest_sha256": args.pool_manifest_sha256,
            "head_plan_manifest_sha256": args.head_plan_manifest_sha256,
            "pool_source_lock_sha256": manifest["source_lock_sha256"],
            "head_sha256": manifest["head_sha256"],
            "pooled_sha256": manifest["pooled_sha256"],
            "prior_numeric_max_abs_errors": prior,
            "pool_base_score_max_abs_error": pool_parity,
            "stage_one_alpha": ALPHA,
            "pupil_alpha": 1,
            "stage_two_alpha": STAGE_TWO_ALPHA,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "primary_scope": "train_oof",
            "primary_comparison": PAIRS[0],
            "archive_scope": "retrospective_only",
            "test_read": False,
        },
        write,
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    for name in ("compile", "fit"):
        command = subparsers.add_parser(name)
        command.add_argument("--e67-inputs", type=Path, required=True)
        command.add_argument("--prior-predictions", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--workers", type=int, default=2)
    command.add_argument("--heads", type=Path, required=True)
    command.add_argument("--head-plan-manifest", type=Path, required=True)
    command.add_argument("--head-plan-manifest-sha256", required=True)
    command.add_argument("--pooled", type=Path, required=True)
    command.add_argument("--pool-manifest", type=Path, required=True)
    command.add_argument("--pool-manifest-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.workers <= 4:
        raise ValueError("Require a fresh output and one to four CPU workers")
    start = perf_counter()
    base, files, roster, cohort = load_cohort(args.e67_inputs)
    contexts = build_plan(cohort)
    if ALPHA != 100 or STAGE_TWO_ALPHA != 10 or len(projections(contexts)) != 31:
        raise ValueError("Frozen E105 ridge design differs")
    with threadpool_limits(limits=args.workers, user_api="blas"):
        blas_configuration(args.workers)
        if args.action == "compile":
            compile_command(args, base, files, roster, cohort, contexts)
        else:
            fit_command(args, cohort, contexts)
    print(f"{args.action} completed in {perf_counter() - start:.3f} s")


if __name__ == "__main__":
    main()
