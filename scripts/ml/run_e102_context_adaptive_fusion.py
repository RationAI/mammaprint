"""Replay E36 and add two fixed conditional score terms on its development folds."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import file_digest
from scripts.ml.run_l1_mask_pool_ridge import check_file


CALIBRATED = "calibrated_l2"
FIXED = "l2_plus_l1_plus_l4"
ADAPTIVE = "conditional_l2_l1_l4"
COMPARISONS = ((ADAPTIVE, FIXED), (ADAPTIVE, CALIBRATED))
E35_INPUT_SHA = "e9fc2751d2840202628c2bd6e383fc9f39f56ff64e6dce09055f91a2e17ad366"
E36_PRED_SHA = "67a4086c97dbd237e46b75003b21f160e597f7d507637b25d1b0e42bc070b619"
METHOD_SHA = "27e79d10e03ed63a65ebb9fe0da4765b07a122c1be06b55f89496842cfc57209"
MAIN_ALPHA = 10.0
INTERACTION_ALPHA = 100.0
INTERACTION_WEIGHT = np.sqrt(MAIN_ALPHA / INTERACTION_ALPHA)


def load_e35(path):
    check_file({"path": str(path), "sha256": E35_INPUT_SHA})
    lock = json.loads(path.read_bytes())
    worker = check_file(lock["worker"])
    spec = importlib.util.spec_from_file_location("e35_locked_run", worker)
    e35 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e35)
    if e35.LEVELS != ("2", "1", "4") or e35.ALPHA != 100:
        raise ValueError("The sealed numeric ridge heads must match E36")
    return e35, lock


def standardize_inner(fit, held):
    center, stdev = fit.mean(axis=0), fit.std(axis=0)
    if not np.isfinite(fit).all() or not np.isfinite(held).all():
        raise ValueError("Nonfinite nested score features")
    if (stdev <= 1e-12).any():
        raise ValueError("Meta training feature lacks variation")
    return (fit - center) / stdev, (held - center) / stdev, stdev


def conditional_terms(z, raw_l2, scale_l2):
    magnitude = np.abs(raw_l2)
    margin = magnitude / (magnitude + scale_l2)
    return (z[:, 1:] - z[:, [0]]) * margin[:, None]


def fit_meta(inner, outer, targets):
    z_fit, z_held, score_stdev = standardize_inner(inner, outer)
    pairs = [
        conditional_terms(z, raw[:, 0], score_stdev[0])
        for z, raw in ((z_fit, inner), (z_held, outer))
    ]
    interactions_fit, interactions_held, _ = standardize_inner(*pairs)
    designs = {
        CALIBRATED: (z_fit[:, (0,)], z_held[:, (0,)]),
        FIXED: (z_fit[:, (0, 1, 2)], z_held[:, (0, 1, 2)]),
        ADAPTIVE: (
            np.column_stack((z_fit, interactions_fit * INTERACTION_WEIGHT)),
            np.column_stack((z_held, interactions_held * INTERACTION_WEIGHT)),
        ),
    }
    predictions, coefficients = {}, None
    for arm, (train, test) in designs.items():
        weights, intercept = ridge_path(train, targets, (MAIN_ALPHA,))
        predictions[arm] = test @ weights[:, 0] + float(intercept[0])
        if arm == ADAPTIVE:
            coefficients = dict(
                zip(
                    ("l2", "l1", "l4", "l1_margin", "l4_margin"),
                    (
                        weights[:, 0]
                        * np.array([1, 1, 1, INTERACTION_WEIGHT, INTERACTION_WEIGHT])
                    ).tolist(),
                    strict=True,
                )
            )
    return predictions, coefficients


def nested_part(e35, matrices, grams, targets, families, fold_ids, candidates, held):
    fit = e35.purged_indices(families, candidates, held)
    if not len(fit) or np.intersect1d(families[fit], families[held]).size:
        raise ValueError("Outer assessment shares a family with fitting rows")
    cross_fitted = np.full((len(fit), 3), np.nan)
    inner_audit = []
    for fold_id in np.unique(fold_ids[fit]):
        inner_mask = fold_ids[fit] == fold_id
        inner_held = fit[inner_mask]
        inner_candidates = fit[~inner_mask]
        inner_fit = e35.purged_indices(families, inner_candidates, inner_held)
        if (
            not len(inner_fit)
            or np.intersect1d(families[inner_fit], families[inner_held]).size
        ):
            raise ValueError("Inner assessment shares a family with fitting rows")
        cross_fitted[inner_mask] = e35.first_scores(
            matrices, grams, targets, inner_fit, inner_held
        )
        inner_audit.append(
            {
                "inner_fold": int(fold_id),
                "inner_train_slides": len(inner_fit),
                "inner_held_slides": len(inner_held),
                "inner_purged_slides": len(inner_candidates) - len(inner_fit),
            }
        )
    assessment = e35.first_scores(matrices, grams, targets, fit, held)
    values, weights = fit_meta(cross_fitted, assessment, targets[fit])
    return values, weights, inner_audit, len(candidates) - len(fit)


def synthetic_check(e35):
    rng = np.random.default_rng(42)
    features = [rng.normal(size=(24, 8)) for _ in range(3)]
    grams = [value @ value.T for value in features]
    y = rng.normal(size=24)
    folds = np.repeat((1, 2, 3, 4), 6)
    families = np.arange(24)
    families[0], families[6] = 18, 12
    fit, held = np.arange(18), np.arange(18, 24)
    old, weights, inner, removed = nested_part(
        e35, features, grams, y, families, folds, fit, held
    )
    assert removed == 1 and sum(row["inner_purged_slides"] for row in inner) == 2
    mutated = y.copy()
    mutated[[0, *held]] += 999
    new, _, _, _ = nested_part(
        e35, features, grams, mutated, families, folds, fit, held
    )
    for arm in old:
        np.testing.assert_array_equal(old[arm], new[arm])
    assert set(weights) == {"l2", "l1", "l4", "l1_margin", "l4_margin"}
    inner = rng.normal(size=(24, 3))
    outer = rng.normal(size=(4, 3))
    scores, _ = fit_meta(inner, outer, y)
    iz, oz, sd = standardize_inner(inner, outer)
    ih, oh, _ = standardize_inner(
        conditional_terms(iz, inner[:, 0], sd[0]),
        conditional_terms(oz, outer[:, 0], sd[0]),
    )
    i = np.column_stack((iz, ih))
    o = np.column_stack((oz, oh))
    centered = i - i.mean(axis=0)
    weights = np.linalg.solve(
        centered.T @ centered + np.diag([10, 10, 10, 100, 100]),
        centered.T @ (y - y.mean()),
    )
    np.testing.assert_allclose(
        scores[ADAPTIVE], (o - i.mean(axis=0)) @ weights + y.mean(), atol=1e-12, rtol=0
    )


def verify_baseline(slides, folds, targets, values, previous):
    check_file({"path": str(previous), "sha256": E36_PRED_SHA})
    with previous.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if slides != tuple(row["slide_id"] for row in rows):
        raise ValueError("E36 assessment roster mismatch")
    np.testing.assert_array_equal(folds, [int(row["fold"]) for row in rows])
    np.testing.assert_array_equal(targets, [float(row["y"]) for row in rows])
    max_abs = {}
    for arm in (FIXED, CALIBRATED):
        prior = np.array([float(row[arm]) for row in rows])
        np.testing.assert_allclose(values[arm], prior, atol=1e-13, rtol=0)
        max_abs[arm] = float(np.max(np.abs(values[arm] - prior)))
    return max_abs


def strong_changes(y, scores):
    positive = y >= 0
    eligible = np.abs(y) >= 0.30
    right = (scores[ADAPTIVE] >= 0) == positive
    rows = []
    for _, baseline in COMPARISONS:
        old = (scores[baseline] >= 0) == positive
        for sign, direction in ((positive, "A"), (~positive, "B")):
            selected = eligible & sign
            rows.append(
                {
                    "reference": baseline,
                    "reference_sign": direction,
                    "strong_slides": int(selected.sum()),
                    "corrected": int((selected & right & ~old).sum()),
                    "introduced": int((selected & ~right & old).sum()),
                }
            )
    return rows


def run(args):
    time_start = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    check_file({"path": str(args.method), "sha256": METHOD_SHA})
    e35, lock = load_e35(args.e35_inputs)
    cfg = e35.json_lock(lock["base"])
    roster = e35.load_reference_roster(cfg)
    slides = tuple(
        sorted(slide for slide in roster if roster[slide]["split"] == "train")
    )
    targets = e35.training_targets(cfg, roster, slides)
    folds = np.array([roster[slide]["fold"] for slide in slides])
    families = np.array(
        [e35.canonical_family(roster[slide]["record_num"]) for slide in slides]
    )
    matrices = [
        e35.training_cm5(
            lock["level_pools"][level], roster, targets, slides, cfg["embedding_width"]
        )[0]
        for level in e35.LEVELS
    ]
    oof = {key: np.full(len(slides), np.nan) for key in (CALIBRATED, FIXED, ADAPTIVE)}
    scopes, slopes, audit = [], [], []
    with threadpool_limits(limits=2, user_api="blas"):
        blas = e35.blas_configuration(2)
        synthetic_check(e35)
        grams = [value @ value.T for value in matrices]
        sections = e35.reference_training_folds(targets, folds, 5)
        for fold, (candidate, held) in enumerate(sections, start=1):
            values, weights, inner, purged = nested_part(
                e35, matrices, grams, targets, families, folds, candidate, held
            )
            scopes.append((f"train_fold_{fold}", targets[held], families[held], values))
            for arm, pred in values.items():
                oof[arm][held] = pred
            slopes.append({"outer_fold": fold, **weights})
            audit.extend(
                {"outer_fold": fold, "outer_purged_slides": purged, **entry}
                for entry in inner
            )
        if any(not np.isfinite(preds).all() for preds in oof.values()):
            raise ValueError("Incomplete grouped OOF coverage")
        parity = verify_baseline(slides, folds, targets, oof, args.e36_reference)
        scopes.append(("train_oof", targets, families, oof))
        metrics, comparisons = e35.evaluate(scopes, COMPARISONS)
    strong = e35.strong_counts("train_oof", targets, oof)

    def write(stage):
        for name, rows in (
            ("metrics.csv", metrics),
            ("comparisons.csv", comparisons),
            ("strong_index.csv", strong),
            ("strong_changes.csv", strong_changes(targets, oof)),
            ("coefficients.csv", slopes),
            ("fold_audit.csv", audit),
        ):
            e35.write_rows(stage / name, rows)
        np.savez_compressed(
            stage / "predictions.private.npz",
            slides=slides,
            families=families,
            folds=folds,
            labels=targets,
            **oof,
        )

    e35.publish(
        args.output,
        {
            "scope": "sealed_e36_cm5_grouped_training_only",
            "worker_sha256": file_digest(Path(__file__)),
            "method_sha256": METHOD_SHA,
            "e35_input_lock_sha256": E35_INPUT_SHA,
            "e36_oof_reference_sha256": E36_PRED_SHA,
            "training_slides": len(slides),
            "normalized_accession_families": len(set(families)),
            "e36_baseline_max_abs_replay_error": parity,
            "outer_folds": len(sections),
            "bootstrap_replicates": e35.BOOTSTRAP_REPLICATES,
            "bootstrap_seed": e35.BOOTSTRAP_SEED,
            "blas": blas,
            "elapsed_seconds_after_import": perf_counter() - time_start,
            "peak_rss_native": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "archived_validation_evaluated": False,
            "test_evaluated": False,
        },
        write,
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e35-inputs", required=True, type=Path)
    parser.add_argument("--e36-reference", required=True, type=Path)
    parser.add_argument("--method", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
