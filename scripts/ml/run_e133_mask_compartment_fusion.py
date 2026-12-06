"""Fit the fixed E133 L2 mask score contrasts on the sealed training folds only."""

import argparse
import csv
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import file_digest
from scripts.ml.e147_cluster_feature_contract import (
    DEVELOPMENT as DEVELOPMENT,
)
from scripts.ml.e147_cluster_feature_contract import (
    POLICY_COUNT as POLICY_COUNT,
)
from scripts.ml.e147_cluster_feature_contract import (
    TRAIN as TRAIN,
)
from scripts.ml.e147_cluster_feature_contract import (
    WIDTH as WIDTH,
)
from scripts.ml.e147_cluster_feature_contract import (
    sealed as sealed,
)
from scripts.ml.e147_cluster_feature_contract import (
    training_span as training_span,
)
from scripts.ml.run_e102_context_adaptive_fusion import (
    CALIBRATED,
    load_e35,
    standardize_inner,
)


POLICIES = ("cm5", "or_e0.50_c0.90_r0.00um", "and_e0.50_c0.90_r0.00um")
POOL_SHA = "c31671815c2c1367b75be3a7fb581c323504ef7e6d527021f621d9a17884a387"
FIT_MANIFEST_SHA = "9b353095f22c1efe49fa97d2cd56b230a568dc7a77cf51643cdbeafc2e83bd6e"
E131_LOCK_SHA = "48a2c403aef2bc31df75b8551dd1b8865085c2c1e277047626a7ad93e0c1f4f2"
E102_PRED_SHA = "38d7761bea4da656d22ee29a2263fa4d214dffc47ec23b4ca231672762abaa84"
E102_FOLDS_SHA = "6e3187ca5eed30ab7c049e7b2b8c11adb7c5afadf91a43fadd5cb027111035e5"
FIRST_ALPHA = 100.0
CM5_ALPHA = 10.0
CONTRAST_ALPHA = 100.0
CANDIDATE = "l2_plus_strict_union_intersection_contrasts"
TOL = 1e-10


def policy_training_data(path, roster, slides):
    sealed(path, POOL_SHA)
    with ZipFile(path) as archive, np.load(path, allow_pickle=False) as metadata:
        ids = training_span(archive, "slide_ids", (DEVELOPMENT,))
        records = training_span(archive, "records", (DEVELOPMENT,))
        splits = training_span(archive, "splits", (DEVELOPMENT,))
        if (
            len(set(ids)) != TRAIN
            or set(ids) != set(slides)
            or any(
                (record, split) != (roster[slide]["record_num"], "train")
                for slide, record, split in zip(ids, records, splits, strict=True)
            )
        ):
            raise ValueError("Frozen training prefix and E35 assessment roster differ")
        policy_ids = metadata["policy_ids"].tolist()
        if len(policy_ids) != POLICY_COUNT or any(
            policy_ids.count(policy) != 1 for policy in (*POLICIES, "tissue")
        ):
            raise ValueError("Exact E131 strict policy IDs not present")
        order = np.argsort(ids, kind="stable")
        m, n = [], []
        for policy in (*POLICIES, "tissue"):
            index = policy_ids.index(policy)
            m.append(
                training_span(
                    archive,
                    "features",
                    (POLICY_COUNT, DEVELOPMENT, WIDTH),
                    index,
                    np.dtype("float32"),
                )[order].astype(float)
            )
            n.append(
                training_span(
                    archive,
                    "counts",
                    (POLICY_COUNT, DEVELOPMENT),
                    index,
                    np.dtype("int64"),
                )[order]
            )
    if (
        any(not np.isfinite(rows).all() for rows in m)
        or (n[0] <= 0).any()
        or (n[-1] <= 0).any()
        or any(((counts < 0) | (counts > n[-1])).any() for counts in n[:-1])
        or (n[2] > n[0]).any()
        or any(
            not np.array_equal(data[counts == 0], m[-1][counts == 0])
            for data, counts in zip(m[1:-1], n[1:-1], strict=True)
        )
    ):
        raise ValueError(
            "E131 tissue parent or strict policy fallback differs from its stored geometry"
        )
    if [int(np.count_nonzero(c == 0)) for c in n] != [0, 0, 2, 0]:
        raise ValueError(
            "The original two strict intersection fallbacks did not reconcile"
        )
    return m[:-1], n[:-1]


def contrasts(scores):
    return np.column_stack((scores[:, 0], scores[:, 1:] - scores[:, [0]]))


def fit_meta(crossfit, scores, target):
    train, assess, _ = standardize_inner(contrasts(crossfit), contrasts(scores))
    scales = np.sqrt(CM5_ALPHA / np.array([CM5_ALPHA, CONTRAST_ALPHA, CONTRAST_ALPHA]))
    pred = {}
    independent_errors = []
    coefs = None
    for arm, cols in ((CALIBRATED, slice(0, 1)), (CANDIDATE, slice(None))):
        x, t, scale = train[:, cols], assess[:, cols], scales[cols]
        weight, intercept = ridge_path(x * scale, target, (CM5_ALPHA,))
        primary = t @ (weight[:, 0] * scale) + intercept[0]
        direct = np.column_stack((np.ones(len(x)), x))
        normal = direct.T @ direct + np.diag(np.r_[0, CM5_ALPHA / scale**2])
        estimated = solve(normal, direct.T @ target, assume_a="pos", check_finite=False)
        independent_errors.append(
            float(np.max(np.abs(primary - (t @ estimated[1:] + estimated[0]))))
        )
        pred[arm] = primary
        if arm == CANDIDATE:
            coefs = (weight[:, 0] * scale).tolist()
    if max(independent_errors) > TOL:
        raise ValueError("Independent original-unit second-stage solve differs")
    return pred, coefs, max(independent_errors)


def independent_stage_one(matrices, target, fit, held, actual):
    expected = []
    for matrix in matrices:
        x, y = matrix[fit], target[fit]
        mean = x.mean(axis=0)
        d = x - mean
        normal = d.T @ d
        normal.flat[:: len(mean) + 1] += FIRST_ALPHA
        beta = solve(normal, d.T @ (y - y.mean()), assume_a="pos", check_finite=False)
        expected.append((matrix[held] - mean) @ beta + y.mean())
    return float(np.max(np.abs(np.column_stack(expected) - actual)))


def nested_part(
    e35, matrix, gram, target, families, folds, candidates, held, audit=False
):
    fit = e35.purged_indices(families, candidates, held)
    if np.isin(families[fit], families[held]).any():
        raise ValueError("Outer accession-family isolation failed")
    xfit = np.full((len(fit), len(POLICIES)), np.nan)
    inner_audit = []
    stage_one_error = []
    for inner_fold in np.unique(folds[fit]):
        mask = folds[fit] == inner_fold
        inner_held = fit[mask]
        inner_candidates = fit[~mask]
        inner_fit = e35.purged_indices(families, inner_candidates, inner_held)
        if np.isin(
            families[inner_fit], np.r_[families[held], families[inner_held]]
        ).any():
            raise ValueError("Inner or outer accession-family isolation failed")
        xfit[mask] = e35.first_scores(matrix, gram, target, inner_fit, inner_held)
        if audit:
            excluded = np.setdiff1d(np.r_[fit, held], inner_fit)
            changed = target.copy()
            changed[excluded] = 100 - 3 * changed[excluded]
            replay = e35.first_scores(matrix, gram, changed, inner_fit, inner_held)
            np.testing.assert_array_equal(xfit[mask], replay)
            if not stage_one_error:
                stage_one_error.append(
                    independent_stage_one(matrix, target, inner_fit, inner_held, replay)
                )
        inner_audit.append(
            {
                "inner_fold": int(inner_fold),
                "inner_train_slides": len(inner_fit),
                "inner_held_slides": len(inner_held),
                "inner_purged_slides": len(inner_candidates) - len(inner_fit),
            }
        )
    assessment = e35.first_scores(matrix, gram, target, fit, held)
    if audit:
        stage_one_error.append(
            independent_stage_one(matrix, target, fit, held, assessment)
        )
        if max(stage_one_error) > TOL:
            raise ValueError("Independent original-feature ridge differs")
    values, coefs, error = fit_meta(xfit, assessment, target[fit])
    return (
        values,
        coefs,
        inner_audit,
        max(stage_one_error, default=0),
        error,
        len(candidates) - len(fit),
    )


def directions(target, scores):
    ref = target >= 0
    old = (scores[CALIBRATED] >= 0) == ref
    new = (scores[CANDIDATE] >= 0) == ref
    return {
        name: {
            "slides": int(select.sum()),
            "baseline_misses": int((select & ~old).sum()),
            "candidate_misses": int((select & ~new).sum()),
            "corrected": int((select & ~old & new).sum()),
            "introduced": int((select & old & ~new).sum()),
        }
        for name, select in (
            ("strong_high", target >= 0.30),
            ("strong_low", target <= -0.30),
        )
    }


def run(args):
    e35, e35_lock = load_e35(args.e35_inputs)
    cfg = e35.json_lock(e35_lock["base"])
    manifest = json.loads(sealed(args.fit_manifest, FIT_MANIFEST_SHA).read_text())
    diagnostic = json.loads(sealed(args.e131_lock, E131_LOCK_SHA).read_text())
    if (
        manifest["inputs"]["l2"]["pooled_sha256"] != POOL_SHA
        or diagnostic["input_sha256"]["l2_pool"] != POOL_SHA
        or not set(POLICIES) <= set(diagnostic["policy_ids"])
        or cfg["reference_roster"]["sha256"] != diagnostic["input_sha256"]["roster"]
        or e35_lock["level_pools"]["2"]["sha256"] != POOL_SHA
        or e35.ALPHA != FIRST_ALPHA
    ):
        raise ValueError("E131 policy source and E35 assessment registry differ")
    roster = e35.load_reference_roster(cfg)
    slides = tuple(
        sorted(slide for slide in roster if roster[slide]["split"] == "train")
    )
    y = e35.training_targets(cfg, roster, slides)
    folds = np.array([roster[s]["fold"] for s in slides])
    families = np.array([e35.canonical_family(roster[s]["record_num"]) for s in slides])
    m, counts = policy_training_data(args.pooled, roster, slides)
    audits, coefficients, scopes = [], [], []
    pooled = {name: np.full(len(y), np.nan) for name in (CALIBRATED, CANDIDATE)}
    with threadpool_limits(limits=2, user_api="blas"):
        blas = e35.blas_configuration(2)
        gram = [x @ x.T for x in m]
        stage_one_error = stage_two_error = 0.0
        for fold, (candidate, held) in enumerate(
            e35.reference_training_folds(y, folds, 5), 1
        ):
            values, weights, inner, first_error, second_error, purge = nested_part(
                e35, m, gram, y, families, folds, candidate, held, audit=True
            )
            stage_one_error = max(stage_one_error, first_error)
            stage_two_error = max(stage_two_error, second_error)
            excluded = np.r_[
                held, candidate[np.isin(families[candidate], families[held])]
            ]
            target_changed = y.copy()
            target_changed[excluded] = 80 + 2 * target_changed[excluded]
            repeat, *_ = nested_part(
                e35, m, gram, target_changed, families, folds, candidate, held
            )
            for name in pooled:
                np.testing.assert_array_equal(values[name], repeat[name])
                pooled[name][held] = values[name]
            audits.extend(
                {"outer_fold": fold, "outer_purged_slides": purge, **line}
                for line in inner
            )
            coefficients.append(
                {
                    "fold": fold,
                    **dict(
                        zip(
                            ("cm5", "or_minus_cm5", "and_minus_cm5"),
                            weights,
                            strict=True,
                        )
                    ),
                }
            )
            scopes.append((f"train_fold_{fold}", y[held], families[held], values))
        with sealed(args.e102_folds, E102_FOLDS_SHA).open(newline="") as stream:
            previous_audit = [
                {k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)
            ]
        if audits != previous_audit or any(
            not np.isfinite(score).all() for score in pooled.values()
        ):
            raise ValueError(
                "Actual nested purges differ from E102 or miss an assessment row"
            )
        with np.load(
            sealed(args.e102_predictions, E102_PRED_SHA), allow_pickle=False
        ) as before:
            for key, actual in (
                ("slides", slides),
                ("families", families),
                ("folds", folds),
                ("labels", y),
            ):
                np.testing.assert_array_equal(before[key], actual)
            parity = float(np.max(np.abs(pooled[CALIBRATED] - before[CALIBRATED])))
        if parity > 1e-13:
            raise ValueError(
                "The identical calibrated L2 reference did not replay E102"
            )
        scopes.append(("train_oof", y, families, pooled))
        metrics, comparisons = e35.evaluate(scopes, ((CANDIDATE, CALIBRATED),))
    aggregate = {
        "experiment": "E133",
        "protocol_sha256": args.protocol_sha256,
        "worker_sha256": file_digest(Path(__file__)),
        "pooled_e131_source_sha256": POOL_SHA,
        "source_fit_manifest_sha256": FIT_MANIFEST_SHA,
        "e35_input_lock_sha256": file_digest(args.e35_inputs),
        "e102_training_only_parity_sha256": E102_PRED_SHA,
        "policy_ids": POLICIES,
        "training_slides": len(y),
        "normalized_families": len(set(families)),
        "training_policy_empty_counts": {
            policy: int((n == 0).sum())
            for policy, n in zip(POLICIES, counts, strict=True)
        },
        "minimum_nonempty_counts": {
            policy: int(n[n > 0].min())
            for policy, n in zip(POLICIES, counts, strict=True)
        },
        "bootstraps": e35.BOOTSTRAP_REPLICATES,
        "seed": e35.BOOTSTRAP_SEED,
        "blas": blas,
        "fold_audit": audits,
        "stage2_coefficients_standardized": coefficients,
        "assessment_scope": "fixed grouped training OOF only; every arm covers all assessment rows",
        "audits": {
            "e102_nested_fit_counts_exact": True,
            "e102_calibrated_l2_max_abs_error": parity,
            "all_held_and_purged_family_label_perturbations_exact": True,
            "stage_one_independent_primal_max_abs_error": stage_one_error,
            "stage_two_independent_primal_max_abs_error": stage_two_error,
        },
        "metrics": metrics,
        "comparisons": comparisons,
        "strong_index": e35.strong_counts("train_oof", y, pooled),
        "strong_directional_changes": directions(y, pooled),
    }
    with args.output.open("x") as handle:
        handle.write(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "pooled",
        "fit-manifest",
        "e131-lock",
        "e35-inputs",
        "e102-predictions",
        "e102-folds",
        "protocol",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    sealed(args.protocol, args.protocol_sha256)
    run(args)


if __name__ == "__main__":
    main()
