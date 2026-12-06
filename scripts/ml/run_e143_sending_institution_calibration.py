"""Cross-fit score calibration and sending-institution holdouts on original L2 CM5 training rows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_magnification_mask_screen import auc_draws, stratified_record_draws
from scripts.ml.run_e102_context_adaptive_fusion import CALIBRATED
from scripts.ml.run_e130_l2_nuisance_ridge import independent_primal
from scripts.ml.run_e133_mask_compartment_fusion import (
    DEVELOPMENT,
    POLICY_COUNT,
    TRAIN,
    WIDTH,
    training_span,
)
from scripts.ml.run_l2_cm5_assay_year import group_metrics
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family
from scripts.ml.run_l2_cm5_soft_sign import ALPHA, base_heads, purged_indices


LOCK_SHA = "05e28865be9d36be6a72a8a1fbaad416a2a5aea64e3849e3f299dc541dc88b90"
CROSSWALK_SHA = "1a15064e81242d81d979ba2c5cb08ad41e1d3f1e42ab9bdff75886c596b1f912"
ARMS = ("raw_alpha100", "global_calibration", "institution_adjusted")
PAIRS = ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[1]))
META_ALPHA = 10.0
TOL = 1e-10


def checked(path, expected):
    if path.is_symlink() or file_digest(path) != expected:
        raise ValueError(f"Pinned E143 input changed: {path.name}")
    return path


def read_json(path, expected):
    return json.loads(checked(path, expected).read_bytes())


def save_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def metadata(args, lock):
    """Match only the sealed training-prefix membership and anonymous source metadata."""
    pins = lock["inputs"]
    pool = checked(args.pool, pins["l2_cm5_pool_sha256"])
    reference = checked(args.e102, pins["e102_training_only_reference_sha256"])
    with ZipFile(pool) as archive, np.load(reference, allow_pickle=False) as earlier:
        slides = training_span(archive, "slide_ids", (DEVELOPMENT,))
        records = training_span(archive, "records", (DEVELOPMENT,))
        splits = training_span(archive, "splits", (DEVELOPMENT,))
        order = np.argsort(slides, kind="stable")
        slides, records, splits = (v[order] for v in (slides, records, splits))
        family = np.array([canonical_family(record) for record in records])
        fold = earlier["folds"]
        if (
            len(set(slides)) != TRAIN
            or not np.all(splits == "train")
            or not np.array_equal(slides, earlier["slides"])
            or not np.array_equal(family, earlier["families"])
            or set(fold) != {1, 2, 3, 4, 5}
        ):
            raise ValueError("Frozen training prefix and E102 family roster differ")
    source = checked(args.crosswalk, CROSSWALK_SHA)
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_slide = {row["slide_id"]: row for row in rows}
    states = np.array([by_slide[s]["link_status"] for s in slides])
    domain = np.array([by_slide[s]["lab_id"] for s in slides])
    statuses = {"Linked", "Missing source value", "No exact workbook record"}
    if (
        len(rows) != TRAIN
        or set(by_slide) != set(slides)
        or not np.array_equal(fold, [int(by_slide[s]["fold"]) for s in slides])
        or not set(states) <= statuses
        or not np.array_equal(domain != "", states == "Linked")
        or any(re.fullmatch(r"S[0-9]{3}", lab) is None for lab in domain if lab)
    ):
        raise ValueError("Only the exact one-row training crosswalk is allowed")
    return pool, reference, slides, order, family, fold, domain, states


def eligible_domains(family, fold, domain, lock):
    """Freeze group and fitting support without consulting features or outcomes."""
    eligibility = lock["eligibility_frozen_without_model_scores"]
    supported = {}
    for value in sorted(set(domain) - {""}):
        rows = np.flatnonzero(domain == value)
        group_families = len(set(family[rows]))
        if group_families < eligibility["group_minimum_confirmed_families"]:
            continue
        candidates = np.flatnonzero((domain != "") & (domain != value))
        fit = purged_indices(family, candidates, rows)
        inner = make_inner(family, fold, fit)
        inner_minimum = min((len(set(family[model])) for model, _ in inner), default=0)
        fit_families = len(set(family[fit]))
        supported[value] = {
            "held_slides": len(rows),
            "held_normalized_families": group_families,
            "confirmed_other_candidates": len(candidates),
            "excluded_other_rows_matching_held_families": len(candidates) - len(fit),
            "fit_slides": len(fit),
            "fit_normalized_families": fit_families,
            "nonempty_inner_folds": len(inner),
            "minimum_normalized_families_per_inner_fit": inner_minimum,
            "eligible_for_unseen_fit": (
                fit_families
                >= eligibility["unseen_fit_minimum_confirmed_other_families"]
                and len(inner) >= eligibility["unseen_minimum_nonempty_inner_folds"]
                and inner_minimum
                >= eligibility["unseen_minimum_other_families_per_inner_fit"]
            ),
        }
    return supported


def metadata_freeze(lock, slides, family, fold, domain, states):
    assignments = json.dumps(
        list(
            zip(
                slides.tolist(),
                family.tolist(),
                fold.tolist(),
                domain.tolist(),
                strict=True,
            )
        ),
        separators=(",", ":"),
    ).encode()
    return {
        "crosswalk_sha256": CROSSWALK_SHA,
        "protocol_sha256": LOCK_SHA,
        "private_ordered_group_assignments_sha256": hashlib.sha256(
            assignments
        ).hexdigest(),
        "covered_slide_rows": len(slides),
        "covered_normalized_families": len(set(family)),
        "confirmable_institutions": len(set(domain) - {""}),
        "link_status_counts": dict(sorted(Counter(states.tolist()).items())),
        "group_support": eligible_domains(family, fold, domain, lock),
    }


def make_inner(family, fold, fit):
    return [
        (
            purged_indices(family, fit[fold[fit] != f], fit[fold[fit] == f]),
            fit[fold[fit] == f],
        )
        for f in np.unique(fold[fit])
    ]


def raw_score(x, gram, y, fit, held):
    if not len(fit) or ALPHA != 100:
        raise ValueError("Invalid training subset for the fixed CM5 head")
    w, b = base_heads(x, gram, y, fit)
    return x[held] @ w + b


def fit_calibration(raw, target):
    center = raw.mean()
    scale = raw.std()
    if scale <= 1e-12 or not np.isfinite(raw).all():
        raise ValueError("Nested raw CM5 score lacks finite variation")
    z = (raw - center) / scale
    bias = target.mean()
    slope = float(z @ (target - bias) / (z @ z + META_ALPHA))
    return center, scale, float(bias), slope


def global_score(raw, calibration):
    center, scale, bias, slope = calibration
    return bias + slope * (raw - center) / scale


def offset_values(offsets, domains):
    return np.array([offsets.get(d, 0.0) for d in domains])


def compare_partition(
    x, gram, y, family, fold, domain, fit, held, eligible, calibration
):
    if np.intersect1d(family[fit], family[held]).size:
        raise ValueError("A held normalized family entered an outer fit")
    inner_values = np.full(len(y), np.nan)
    inner_audit = []
    for train, assess in make_inner(family, fold, fit):
        if not len(train) or np.intersect1d(family[train], family[assess]).size:
            raise ValueError("Held normalized family or empty fit in an inner fold")
        inner_values[assess] = raw_score(x, gram, y, train, assess)
        inner_audit.append({"fit_rows": len(train), "held_rows": len(assess)})
    cal = fit_calibration(inner_values[fit], y[fit])
    inner_global = global_score(inner_values[fit], cal)
    residual = y[fit] - inner_global
    offsets = {}
    for group in eligible:
        j = domain[fit] == group
        n = len(set(family[fit][j]))
        if n >= calibration["minimum_fit_families_for_offset"]:
            offsets[group] = float(
                residual[j].sum()
                / (j.sum() + calibration["offset_shrinkage_pseudocount"])
            )
    first = raw_score(x, gram, y, fit, held)
    global_ = global_score(first, cal)
    added = offset_values(offsets, domain[held])
    supported = np.isin(domain[held], list(offsets))
    if not np.all(added[~supported] == 0):
        raise ValueError(
            "No offset is permitted for an unsupported or unseen institution"
        )
    scores = np.column_stack((first, global_, global_ + added))
    return scores, offsets, inner_audit, added, cal


def summarize(target, family, values, n_boot, seed, *, with_interval=True):
    sign = target >= 0
    families_by_sign = [len(set(family[sign == b])) for b in (True, False)]
    intervals = with_interval and len(set(family)) >= 30 and min(families_by_sign) >= 10
    score_metrics = {}
    for arm, pred in zip(ARMS, values.T, strict=True):
        m = group_metrics(target, pred)
        m["signed_bias_prediction_minus_reference"] = float(np.mean(pred - target))
        m["wrong_at_zero"] = int(np.count_nonzero((pred >= 0) != sign))
        score_metrics[arm] = m
    draws = stratified_record_draws(sign, family, n_boot, seed) if intervals else None
    aucs, errors = {}, {}
    if draws is not None:
        for i, arm in enumerate(ARMS):
            acu = values[:, i]
            aucs[arm] = auc_draws(sign, acu, draws)
            errors[arm] = np.asarray([np.abs(acu - target)[d].mean() for d in draws])
    paired = []
    for candidate, reference in PAIRS:
        after, before = (values[:, ARMS.index(arm)] for arm in (candidate, reference))
        correct = (sign != (before >= 0)) & (sign == (after >= 0))
        introduced = (sign == (before >= 0)) & (sign != (after >= 0))
        a, b = score_metrics[candidate], score_metrics[reference]
        compare = {
            "reference": reference,
            "candidate": candidate,
            "delta_auroc": a["val_auroc"] - b["val_auroc"]
            if a["val_auroc"] is not None
            else None,
            "delta_index_mae": a["val_index_mae"] - b["val_index_mae"],
            "corrected": int(correct.sum()),
            "introduced": int(introduced.sum()),
        }
        if draws is not None:
            compare["delta_auroc_ci95"] = np.quantile(
                aucs[candidate] - aucs[reference], (0.025, 0.975)
            ).tolist()
            compare["delta_index_mae_ci95"] = np.quantile(
                errors[candidate] - errors[reference], (0.025, 0.975)
            ).tolist()
        paired.append(compare)
    return {
        "slides": len(sign),
        "normalized_families": len(set(family)),
        "reference_nonnegative": int(sign.sum()),
        "reference_negative": int((~sign).sum()),
        "distinct_families_by_sign_nonnegative_negative": families_by_sign,
        "paired_intervals_available": bool(intervals),
        "metrics": score_metrics,
        "paired": paired,
    }


def independent_raw_check(x, y, fit, held, actual):
    weight, intercept, _ = independent_primal(x[fit], y[fit], np.empty((len(fit), 0)))
    independent = x[held] @ weight + intercept
    return float(np.max(np.abs(actual - independent)))


def execute(args, lock, input_meta, freeze):
    pool, reference, slides, order, family, fold, domain, _ = input_meta
    pins = lock["inputs"]
    eligible = freeze["group_support"]
    if not eligible:
        return {
            "experiment": "E143",
            "status": "blocked_by_confirmed_institution_support",
            "coverage": {
                k: v for k, v in freeze.items() if not k.startswith("private_")
            },
        }
    with np.load(reference, allow_pickle=False) as e102:
        y = e102["labels"]
        old_calibrated = e102[CALIBRATED]
    with np.load(
        checked(args.e14, pins["e14_training_oof_sha256"]), allow_pickle=False
    ) as baseline:
        np.testing.assert_array_equal(baseline["slides"], slides)
        np.testing.assert_array_equal(baseline["folds"], fold)
        old_raw = baseline["pred_100"][0]
    with ZipFile(pool) as archive, np.load(pool, allow_pickle=False) as policy_manifest:
        policies = policy_manifest["policy_ids"].tolist()
        if len(policies) != POLICY_COUNT or policies.count("cm5") != 1:
            raise ValueError("Original CM5 policy position changed")
        position = policies.index("cm5")
        x = training_span(
            archive,
            "features",
            (POLICY_COUNT, DEVELOPMENT, WIDTH),
            position,
            np.dtype("float32"),
        )[order].astype(float)
        counts = training_span(
            archive, "counts", (POLICY_COUNT, DEVELOPMENT), position, np.dtype("int64")
        )[order]
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (counts <= 0).any():
        raise ValueError("Nonfinite means, outcomes or empty original CM5 bags")
    gram = x @ x.T
    cal = lock["calibration"]
    fit_values = np.full((TRAIN, len(ARMS)), np.nan)
    changes = np.zeros(TRAIN)
    outer_audits = []
    independence = []
    per_fold_offsets = {group: {} for group in eligible}
    for f in sorted(set(fold)):
        held = np.flatnonzero(fold == f)
        candidates = np.flatnonzero(fold != f)
        fit = purged_indices(family, candidates, held)
        v, effects, audits, added, calibration = compare_partition(
            x, gram, y, family, fold, domain, fit, held, eligible, cal
        )
        verify_perturbation(
            x, gram, y, family, fold, domain, fit, held, eligible, cal, v, effects
        )
        if not independence:
            independence.append(independent_raw_check(x, y, fit, held, v[:, 0]))
        fit_values[held] = v
        changes[held] = added
        for g in eligible:
            if g in effects:
                per_fold_offsets[g][str(f)] = effects[g]
        outer_audits.append(
            {
                "fold": int(f),
                "fit_rows": len(fit),
                "held_rows": len(held),
                "fit_family_purge_rows": len(candidates) - len(fit),
                "calibration_slope_per_standard_deviation": calibration[-1],
                "confirmed_institution_offsets_fit": len(effects),
                "inner_folds": audits,
                "held_and_excluded_target_perturbation_exact": True,
            }
        )
    e14_gap = float(np.max(np.abs(fit_values[:, 0] - old_raw)))
    e102_gap = float(np.max(np.abs(fit_values[:, 1] - old_calibrated)))
    if max(e14_gap, e102_gap) > TOL or not np.isfinite(fit_values).all():
        raise ValueError(
            "Either original grouped first-stage alpha 100 or E102 calibration failed parity"
        )
    params = lock["bootstrap_replicates"], lock["bootstrap_seed"]
    oof = {
        tag: summarize(y[k], family[k], fit_values[k], *params, with_interval=enable)
        for tag, k, enable in (
            ("all_grouped_training", np.ones(TRAIN, bool), True),
            ("all_confirmed_institutions", domain != "", True),
            (
                "large_enough_for_institution_offsets",
                np.isin(domain, list(eligible)),
                True,
            ),
            (
                "smaller_confirmed_institutions_aggregate",
                (domain != "") & ~np.isin(domain, list(eligible)),
                True,
            ),
        )
        if k.any()
    }
    within = {}
    unseen = {}
    for g, support in eligible.items():
        w = domain == g
        within[g] = summarize(y[w], family[w], fit_values[w], *params)
        within[g]["mean_applied_offset"] = float(changes[w].mean())
        within[g]["estimated_offset_by_assessment_fold"] = per_fold_offsets[g]
        if not support["eligible_for_unseen_fit"]:
            unseen[g] = {
                "status": "insufficient_confirmed_other_fitting_support",
                "support": support,
            }
            continue
        held = np.flatnonzero(w)
        fit = purged_indices(family, np.flatnonzero((domain != "") & ~w), held)
        if g in domain[fit] or "" in domain[fit] or len(fit) != support["fit_slides"]:
            raise ValueError(
                "Unseen fit contained held or unknown domains, or changed membership"
            )
        v, offsets, audits, added, calibration = compare_partition(
            x, gram, y, family, fold, domain, fit, held, eligible, cal
        )
        verify_perturbation(
            x, gram, y, family, fold, domain, fit, held, eligible, cal, v, offsets
        )
        if len(independence) == 1:
            independence.append(independent_raw_check(x, y, fit, held, v[:, 0]))
        if g in offsets or np.any(added) or not np.array_equal(v[:, 1], v[:, 2]):
            raise ValueError("Unknown offset changed an unseen-institution prediction")
        result = summarize(y[held], family[held], v, *params)
        result.update(
            status="verified_only_confirmed_other_institutions_in_fitting",
            support=support,
            applied_institution_offset=0.0,
            inner_folds=audits,
            calibration_slope_per_standard_deviation=calibration[-1],
            held_and_excluded_target_perturbation_exact=True,
        )
        unseen[g] = result
    if max(independence) > TOL:
        raise ValueError("Independent primal or dual score arithmetic differs")
    if np.any(changes[(domain == "") | ~np.isin(domain, list(eligible))]):
        raise ValueError("An ineligible or unknown source received an offset")
    return {
        "experiment": "E143",
        "status": "verified_training_only_sending_institutions",
        "protocol_sha256": LOCK_SHA,
        "worker_sha256": file_digest(Path(__file__)),
        "source_crosswalk_sha256": CROSSWALK_SHA,
        "protected_metadata_freeze_sha256": file_digest(args.freeze),
        "coverage": {k: v for k, v in freeze.items() if not k.startswith("private_")},
        "known_institution_training_oof": oof,
        "within_institution_grouped_oof": within,
        "unseen_institution_transfer": unseen,
        "fit_audits_by_original_fold": outer_audits,
        "unknown_source_rows_with_zero_offsets": int(np.count_nonzero(domain == "")),
        "all_archive_and_test_outcome_and_feature_arrays_left_unopened": True,
        "raw_grouped_oof_parity_e14_max_abs": e14_gap,
        "global_grouped_oof_parity_e102_max_abs": e102_gap,
        "independent_primal_checks_max_abs": independence,
        "assay_processing_laboratory_inferred": False,
        "paired_family_bootstraps": params[0],
    }


def verify_perturbation(
    x, gram, y, family, fold, domain, fit, held, eligible, cal, scores, offsets
):
    altered = y.copy()
    outside_fit = np.ones(len(y), dtype=bool)
    outside_fit[fit] = False
    altered[outside_fit] = 100.0 - 20.0 * altered[outside_fit]
    v, effects, *_ = compare_partition(
        x, gram, altered, family, fold, domain, fit, held, eligible, cal
    )
    if not np.array_equal(scores, v) or effects != offsets:
        raise ValueError("Labels outside the permitted outer fit changed predictions")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    for name in ("lock", "pool", "crosswalk", "e102", "freeze"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--e14", type=Path)
    parser.add_argument("--freeze-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lock = read_json(args.lock, LOCK_SHA)
    meta = metadata(args, lock)
    _, _, slides, _, family, fold, domain, states = meta
    new = metadata_freeze(lock, slides, family, fold, domain, states)
    if args.stage == "freeze":
        save_json(args.freeze, new)
        print(file_digest(args.freeze))
        return
    if args.e14 is None or args.freeze_sha256 is None or args.output is None:
        parser.error("run requires --e14, --freeze-sha256 and --output")
    old = read_json(args.freeze, args.freeze_sha256)
    if new != old:
        raise ValueError("Metadata support changed after the pre-outcome freeze")
    with threadpool_limits(limits=2, user_api="blas"):
        result = execute(args, lock, meta, old)
    save_json(args.output, result)


if __name__ == "__main__":
    main()
