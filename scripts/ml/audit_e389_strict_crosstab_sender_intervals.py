"""Reconcile E141 unanimous error strata and extend E143 sender intervals."""

import argparse
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.ml import run_e143_sending_institution_calibration as reference
from scripts.ml.audit_e149_matched_assay_fraction import source_projection


LOCK_SHA = "8384de9f96417f2497d00dfad4ef01ff35eb9ad18ac9a78711088fe6a5d0d5e0"
E141_SHA = "96fc439a84e4befd0c4e07fe35212af0978b9071091832840c0a3752a7251ad8"
E143_SHA = "de03f1c6dd84a2a2e6c7ba0e96d4148e1e2c4a810e903e1f9d745e756543a36a"
E143_WORKER = "4ff3dac41c0d30bf5e471ae805ed931bb7d69f6e9661190b7a161badef713148"
FREEZE_SHA = "8991b2c372b27a66f120c2518ce11346bd56e6cf5a5643f0f34cd534003adcef"
SIDES = ("Recorded positive", "Recorded negative")
CELLS = {
    "wrong_sign": lambda r: r["primary_wrong"],
    "correct_sign": lambda r: not r["primary_wrong"],
    "wrong_all": lambda r: r["wrong_all"],
    "correct_all": lambda r: not r["wrong_any"],
    "arm_disagrees": lambda r: r["wrong_any"] and not r["wrong_all"],
}
FIELDS = ("record_year", "format", "site_role", "macrodissection", "grade")
SENDER_SCOPES = ("within_institution_grouped_oof", "unseen_institution_transfer")
BASE_SUMMARIZE = reference.summarize


def grade_rows(rows):
    return [r for r in rows if r["record_year"] in (2025, 2026)]


def fraction_projection(rows):
    values = np.asarray(
        [r["tumor_cell_fraction"] for r in rows if r["tumor_cell_fraction"] is not None]
    )
    return {
        "known": len(values),
        "missing": len(rows) - len(values),
        "median": float(np.median(values)) if len(values) >= 5 else None,
        "q25_q75": np.quantile(values, [0.25, 0.75]).tolist()
        if len(values) >= 5
        else None,
        "under_half": int((values < 0.50).sum()),
        "at_least_half": int((values >= 0.50).sum()),
    }


def describe(rows):
    result = {"slides": len(rows), "families": len({r["family"] for r in rows})}
    for field in FIELDS:
        subset = grade_rows(rows) if field == "grade" else rows
        result[field] = dict(
            Counter("Missing" if r[field] is None else str(r[field]) for r in subset)
        )
    result["tumor_cell_fraction"] = fraction_projection(rows)
    return result


def grade_support(wrong, correct):
    groups = {"wrong": grade_rows(wrong), "correct": grade_rows(correct)}
    cells = {}
    for status, rows in groups.items():
        cells[status] = {}
        for key, levels in (
            ("grade_3", {"G3"}),
            ("grades_1_and_2", {"G1", "G2"}),
            ("missing", {None}),
        ):
            subset = [r for r in rows if r["grade"] in levels]
            cells[status][key] = {
                "slides": len(subset),
                "families": len({r["family"] for r in subset}),
            }
    w, c = cells.values()
    w3, w12, wm = (w[k]["slides"] for k in ("grade_3", "grades_1_and_2", "missing"))
    c3, c12, cm = (c[k]["slides"] for k in ("grade_3", "grades_1_and_2", "missing"))
    w_total, c_total = len(groups["wrong"]), len(groups["correct"])
    observed = w3 / (w3 + w12) - c3 / (c3 + c12)
    lower = w3 / w_total - (c3 + cm) / c_total
    upper = (w3 + wm) / w_total - c3 / c_total
    sufficient = all(
        cells[k][g]["families"] >= minimum
        for k, minimum in (("wrong", 5), ("correct", 10))
        for g in ("grade_3", "grades_1_and_2")
    )
    interval = None
    if sufficient:
        known = [
            r for group in groups.values() for r in group if r["grade"] is not None
        ]
        grade3 = np.array([r["grade"] == "G3" for r in known])
        is_wrong = np.array([r["wrong_all"] for r in known])
        families = np.array([r["family"] for r in known])
        draws = reference.stratified_record_draws(is_wrong, families, 2000, 38920261206)
        interval = percentile(
            [
                grade3[d][is_wrong[d]].mean() - grade3[d][~is_wrong[d]].mean()
                for d in draws
            ]
        )
    return {
        "cells": cells,
        "complete_case_grade3_share_wrong_minus_correct": observed,
        "grade3_share_difference_missingness_bounds": [lower, upper],
        "conditional_family_bootstrap_ci95": interval,
        "predeclared_family_support_passed": sufficient,
    }


def crosstab(args, prior):
    rows, _ = source_projection(args.e141_worker, args.e141)
    strict, grade = {}, {}
    for side in SIDES:
        rows_by_cell = {}
        summary = {}
        for name, pick in CELLS.items():
            rows_by_cell[name] = [
                r for r in rows if r["side"] == side and r["strong"] and pick(r)
            ]
            if name == "arm_disagrees":
                if (
                    len(rows_by_cell[name])
                    != prior["sides"][side]["arm_disagrees_count"]
                ):
                    raise ValueError(f"E141 disagreement count changed for {side}")
                continue
            current = describe(rows_by_cell[name])
            expected = prior["sides"][side][name]
            for key, value in current.items():
                if key == "families" and key not in expected:
                    continue
                if key == "tumor_cell_fraction" and value["known"] >= 5:
                    np.testing.assert_allclose(
                        value["q25_q75"], expected[key]["q25_q75"], rtol=0, atol=1e-15
                    )
                    value["q25_q75"] = expected[key]["q25_q75"]
                if expected[key] != value:
                    raise ValueError(
                        f"E141 aggregate mismatch in {side}, {name}, {key}"
                    )
            summary[name] = current
        strict[side] = {name: summary[name] for name in ("wrong_all", "correct_all")}
        strict[side]["arm_disagrees_count"] = len(rows_by_cell["arm_disagrees"])
        grade[side] = grade_support(
            rows_by_cell["wrong_all"], rows_by_cell["correct_all"]
        )
    return {
        "counts": strict,
        "grade_3_contrast_by_recorded_side": grade,
        "e141_grouped_counts_exact": True,
    }


def percentile(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def extend_summary(y, family, scores, iterations, seed, *, with_interval=True):
    summary = BASE_SUMMARIZE(
        y, family, scores, iterations, seed, with_interval=with_interval
    )
    if not summary["paired_intervals_available"]:
        return summary
    sign = y >= 0
    draws = reference.stratified_record_draws(sign, family, iterations, seed)
    intervals = {}
    for arm, pred in zip(reference.ARMS, scores.T, strict=True):
        auc = reference.auc_draws(sign, pred, draws)
        for i in (0, len(draws) // 2, len(draws) - 1):
            subset = draws[i]
            np.testing.assert_allclose(
                auc[i], roc_auc_score(sign[subset], pred[subset]), rtol=0, atol=1e-14
            )
        intervals[arm] = percentile(auc)
    applied = scores[:, 2] - scores[:, 1]
    offset_means = np.array([applied[d].mean() for d in draws])
    for i in (0, len(draws) // 2, len(draws) - 1):
        weights = np.bincount(draws[i], minlength=len(applied))
        np.testing.assert_allclose(
            offset_means[i], weights @ applied / weights.sum(), rtol=0, atol=1e-14
        )
    summary["extension"] = {
        "marginal_auroc_ci95": intervals,
        "assessment_mix_mean_applied_offset_ci95": percentile(offset_means),
        "reproduced_mean_offset_from_score_delta": float(applied.mean()),
    }
    return summary


def sender_intervals(args, prior):
    reference.checked(Path(reference.__file__), E143_WORKER)
    lock = reference.read_json(args.e143_lock, reference.LOCK_SHA)
    freeze = reference.read_json(args.freeze, FREEZE_SHA)
    meta = reference.metadata(args, lock)
    _, _, slides, _, family, fold, domain, states = meta
    if reference.metadata_freeze(lock, slides, family, fold, domain, states) != freeze:
        raise ValueError("E143 assessment and training support changed")
    with (
        patch.object(reference, "summarize", extend_summary),
        threadpool_limits(limits=2, user_api="blas"),
    ):
        replay = reference.execute(args, lock, meta, freeze)
    result = {}
    for scope in SENDER_SCOPES:
        result[scope] = {}
        for group, values in replay[scope].items():
            ext = values.pop("extension", {})
            if values != prior[scope][group]:
                raise ValueError(f"E143 replay mismatch in released group {group}")
            row = {
                "slides": values["slides"],
                "families": values["normalized_families"],
                "metrics": values["metrics"],
                **ext,
            }
            if scope == SENDER_SCOPES[0]:
                offsets = list(values["estimated_offset_by_assessment_fold"].values())
                applied_mean = values["mean_applied_offset"]
                if ext:
                    np.testing.assert_allclose(
                        ext["reproduced_mean_offset_from_score_delta"],
                        applied_mean,
                        rtol=0,
                        atol=1e-14,
                    )
                row.update(
                    mean_applied_offset=applied_mean,
                    fold_offset_range=[min(offsets), max(offsets)],
                    positive_folds=sum(x > 0 for x in offsets),
                    negative_folds=sum(x < 0 for x in offsets),
                )
            else:
                if values["applied_institution_offset"] != 0 or (
                    ext and ext["assessment_mix_mean_applied_offset_ci95"] != [0, 0]
                ):
                    raise ValueError("Held sender's offset differs from exact zero")
                row["mean_applied_offset"] = 0.0
            result[scope][group] = row
        if set(result[scope]) != set(prior[scope]) or len(result[scope]) != 9:
            raise ValueError("E143 released site set changed")
    return {
        "assessments": result,
        "e143_site_points_and_paired_intervals_exact": True,
        "independent_rank_and_offset_bootstrap_arithmetic_checked": True,
        "original_raw_grouped_oof_parity_max_abs": replay[
            "raw_grouped_oof_parity_e14_max_abs"
        ],
        "original_global_grouped_oof_parity_max_abs": replay[
            "global_grouped_oof_parity_e102_max_abs"
        ],
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "lock",
        "e141",
        "e141-worker",
        "e143",
        "e143-lock",
        "freeze",
        "pool",
        "e14",
        "e102",
        "crosswalk",
        "output",
    ):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    reference.checked(args.lock, LOCK_SHA)
    e141 = reference.read_json(args.e141, E141_SHA)
    e143 = reference.read_json(args.e143, E143_SHA)
    result = {
        "experiment": "E389",
        "protocol_sha256": LOCK_SHA,
        "worker_sha256": reference.file_digest(Path(__file__)),
        "strong_crosstab": crosstab(args, e141),
        "sender_intervals": sender_intervals(args, e143),
        "source_reports_sha256": {"E141": E141_SHA, "E143": E143_SHA},
        "original_development_slide_count": 1428,
        "no_archived_validation_or_held_test_outcomes_used": True,
    }
    reference.save_json(args.output, result)


if __name__ == "__main__":
    main()
