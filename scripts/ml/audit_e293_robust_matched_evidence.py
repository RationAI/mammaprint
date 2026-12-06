"""Fit the fixed E06 residual-loss contrast and replay the sealed E283 tile pairs."""

import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e258_contiguous_adverse_layout as prior
from scripts.ml import audit_e283_matched_high_cancer as matched
from scripts.ml import run_l2_cm5_robust_index as robust
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
    validation_metrics,
)
from scripts.ml.run_e133_mask_compartment_fusion import DEVELOPMENT, training_span
from scripts.ml.run_e143_sending_institution_calibration import save_json
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


ARMS = ("raw_alpha100", "huber_0.20", "penalty_matched_0.20")
TOL = 1e-10


def load_training(pool, e14):
    with (
        np.load(e14, allow_pickle=False) as proof,
        ZipFile(pool) as archive,
        np.load(pool, allow_pickle=False) as policies,
    ):
        slides = training_span(archive, "slide_ids", (DEVELOPMENT,))
        records = training_span(archive, "records", (DEVELOPMENT,))
        splits = training_span(archive, "splits", (DEVELOPMENT,))
        order = np.argsort(slides, kind="stable")
        slides = slides[order]
        families = np.asarray([canonical_family(row) for row in records[order]])
        ids = policies["policy_ids"].tolist()
        x = training_span(
            archive,
            "features",
            (len(ids), DEVELOPMENT, 2560),
            ids.index("cm5"),
            np.dtype("float32"),
        )[order].astype("float64")
        y, folds = proof["target"], proof["folds"]
        expected = proof["pred_100"][0]
        np.testing.assert_array_equal(slides, proof["slides"])
        np.testing.assert_array_equal(families, proof["families"])
    assert len(set(slides)) == 1428 and len(set(families)) == 1413
    assert (splits == "train").all() and set(folds) == set(range(1, 6))
    return slides, families, folds, x, y, expected


def fit_folds(x, target, folds, families):
    scores = np.full((len(x), len(ARMS)), np.nan)
    heads, audit = {}, {}
    gram = x @ x.T
    for fold in sorted(set(folds)):
        held = np.flatnonzero(folds == fold)
        original_fit = np.flatnonzero(folds != fold)
        fit = purged_indices(families, original_fit, held)
        assert not set(families[fit]) & set(families[held])
        x_fit, y_fit = x[fit], target[fit]
        g_fit = gram[np.ix_(fit, fit)]
        raw = robust.RidgeHead(
            *robust.fit_weighted(x_fit, g_fit, y_fit, np.ones(len(fit)))
        )
        huber, weights, convergence, _ = robust.fit_huber(
            x_fit, g_fit, y_fit, raw, 0.20
        )
        control = robust.RidgeHead(
            *robust.fit_weighted(x_fit, g_fit, y_fit, np.full(len(fit), weights.mean()))
        )
        heads[fold] = dict(zip(ARMS, (raw, huber, control), strict=True))
        scores[held] = np.column_stack(
            [head.score(x[held]) for head in heads[fold].values()]
        )
        audit[int(fold)] = {
            "fit": len(fit),
            "held": len(held),
            "family_purged": len(original_fit) - len(fit),
            **convergence,
        }
    assert np.isfinite(scores).all()
    return scores, heads, audit


def full_training_report(target, families, scores):
    signs = target >= 0
    draws = stratified_record_draws(signs, families, 2000, 29320261206)
    predictions = dict(zip(ARMS, scores.T, strict=True))
    metrics = {arm: validation_metrics(target, p) for arm, p in predictions.items()}
    auc = {arm: auc_draws(signs, p, draws) for arm, p in predictions.items()}
    error = {arm: np.abs(p - target) for arm, p in predictions.items()}
    wrong = {arm: (p >= 0) != signs for arm, p in predictions.items()}
    sides = {
        "all": np.ones(len(target), dtype=bool),
        "strong_positive": target >= 0.30,
        "strong_negative": target <= -0.30,
    }
    for arm, values in wrong.items():
        metrics[arm]["wrong_at_zero"] = int(values.sum())
    comparisons = []
    for arm, ref in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[1], ARMS[2])):
        error_delta = error[arm] - error[ref]
        analyses = {
            label: {
                "slides": int(side.sum()),
                "corrected": int((side & wrong[ref] & ~wrong[arm]).sum()),
                "introduced": int((side & ~wrong[ref] & wrong[arm]).sum()),
            }
            for label, side in sides.items()
        }
        comparisons.append(
            {
                "arm": arm,
                "baseline": ref,
                "delta_auroc": metrics[arm]["val_auroc"] - metrics[ref]["val_auroc"],
                "delta_auroc_ci95": np.quantile(
                    auc[arm] - auc[ref], [0.025, 0.975]
                ).tolist(),
                "delta_index_mae": float(error_delta.mean()),
                "delta_index_mae_ci95": np.quantile(
                    [error_delta[d].mean() for d in draws], [0.025, 0.975]
                ).tolist(),
                "sign_changes": analyses,
            }
        )
    return {
        "slides": len(target),
        "normalized_families": len(set(families)),
        "arms": metrics,
        "paired": comparisons,
    }


def bag_replay(args, pins, slides, folds, training_x, target, scores, heads):
    frozen = prior.read(
        prior.REPORT / "e283-matched-high-cancer-lock.json", pins["e283_lock"]
    )
    e258 = prior.read(
        prior.REPORT / "e258-contiguous-adverse-layout-lock.json",
        frozen["source_sha256"]["e258_lock"],
    )["source_sha256"]
    e193 = prior.load_worker(prior.E193, e258["e193_complete_bag_reader"], "e293_bags")
    e221 = prior.load_worker(
        prior.E221, e258["e221_float32_bound_worker"], "e293_bound"
    )
    inputs = prior.read(
        prior.REPORT / "e193-fixed-tissue-removal-bands-lock.json",
        e258["e193_input_lock"],
    )["inputs_sha256"]
    known = prior.read(
        prior.REPORT / "e283-matched-high-cancer-results.json", pins["e283_aggregate"]
    )["phases"]
    selected = prior.read(args.selection, pins["e48_selection"])
    geometry = prior.pinned(args.geometry, frozen["source_sha256"]["e265_geometry"])
    case_rows = {slide: row for row, slide in enumerate(slides)}
    grouped = {
        phase: {
            side: {arm: [] for arm in ARMS}
            for side in (
                "selected_grouped_OOF_high",
                "selected_grouped_OOF_low",
            )
        }
        for phase in matched.PHASES
    }
    with (
        np.load(args.plan, allow_pickle=False) as plan,
        np.load(geometry, allow_pickle=False) as masks,
    ):
        meta = json.loads(str(plan["metadata"].item()))
        assert meta["geometry_sha256"] == frozen["source_sha256"]["e265_geometry"]
        assert (
            meta["lock_sha256"] == pins["e283_lock"]
            and not meta["used_head_or_outcome"]
        )
        for i, (case, bag) in enumerate(
            zip(selected, e193.training_inputs(inputs), strict=True)
        ):
            row = case_rows[case["slide_id"]]
            fold = folds[row]
            assert fold == case["fold"] and target[row] == bag["reference"]
            x, sign = bag["x"], bag["sign"]
            tag = f"p{i}"
            np.testing.assert_array_equal(masks[f"{tag}_xy"], bag["xy"])
            np.testing.assert_array_equal(masks[f"{tag}_tissue"], bag["score"])
            np.testing.assert_array_equal(
                x.mean(axis=0).astype("float32"), training_x[row]
            )
            assert abs(bag["baseline"] - scores[row, 0]) <= TOL
            tissue = masks[f"{tag}_tissue"].astype(float)
            cancer = masks[f"{tag}_mask"][:, 1].astype(float)
            side = (
                "selected_grouped_OOF_high" if sign > 0 else "selected_grouped_OOF_low"
            )
            for name, head in heads[fold].items():
                w, b = head.weights, head.intercept
                score, uncast = matched.fixed.apply_direct(
                    np.zeros(len(x), bool), x, w, b
                )
                assert abs(score - scores[row, ARMS.index(name)]) <= TOL
                evidence = x @ w
                centered = evidence - evidence.mean()
                bound = e221.numeric_bound_fp32(x, w, b)
                for phase in matched.PHASES:
                    details = matched.score_phase(
                        dict(bag, w=w, b=b),
                        score,
                        uncast,
                        centered,
                        plan[f"{tag}_{phase}_pairs"],
                        plan[f"{tag}_{phase}_blocks"],
                        tissue,
                        cancer,
                        bound,
                    )
                    grouped[phase][side][name].append(
                        (details, bool((score >= 0) == (sign > 0)))
                    )
    for phase, groups in grouped.items():
        for panel, models in groups.items():
            baseline = models[ARMS[0]]
            original = known[phase]["panels"][panel]
            result = {}
            for arm, rows in models.items():
                effects, correct = zip(*rows, strict=True)
                direction = [matched.direction(x) for x in effects]
                result[arm] = {
                    "bags": len(rows),
                    "intact_correct": sum(correct),
                    "median_raw_target_minus_comparator_evidence": float(
                        np.median(
                            [
                                effect["raw_target_minus_comparator_evidence"]
                                for effect in effects
                            ]
                        )
                    ),
                    "median_signed_target_minus_comparator_removal_shift": float(
                        np.median(
                            [
                                effect[
                                    "assay_signed_target_minus_comparator_removal_shift"
                                ]
                                for effect in effects
                            ]
                        )
                    ),
                    "toward_and_better": sum(
                        d["target_removal_moved_toward_recorded_sign"]
                        and d["target_removal_beats_equal_dose_comparator"]
                        for d in direction
                    ),
                    "raw_advantage_direction_agreement": int(
                        sum(
                            np.sign(
                                effect[
                                    "assay_signed_target_minus_comparator_removal_shift"
                                ]
                            )
                            == np.sign(
                                raw[
                                    "assay_signed_target_minus_comparator_removal_shift"
                                ]
                            )
                            for effect, (raw, _) in zip(effects, baseline, strict=True)
                        )
                    ),
                    "deletion_arms": {
                        role: {
                            "median_assay_signed_index_shift": float(
                                np.median(
                                    [
                                        e["arms"][role]["assay_signed_index_shift"]
                                        for e in effects
                                    ]
                                )
                            ),
                            "corrected": sum(
                                not ok and e["arms"][role]["sign_changed"]
                                for e, ok in rows
                            ),
                            "introduced": sum(
                                ok and e["arms"][role]["sign_changed"] for e, ok in rows
                            ),
                        }
                        for role in ("target", "comparator")
                    },
                }
            raw = result[ARMS[0]]
            assert raw["bags"] == original["support"]["supported_bags"]
            assert (
                raw["toward_and_better"]
                == original["direction_counts"][
                    "target_removal_both_toward_and_better_than_comparator"
                ]
            )
            for key in (
                "raw_target_minus_comparator_evidence",
                "assay_signed_target_minus_comparator_removal_shift",
            ):
                label = "median_" + key.replace("assay_signed", "signed")
                assert abs(raw[label] - original["bag_medians"][key]) <= TOL
            grouped[phase][panel] = result
    return grouped


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "pool", "e14", "geometry", "plan", "selection", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    pins = prior.read(args.lock, args.lock_sha256)["pins"]
    prior.pinned(Path(robust.__file__), pins["e06_huber_worker"])
    prior.pinned(args.plan, pins["e283_plan"])
    with threadpool_limits(limits=2, user_api="blas"):
        slides, families, folds, x, y, expected = load_training(
            prior.pinned(args.pool, pins["pool"]),
            prior.pinned(args.e14, pins["e14_training_only"]),
        )
        scores, heads, folds_audit = fit_folds(x, y, folds, families)
        raw_parity = float(np.max(np.abs(scores[:, 0] - expected)))
        assert raw_parity <= TOL
        result = {
            "experiment": "E293",
            "lock_sha256": args.lock_sha256,
            "worker_sha256": prior.sha(Path(__file__)),
            "raw_oof_max_abs_E14": raw_parity,
            "folds": folds_audit,
            "training_grouped_oof": full_training_report(y, families, scores),
            "fixed_matches_on_selected_training_bags": bag_replay(
                args, pins, slides, folds, x, y, scores, heads
            ),
        }
    save_json(args.output, result)


if __name__ == "__main__":
    main()
