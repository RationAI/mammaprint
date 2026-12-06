"""Test whether cached compartment weight summaries improve a calibrated CM5 ridge."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import show_config as scipy_config
from threadpoolctl import threadpool_info, threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import check_file, load_l2
from scripts.ml.run_l1_or_validation import load_cohorts
from scripts.ml.run_l2_cm5_mutils_context import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    WEIGHT_FLOOR,
)
from scripts.ml.run_l2_cm5_mutils_surrogate import (
    canonical_family,
    csv_rows,
    json_lock,
    publish,
)
from scripts.ml.run_l2_cm5_mutils_til_context import evaluate
from scripts.ml.run_l2_cm5_score_shape import verify_baseline
from scripts.ml.run_l2_cm5_soft_sign import ALPHA, base_heads, purged_indices


FOLDS = 5
STAGE_TWO_ALPHA = 10.0
WEIGHT_TOLERANCE = 1e-10
RAW = "l2_cm5"
CALIBRATED = "calibrated_mean"
OLD = "calibrated_plus_old_epithelium"
STUDENT = "calibrated_plus_student_epithelium"
TIL = "calibrated_plus_constrained_til"
JOINT = "calibrated_plus_joint_pupils"
SUMMARY_NAMES = (
    "old_epi_mean",
    "old_epi_sd",
    "student_epi_mean",
    "student_epi_sd",
    "til_mean",
    "til_sd",
)
ARMS = {
    CALIBRATED: (0,),
    OLD: (0, 1, 2),
    STUDENT: (0, 3, 4),
    TIL: (0, 5, 6),
    JOINT: (0, 3, 4, 5, 6),
}
PRIMARY = ((JOINT, CALIBRATED), (TIL, OLD))
SECONDARY = (
    (OLD, CALIBRATED),
    (STUDENT, CALIBRATED),
    (TIL, CALIBRATED),
    (STUDENT, OLD),
    (JOINT, STUDENT),
    (JOINT, TIL),
    (CALIBRATED, RAW),
)


def manifest_sources(spec, base, is_til):
    config = json_lock(spec["config"])
    manifest_path = check_file(spec["manifest"])
    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest["config_sha256"] != spec["config"]["sha256"]
        or manifest["train_slides"] != base["counts"][0]
        or manifest["validation_slides"] != base["counts"][1]
        or manifest["pupil_heads_sha256"] != config["pupil_heads"]["sha256"]
        or manifest["tile_weight_floor"] != WEIGHT_FLOOR
        or manifest["folds"] != FOLDS
        or manifest["alpha"] != ALPHA
        or not manifest["all_cm5_mean_count_parity"]
    ):
        raise ValueError(
            "Source context run does not reproduce its frozen configuration"
        )
    if (
        is_til
        and manifest["til_pupil_heads_sha256"] != config["til_pupil_heads"]["sha256"]
    ):
        raise ValueError("TIL pupil parameters differ from the frozen source lock")
    for key in ("counts", "embedding_width", "mapping_sha256"):
        if config[key] != base[key]:
            raise ValueError(f"Context run and local cohort disagree on {key}")
    for key in ("reference_roster", "l2_cm5_cache", "frozen_head"):
        if config[key]["sha256"] != base[key]["sha256"]:
            raise ValueError(f"Context run and local cohort disagree on {key}")
    return config, manifest, manifest_path.parent


def coverage_rows(path, manifest, split):
    name = f"coverage-{split}.private.csv"
    return csv_rows(
        check_file({"path": path / name, "sha256": manifest["artifacts"][name]})
    )


def join_summaries(epi_rows, til_rows, slides, count, folds):
    """Use exactly one row per archived slide and verify the shared epithelial weights."""
    epi = {r["slide_id"]: r for r in epi_rows}
    til = {r["slide_id"]: r for r in til_rows}
    if (
        len(epi) != len(epi_rows)
        or len(til) != len(til_rows)
        or set(epi) != set(til)
        or set(epi) != set(slides)
    ):
        raise ValueError("Context summary rows must match the exact slide roster")
    joined = np.empty((len(slides), len(folds), len(SUMMARY_NAMES)))
    maximum_epithelial_delta = 0.0
    for index, (slide, expected_n) in enumerate(zip(slides, count, strict=True)):
        a, b = epi[slide], til[slide]
        if expected_n <= 0 or any(
            int(r[column]) != expected_n
            for r, column in (
                (a, "tiles"),
                (a, "aligned_epi_tiles"),
                (b, "tiles"),
                (b, "pupil_scored_tiles"),
            )
        ):
            raise ValueError("Pupil summary counts differ from the archived CM5 bag")
        old = [float(a["old_epi_mean_weight"]), float(a["old_epi_weight_sd"])]
        for column, fold in enumerate(folds):
            e21 = np.array(
                [a[f"pupil_{fold}_mean_weight"], a[f"pupil_{fold}_weight_sd"]],
                dtype=float,
            )
            e24 = np.array(
                [b[f"pupil_{fold}_epi_mean_weight"], b[f"pupil_{fold}_epi_weight_sd"]],
                dtype=float,
            )
            residue = float(np.max(np.abs(e21 - e24)))
            if not np.isfinite(residue) or residue > WEIGHT_TOLERANCE:
                raise ValueError(
                    "Learned epithelial pupil mean or SD disagrees between E21 and E24"
                )
            maximum_epithelial_delta = max(maximum_epithelial_delta, residue)
            til_pair = [
                float(b[f"pupil_{fold}_til_mean_weight"]),
                float(b[f"pupil_{fold}_til_weight_sd"]),
            ]
            joined[index, column] = [*old, *e21, *til_pair]
    means, sds = joined[..., ::2], joined[..., 1::2]
    if (
        not np.isfinite(joined).all()
        or (means < WEIGHT_FLOOR - WEIGHT_TOLERANCE).any()
        or (means > 1 + WEIGHT_TOLERANCE).any()
        or (sds < 0).any()
        or (sds > (1 - WEIGHT_FLOOR) / 2 + WEIGHT_TOLERANCE).any()
    ):
        raise ValueError("Invalid bounded weight summary")
    return joined, maximum_epithelial_delta


def meta_fit(
    x, gram, target, family, fold_id, fit, assess, train_summaries, assess_summaries
):
    """Cross-fit each numeric training score, then fit a small standardized ridge."""
    initial_rows = len(fit)
    fit = purged_indices(family, fit, assess)
    labels = target[:, None]
    inner_scores = np.full(len(fit), np.nan)
    inner_audit = []
    for fold in np.unique(fold_id[fit]):
        hold = fold_id[fit] == fold
        held_rows = fit[hold]
        candidates = fit[~hold]
        inner_fit = purged_indices(family, candidates, held_rows)
        if not len(inner_fit):
            raise ValueError("Empty purged inner fit")
        w, b = base_heads(x, gram, labels, inner_fit)
        inner_scores[hold] = (x[held_rows] @ w + b)[:, 0]
        inner_audit.append(
            {
                "inner_fold": int(fold),
                "held_rows": len(held_rows),
                "fit_rows": len(inner_fit),
                "purged_fit_rows": len(candidates) - len(inner_fit),
            }
        )
    if not np.isfinite(inner_scores).all():
        raise ValueError("Inner cross-fits did not cover all meta training rows")
    w, b = base_heads(x, gram, labels, fit)
    raw = (x[assess] @ w + b)[:, 0]
    training = np.column_stack((inner_scores, train_summaries[fit]))
    held = np.column_stack((raw, assess_summaries))
    center = training.mean(axis=0)
    scale = training.std(axis=0)
    if scale[0] <= 1e-12:
        raise ValueError("Degenerate cross-fitted slide scores")
    scale = np.where(scale > 1e-12, scale, 1.0)
    z_train = (training - center) / scale
    z_held = (held - center) / scale
    outputs = {RAW: raw}
    for name, columns in ARMS.items():
        w2, b2 = ridge_path(z_train[:, columns], target[fit], (STAGE_TWO_ALPHA,))
        outputs[name] = (z_held[:, columns] @ w2 + b2)[:, 0]
    return (
        outputs,
        {"fit_rows": len(fit), "purged_fit_rows": initial_rows - len(fit)},
        inner_audit,
    )


def strong_counts(scope, target, outputs):
    subset = np.abs(target) >= 0.30
    labels = target >= 0
    return [
        {
            "scope": scope,
            "arm": name,
            "strong_slides": int(subset.sum()),
            "strong_a_wrong": int(np.count_nonzero(subset & labels & (scores < 0))),
            "strong_b_wrong": int(np.count_nonzero(subset & ~labels & (scores >= 0))),
            "strong_index_mae": float(np.abs(target[subset] - scores[subset]).mean()),
        }
        for name, scores in outputs.items()
    ]


def blas_configuration(workers):
    pools = [row for row in threadpool_info() if row["user_api"] == "blas"]
    if pools and all(row["num_threads"] <= workers for row in pools):
        return {row["internal_api"]: row["num_threads"] for row in pools}
    backends = [
        show(mode="dicts")["Build Dependencies"]["blas"]["name"].lower()
        for show in (np.show_config, scipy_config)
    ]
    if backends == ["accelerate", "accelerate"] and os.getenv(
        "VECLIB_MAXIMUM_THREADS"
    ) == str(workers):
        return {"accelerate_configured_via_environment": workers}
    raise ValueError("Run with the requested BLAS thread cap configured before imports")


def run(lock_path, output, workers):
    submitted = perf_counter()

    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("At least one CPU thread is required")
    lock = json.loads(lock_path.read_bytes())
    if file_digest(Path(__file__)) != lock["worker"]["sha256"]:
        raise ValueError("Worker code differs from the frozen input lock")
    base = json_lock(lock["base"])
    e21_cfg, e21, e21_path = manifest_sources(lock["e21"], base, False)
    e24_cfg, e24, e24_path = manifest_sources(lock["e24"], base, True)
    if (
        e21_cfg["l2_cm5"] != e24_cfg["l2_cm5"]
        or e21["pupil_heads_sha256"] != e24["pupil_heads_sha256"]
    ):
        raise ValueError(
            "E21 and E24 did not use the same CM5 archive and epithelial pupil"
        )
    roster = load_reference_roster(base)
    cohorts = load_cohorts(base, roster)
    training, validation = cohorts["train"], cohorts["val"]
    counts = [len(training.slides), len(validation.slides)]
    if counts != base["counts"]:
        raise ValueError("Development split count mismatch")
    slides = np.asarray(training.slides + validation.slides)
    records = np.r_[training.records, validation.records]
    target = np.r_[training.target, validation.target]
    family = np.array([canonical_family(s) for s in records])
    split = np.repeat(("train", "val"), counts)
    fold_id = np.array([roster[s]["fold"] for s in slides])
    train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    folds = reference_training_folds(target[train], fold_id[train], FOLDS)
    x, count = load_l2(
        base["l2_cm5_cache"], slides, records, target, split, base["embedding_width"]
    )
    parity, summaries, scopes, fold_audits, inner_audits = {}, {}, [], [], []
    for partition, rows, heads, core_key in (
        ("train", train, range(FOLDS + 1), "train_core_tiles"),
        ("val", val, (0,), "validation_core_tiles"),
    ):
        summaries[partition], parity[partition] = join_summaries(
            coverage_rows(e21_path, e21, partition),
            coverage_rows(e24_path, e24, partition),
            slides[rows],
            count[rows],
            heads,
        )
        if count[rows].sum() != e21[core_key] or count[rows].sum() != e24[core_key]:
            raise ValueError("Source context tile totals do not reconcile")

    oof = {arm: np.full(len(train), np.nan) for arm in (RAW, *ARMS)}
    with threadpool_limits(limits=workers, user_api="blas"):
        blas = blas_configuration(workers)
        gram = x @ x.T
        w, b = base_heads(x, gram, target[:, None], train)
        _, archive_error = verify_baseline(
            base, {(): (w[:, 0], float(b[0]))}, x, val, validation
        )
        for fold, (keep, out) in enumerate(folds, start=1):
            scope = f"train_fold_{fold}"
            train_summary = summaries["train"][:, fold]
            scores, audit, inner = meta_fit(
                x,
                gram,
                target,
                family,
                fold_id,
                train[keep],
                train[out],
                train_summary,
                train_summary[out],
            )
            for arm, expected in scores.items():
                oof[arm][out] = expected
            scopes.append((scope, target[train[out]], family[train[out]], scores))
            fold_audits.append({"scope": scope, "pupil_fold": fold, **audit})
            inner_audits.extend({"scope": scope, **row} for row in inner)
        archived, audit, inner = meta_fit(
            x,
            gram,
            target,
            family,
            fold_id,
            train,
            val,
            summaries["train"][:, 0],
            summaries["val"][:, 0],
        )
        fold_audits.append({"scope": "archived_val", "pupil_fold": 0, **audit})
        inner_audits.extend({"scope": "archived_val", **row} for row in inner)
        if any(not np.isfinite(values).all() for values in oof.values()):
            raise ValueError("Outer predictions do not cover the full training cohort")
        scopes.extend(
            (
                ("train_oof", target[train], family[train], oof),
                ("archived_val", target[val], family[val], archived),
            )
        )
        metrics, comparisons = evaluate(scopes, (*PRIMARY, *SECONDARY))
    strong = [
        row
        for scope, y, _, scores in scopes[-2:]
        for row in strong_counts(scope, y, scores)
    ]
    private = [
        {
            "split": split[index],
            "slide_id": slides[index],
            "record_num": records[index],
            "target": target[index],
            "fold": fold_id[index],
            **{arm: values[p] for arm, values in predictions.items()},
        }
        for rows, predictions in ((train, oof), (val, archived))
        for p, index in enumerate(rows)
    ]

    def write(stage):
        for name, rows in (
            ("metrics.csv", metrics),
            ("comparisons.csv", comparisons),
            ("folds.csv", fold_audits),
            ("inner_folds.csv", inner_audits),
            ("strong_index.csv", strong),
            ("predictions.private.csv", private),
        ):
            write_rows(stage / name, rows)

    publish(
        output,
        {
            "scope": "grouped_outer_training_oof_with_fixed_retrospective_validation",
            "config_sha256": file_digest(lock_path),
            "worker_sha256": file_digest(Path(__file__)),
            "input_manifest_sha256": {
                name: lock[name]["manifest"]["sha256"] for name in ("e21", "e24")
            },
            "train_slides": counts[0],
            "validation_slides": counts[1],
            "train_core_tiles": int(count[train].sum()),
            "validation_core_tiles": int(count[val].sum()),
            "stage_one_alpha": ALPHA,
            "stage_two_alpha": STAGE_TWO_ALPHA,
            "summary_columns": SUMMARY_NAMES,
            "primary_comparisons": PRIMARY,
            "secondary_comparisons": SECONDARY,
            "epithelial_summary_parity_max_abs_difference": parity,
            "epithelial_summary_parity_atol": WEIGHT_TOLERANCE,
            "unpurged_l2_cm5_archived_parity_max_abs_difference": archive_error,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "blas": blas,
            "elapsed_seconds": perf_counter() - submitted,
        },
        write,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", default=2, type=int)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.config, args.output, args.workers)


if __name__ == "__main__":
    main()
