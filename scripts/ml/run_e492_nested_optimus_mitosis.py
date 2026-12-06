"""Fit the fixed seven-arm E492 comparison on the original training folds."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.e147_cluster_feature_contract import canonical_sha
from scripts.ml.e153_training_attestation import BOUND, verify_proof
from scripts.ml.fit_magnification_mask_screen import (
    directional_signs,
    reference_training_folds,
    stratified_record_draws,
    write_rows,
)
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.fit_tiling_values_mask_pools import bootstrap_metrics, point_estimates
from scripts.ml.record_families import canonical_family
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_assay_weighting import ALPHA as INCUMBENT_ALPHA
from scripts.ml.run_l2_cm5_assay_weighting import fit_weighted


ROOT = Path(__file__).resolve().parents[2]
ATTESTATION = (
    ROOT / "outputs/mask-error-driven-loop-20261205/e153-e130-training-attestation.json"
)
ATTESTATION_SHA = "00c56b66991bc590ef979f126a5effa4c40bcc333481cca4c1e6d044d4d23208"
TRAIN_ROWS = 1428
DRAWS = 2000
SEED = 20261206
NORMALIZED_ALPHA = 1.0
THRESHOLDS = (0.0, 0.09383239644082322, 0.155319934171661, 0.24536759022176519)
WIDTHS = {"l2": 2560, "l1_virchow2": 2560, "l1_optimus_1": 1536}
KEYS = {"ids", "records", "folds", "target", "format", "years", "density", *WIDTHS}
INCUMBENT = "raw_l2_cm5_alpha100"
BRIDGE = "stack_l2_cm5"
VIRCHOW = "stack_l1_virchow2_cm5"
OPTIMUS = "stack_l1_optimus_1_cm5"
STACKS = dict(zip(WIDTHS, (BRIDGE, VIRCHOW, OPTIMUS), strict=True))
ARMS = (INCUMBENT, *(arm for a in STACKS.values() for arm in (a, a + "_mitosis")))
CONTRASTS = (
    ("primary", OPTIMUS, INCUMBENT),
    ("primary", OPTIMUS + "_mitosis", OPTIMUS),
    ("secondary", OPTIMUS, VIRCHOW),
    ("secondary", OPTIMUS + "_mitosis", VIRCHOW + "_mitosis"),
    ("secondary", VIRCHOW + "_mitosis", VIRCHOW),
    ("secondary", BRIDGE, INCUMBENT),
    ("secondary", BRIDGE + "_mitosis", BRIDGE),
    ("secondary", OPTIMUS + "_mitosis", INCUMBENT),
    ("secondary", OPTIMUS, BRIDGE),
    ("secondary", OPTIMUS + "_mitosis", BRIDGE + "_mitosis"),
)


@dataclass(frozen=True)
class Training:
    ids: np.ndarray
    families: np.ndarray
    folds: np.ndarray
    target: np.ndarray
    formats: np.ndarray
    years: np.ndarray
    density: np.ndarray
    features: dict[str, np.ndarray]


def training_arrays(arrays, *, production):
    if set(arrays) != KEYS:
        raise ValueError(
            "The fit bundle must contain exactly the training input fields"
        )
    ids, records, folds, target, formats, years, density = (
        arrays[key]
        for key in ("ids", "records", "folds", "target", "format", "years", "density")
    )
    if ids.ndim != 1 or any(
        field.shape != ids.shape
        for field in (records, folds, target, formats, years, density)
    ):
        raise ValueError("The training vectors do not share one row axis")
    if (
        ids.dtype.kind != "U"
        or records.dtype.kind != "U"
        or len(set(ids)) != len(ids)
        or any(not v for v in ids)
        or any(not v for v in records)
        or (production and len(ids) != TRAIN_ROWS)
        or folds.dtype.kind not in "iu"
        or target.dtype.kind != "f"
        or not np.isfinite(target).all()
        or set(formats) != {"mrxs", "tiff"}
        or years.dtype.kind not in "iu"
        or not set(years) <= {2023, 2024, 2025, 2026}
        or density.dtype.kind not in "fiu"
        or not np.isfinite(density).all()
        or (density < 0).any()
    ):
        raise ValueError("Invalid training roster, index or mitosis metadata")
    feature_arrays = {key: arrays[key] for key in WIDTHS}
    for key, x in feature_arrays.items():
        if (
            x.ndim != 2
            or x.shape[0] != len(ids)
            or (production and x.shape[1] != WIDTHS[key])
            or x.dtype != np.float32
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid finite pooled embedding array: {key}")
    families = np.array([canonical_family(r) for r in records])
    reference_training_folds(target, folds, 5)
    return Training(
        ids, families, folds, target, formats, years, density, feature_arrays
    )


def base_scores(key, x, gram, target, fit, held):
    if key == "l2":
        weights, intercept = fit_weighted(
            x[fit], gram[np.ix_(fit, fit)], target[fit], np.ones(len(fit))
        )
        return x[held] @ weights + intercept
    scores, *_ = dual_predictions(gram, target, fit, held, (NORMALIZED_ALPHA,))
    return scores[:, 0]


def stacker_inputs(score, formats, years, format_levels, year_levels):
    return np.column_stack(
        (
            np.ones(len(score)),
            score,
            formats[:, None] == format_levels[1:],
            years[:, None] == year_levels[1:],
        )
    )


def fit_nested_optimus_mitosis(data):
    n = len(data.ids)
    all_rows = np.arange(n)
    y = data.target.astype(float)
    density = np.log1p(data.density.astype(float))
    predictions = {arm: np.full(n, np.nan) for arm in ARMS}
    folds = []
    matrices = {key: x.astype(float) for key, x in data.features.items()}
    grams = {key: x @ x.T for key, x in matrices.items()}
    for held_fold, fit, held in cross_validation(
        all_rows, data.folds, data.families, y
    ):
        inner = cross_validation(fit, data.folds, data.families, y)
        if {k for k, _, _ in inner} != set(range(1, 6)) - {held_fold}:
            raise ValueError("An outer fold needs four inner assessment folds")
        if not np.array_equal(np.sort(np.concatenate([h for _, _, h in inner])), fit):
            raise ValueError("Inner assessments do not cover the exact outer fit rows")
        format_levels = np.unique(data.formats[fit])
        year_levels = np.unique(data.years[fit])
        folds.extend(
            {
                "outer_fold": held_fold,
                "outer_assess_rows": len(held),
                "outer_fit_rows": len(fit),
                "outer_purged_rows": n - len(held) - len(fit),
                "inner_fold": inner_fold,
                "inner_fit_rows": len(inner_fit),
                "inner_assess_rows": len(inner_held),
                "inner_purged_rows_from_outer_fit": len(fit)
                - len(inner_fit)
                - len(inner_held),
                "formats_fit": ",".join(format_levels),
                "years_fit": ",".join(str(year) for year in year_levels),
            }
            for inner_fold, inner_fit, inner_held in inner
        )
        for key, arm in STACKS.items():
            x, gram = matrices[key], grams[key]
            outer_scores = base_scores(key, x, gram, y, fit, held)
            if key == "l2":
                predictions[INCUMBENT][held] = outer_scores
            inner_scores = np.full(n, np.nan)
            for _, inner_fit, inner_held in inner:
                inner_scores[inner_held] = base_scores(
                    key, x, gram, y, inner_fit, inner_held
                )
            train_x = stacker_inputs(
                inner_scores[fit],
                data.formats[fit],
                data.years[fit],
                format_levels,
                year_levels,
            )
            held_x = stacker_inputs(
                outer_scores,
                data.formats[held],
                data.years[held],
                format_levels,
                year_levels,
            )
            for suffix in ("", "_mitosis"):
                if suffix:
                    train_x = np.column_stack((train_x, density[fit]))
                    held_x = np.column_stack((held_x, density[held]))
                coef, _, rank, _ = np.linalg.lstsq(train_x, y[fit], rcond=None)
                if rank != train_x.shape[1]:
                    raise ValueError(
                        f"Degenerate stacker design in outer fold {held_fold}"
                    )
                predictions[arm + suffix][held] = held_x @ coef
    if not all(np.isfinite(score).all() for score in predictions.values()):
        raise ValueError("An arm lacks finite scores on all original held rows")
    return predictions, folds


def comparison_metrics(y, families, predictions, *, draws_count=DRAWS):
    draws = stratified_record_draws(y >= 0, families, draws_count, SEED)
    points = {arm: point_estimates(y, score) for arm, score in predictions.items()}
    boot = {
        arm: bootstrap_metrics(y, score, draws) for arm, score in predictions.items()
    }
    metrics = [
        {"scope": "train_oof", "arm": arm, "slides": len(y), **points[arm]}
        for arm in ARMS
    ]
    contrasts = []
    for priority, candidate, baseline in CONTRASTS:
        signs = directional_signs(y, predictions[baseline], predictions[candidate])
        contrasts.append(
            contrast_row(
                priority,
                "difference",
                candidate,
                baseline,
                {candidate: 1, baseline: -1},
                points,
                boot,
                signs,
            )
        )
    interaction = {
        OPTIMUS + "_mitosis": 1,
        OPTIMUS: -1,
        VIRCHOW + "_mitosis": -1,
        VIRCHOW: 1,
    }
    contrasts.append(
        contrast_row(
            "secondary",
            "mitosis_by_encoder_interaction",
            OPTIMUS,
            VIRCHOW,
            interaction,
            points,
            boot,
            None,
        )
    )
    return metrics, contrasts


def contrast_row(priority, kind, candidate, baseline, terms, points, boot, signs):
    row = {
        "scope": "train_oof",
        "priority": priority,
        "contrast": kind,
        "candidate": candidate,
        "baseline": baseline,
    }
    for position, metric in enumerate(("auroc", "index_mae")):
        delta = sum(coef * points[arm][metric] for arm, coef in terms.items())
        samples = sum(coef * boot[arm][position] for arm, coef in terms.items())
        low, high = np.quantile(samples, (0.025, 0.975))
        row.update(
            {
                f"delta_{metric}": float(delta),
                f"delta_{metric}_ci_low": float(low),
                f"delta_{metric}_ci_high": float(high),
            }
        )
    for output, group in (
        ("all", "all"),
        ("strong_positive_index", "high"),
        ("strong_negative_index", "low"),
    ):
        for field in (
            "slides",
            "baseline_misses",
            "candidate_misses",
            "corrected",
            "introduced",
        ):
            row[f"{output}_{field}"] = signs[group][field] if signs else None
    return row


def risk_coverage(target, predictions):
    event = target >= 0
    strong_index = np.abs(target) >= 0.30
    rows = []
    for arm, score in predictions.items():
        wrong = (score >= 0) != event
        for threshold in THRESHOLDS:
            answered = np.abs(score) >= threshold
            rows.append(
                {
                    "scope": "train_oof",
                    "arm": arm,
                    "threshold": threshold,
                    "slides": len(target),
                    "answered": int(answered.sum()),
                    "coverage": float(answered.mean()),
                    "agreement_answered": float((~wrong[answered]).mean())
                    if answered.any()
                    else None,
                    "agreement_deferred": float((~wrong[~answered]).mean())
                    if (~answered).any()
                    else None,
                    "coverage_nonnegative_index": float(answered[event].mean()),
                    "coverage_negative_index": float(answered[~event].mean()),
                    "wrong_answered": int((wrong & answered).sum()),
                    "strong_wrong_answered": int(
                        (wrong & answered & strong_index).sum()
                    ),
                }
            )
    return rows


def verify_incumbent(ids, prediction):
    proof = json.loads(
        check_file({"path": ATTESTATION, "sha256": ATTESTATION_SHA}).read_bytes()
    )
    source = proof["source"]
    if canonical_sha(ids.tolist()) != source["canonical_slide_order_sha256"]:
        raise ValueError(
            "Training input row order differs from the E153 E130 reference"
        )
    verify_proof(proof, prediction, source)
    return {"attestation_sha256": ATTESTATION_SHA, "rowwise_abs_bound": BOUND}


def load_inputs(config):
    input_path = check_file(config["inputs"])
    receipt = json.loads(check_file(config["inputs_manifest"]).read_bytes())
    if (
        receipt["experiment"] != "E492"
        or receipt["schema_version"] != 1
        or receipt["scope"] != "train_only"
        or receipt["training_rows"] != TRAIN_ROWS
        or receipt["inputs_npz_sha256"] != config["inputs"]["sha256"]
        or not re.fullmatch(r"[a-f0-9]{64}", receipt["source_lock_sha256"])
        or set(receipt["arrays"]) != KEYS
    ):
        raise ValueError("The fit bundle and exact training-only receipt disagree")
    with np.load(input_path, allow_pickle=False) as archive:
        if set(archive.files) != KEYS or len(archive.files) != len(KEYS):
            raise ValueError("Unexpected or duplicate training bundle arrays")
        arrays = {key: archive[key] for key in receipt["arrays"]}
    for key, array in arrays.items():
        actual = {
            "shape": list(array.shape),
            "dtype": array.dtype.str,
            "sha256": hashlib.sha256(np.ascontiguousarray(array)).hexdigest(),
        }
        if actual != receipt["arrays"][key]:
            raise ValueError(f"Array identity differs from the training receipt: {key}")
    data = training_arrays(arrays, production=True)
    if canonical_sha(data.ids.tolist()) != receipt["canonical_training_order_sha256"]:
        raise ValueError("Training input row order differs from the fit input receipt")
    return data, receipt["source_lock_sha256"]


def run(config_path, output, threads):
    if threads < 1 or output.exists() or not output.parent.is_dir():
        raise ValueError(
            "Supply positive threads and a new output under an existing parent"
        )
    config = json.loads(config_path.read_bytes())
    if set(config) != {"inputs", "inputs_manifest"}:
        raise ValueError(
            "The fit config must pin the verified training bundle and its manifest"
        )
    data, source_lock_sha = load_inputs(config)
    with threadpool_limits(limits=threads, user_api="blas"):
        predictions, folds = fit_nested_optimus_mitosis(data)
        parity = verify_incumbent(data.ids, predictions[INCUMBENT])
        metrics, contrasts = comparison_metrics(data.target, data.families, predictions)
    with TemporaryDirectory(prefix=".e492-fit-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write_rows(stage / "metrics.csv", metrics)
        write_rows(stage / "contrasts.csv", contrasts)
        write_rows(stage / "risk-coverage.csv", risk_coverage(data.target, predictions))
        write_rows(stage / "folds.csv", folds)
        np.savez_compressed(
            stage / "predictions.private.npz",
            ids=data.ids,
            folds=data.folds,
            **predictions,
        )
        write_json(
            stage / "manifest.json",
            {
                "experiment": "E492",
                "scope": "train_oof",
                "train_rows": len(data.ids),
                "folds": 5,
                "model_arms": list(ARMS),
                "raw_l2_alpha": INCUMBENT_ALPHA,
                "normalized_l1_alpha": NORMALIZED_ALPHA,
                "meta_model": "ordinary least squares with fit-side format and year indicators",
                "meta_metadata": "levels and weights learned on outer fit only; observed held format and accession year used for prediction",
                "density_transform": "log1p_frozen_mitotic_density",
                "nonnegative_sign_at_zero": True,
                "paired_family_bootstrap_draws": DRAWS,
                "paired_family_bootstrap_seed": SEED,
                "frozen_risk_thresholds": THRESHOLDS,
                "historical_incumbent_parity": parity,
                "input_config_sha256": file_digest(config_path),
                "inputs_sha256": config["inputs"]["sha256"],
                "inputs_manifest_sha256": config["inputs_manifest"]["sha256"],
                "source_lock_sha256": source_lock_sha,
                "worker_sha256": file_digest(Path(__file__)),
                "archive_inputs": [],
                "test_inputs": [],
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(output)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.config, args.output, args.threads)


if __name__ == "__main__":
    main()
