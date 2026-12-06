"""Fit the sealed E09 L2 CM5 cohort with training-only year and format offsets."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_magnification_mask_screen import (
    directional_signs as directional_signs,
)
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    stratified_record_draws,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import load_l2
from scripts.ml.run_l1_or_validation import validation_bootstrap
from scripts.ml.run_l2_cm5_assay_weighting import ALPHA, fit_weighted
from scripts.ml.run_l2_cm5_assay_year import group_metrics
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


MANIFEST_SHA = "ef6e113964c8107abde16ca78e4b0d1181c8da3d86d55995f8fa1f0e8aedfda8"
CACHE_SHA = "c31671815c2c1367b75be3a7fb581c323504ef7e6d527021f621d9a17884a387"
ROSTER_SHA = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
MAPPING_SHA = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
NUISANCE_ALPHA = 10.0
BOOTSTRAPS = 2000
SEED = 20261205
PARITY_TOL = 1e-10


def locked(path, digest):
    if file_digest(path) != digest:
        raise ValueError(f"Sealed E09 input digest mismatch: {path.name}")
    return path


def formats_on_roster(mapping, roster):
    """Project the original mapping to format on the exact development roster only."""
    found = {}
    with mapping.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if row["split"] not in ("train", "val"):
                continue
            path = Path(row["path"])
            slide = path.stem
            if slide not in roster:
                continue
            if slide in found or (row["split"], row["record_num"]) != (
                roster[slide]["split"],
                roster[slide]["record_num"],
            ):
                raise ValueError(
                    "Format metadata does not match the development roster"
                )
            found[slide] = path.suffix.lower()
    if set(found) != set(roster):
        raise ValueError("Incomplete format projection for the sealed development rows")
    return found


def load_inputs(args):
    manifest = json.loads(locked(args.e09 / "manifest.json", MANIFEST_SHA).read_text())
    if manifest["alpha"] != ALPHA or (
        manifest["train_slides"],
        manifest["validation_slides"],
    ) != (1428, 304):
        raise ValueError("Historical E09 alpha or assessment cohort changed")
    path = args.e09 / "predictions.private.csv"
    locked(path, manifest["artifacts"][path.name])
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    roster = load_reference_roster(
        {"reference_roster": {"path": str(args.roster), "sha256": ROSTER_SHA}}
    )
    if len(rows) != len(roster) or {row["slide_id"] for row in rows} != set(roster):
        raise ValueError("Sealed E09 rows do not match the authoritative roster")
    format_by_slide = formats_on_roster(locked(args.mapping, MAPPING_SHA), roster)
    split_by_scope = {"train_oof": "train", "archived_val": "val"}
    for row in rows:
        joined = roster[row["slide_id"]]
        if (split_by_scope[row["scope"]], row["record_num"], int(row["fold"])) != (
            joined["split"],
            joined["record_num"],
            joined["fold"],
        ):
            raise ValueError("E09 exact-record fold or partition changed")
    slides = np.array([row["slide_id"] for row in rows])
    records = np.array([row["record_num"] for row in rows])
    target = np.array([float(row["target"]) for row in rows])
    reference = np.array([float(row["l2_cm5"]) for row in rows])
    years = np.array(
        [
            0 if row["assay_year"] == "unknown" else int(row["assay_year"])
            for row in rows
        ]
    )
    formats = np.array([format_by_slide[slide] for slide in slides])
    splits = np.array([split_by_scope[row["scope"]] for row in rows])
    folds = np.array([int(row["fold"]) for row in rows])
    family = np.array([canonical_family(record) for record in records])
    features, counts = load_l2(
        {"path": str(args.cache), "sha256": CACHE_SHA},
        slides,
        records,
        target,
        splits,
        2560,
    )
    if not np.isfinite(target).all() or not np.isfinite(reference).all():
        raise ValueError("Nonfinite E09 outcome or archived baseline")
    train, val = (np.flatnonzero(splits == name) for name in ("train", "val"))
    if (len(train), len(val)) != (1428, 304):
        raise ValueError("Invalid E09 development indices")
    return (
        features,
        target,
        reference,
        years,
        formats,
        folds,
        family,
        train,
        val,
        counts,
    )


def centered_factor(values, categories, proportions):
    present = values[:, None] == categories
    return np.where(present.any(axis=1, keepdims=True), present - proportions, 0)


def encode_training(values, unknown):
    levels, counts = np.unique(values[values != unknown], return_counts=True)
    if not len(levels):
        return np.empty((len(values), 0)), levels, np.empty(0)
    proportions = counts / counts.sum()
    return centered_factor(values, levels, proportions), levels, proportions


def fit_candidate(features, target, years, formats, indices):
    x, y = features[indices], target[indices]
    yrs, y_levels, y_proportions = encode_training(years[indices], 0)
    fmt, f_levels, f_proportions = encode_training(formats[indices], "")
    nuisance = np.column_stack((yrs, fmt))
    if np.max(np.abs(nuisance.sum(axis=0)), initial=0) > PARITY_TOL:
        raise ValueError("Training metadata contrasts are not centered")
    x_mean = x.mean(axis=0)
    centered = x - x_mean
    intercept_y = float(y.mean())
    scale = ALPHA / NUISANCE_ALPHA
    kernel = centered @ centered.T + scale * (nuisance @ nuisance.T)
    kernel.flat[:: len(indices) + 1] += ALPHA
    dual = cho_solve(
        cho_factor(kernel, lower=True, check_finite=False),
        y - intercept_y,
        check_finite=False,
    )
    slope = centered.T @ dual
    effects = scale * nuisance.T @ dual
    intercept = intercept_y - x_mean @ slope
    return (
        slope,
        intercept,
        effects,
        (y_levels, y_proportions, f_levels, f_proportions),
        nuisance,
    )


def independent_primal(x, y, nuisance):
    # Explicit penalized coefficients in the original predictor units.
    centered = x - x.mean(axis=0)
    columns = np.column_stack((centered, nuisance))
    diagonal = np.r_[
        np.full(x.shape[1], ALPHA), np.full(nuisance.shape[1], NUISANCE_ALPHA)
    ]
    matrix = columns.T @ columns
    matrix.flat[:: len(diagonal) + 1] += diagonal
    weights = solve(
        matrix, columns.T @ (y - y.mean()), assume_a="pos", check_finite=False
    )
    slope = weights[: x.shape[1]]
    return slope, y.mean() - x.mean(axis=0) @ slope, weights[x.shape[1] :]


def held_metadata(years, formats, schema):
    y_levels, y_proportions, f_levels, f_proportions = schema
    return np.column_stack(
        (
            centered_factor(years, y_levels, y_proportions),
            centered_factor(formats, f_levels, f_proportions),
        )
    )


def paired_results(target, families, scores):
    baseline, candidate, informative = scores.T
    arms = {
        "baseline": group_metrics(target, baseline),
        "deployment_style_candidate": group_metrics(target, candidate),
        "with_metadata_diagnostic": group_metrics(target, informative),
    }
    paired = {}
    for metric in ("auroc", "index_mae", "balanced_accuracy"):
        key = f"val_{metric}"
        old, new = arms["baseline"][key], arms["deployment_style_candidate"][key]
        paired[metric] = {
            "candidate_minus_baseline": new - old
            if old is not None and new is not None
            else None
        }
    signs = target >= 0
    draws = stratified_record_draws(signs, families, BOOTSTRAPS, SEED)
    weights = np.array([np.bincount(draw, minlength=len(target)) for draw in draws])
    if np.unique(signs).size == 2:
        before, after = (
            validation_bootstrap(target, p, weights, draws)
            for p in (baseline, candidate)
        )
        for metric, item in paired.items():
            item["percentile_95"] = np.quantile(
                after[metric] - before[metric], [0.025, 0.975]
            ).tolist()
    else:
        error_delta = np.abs(candidate - target) - np.abs(baseline - target)
        paired["index_mae"]["percentile_95"] = np.quantile(
            (weights @ error_delta) / weights.sum(axis=1), [0.025, 0.975]
        ).tolist()
    return {
        "slides": len(signs),
        "normalized_families": len(set(families)),
        "reference_a": int(signs.sum()),
        "metrics": arms,
        "paired": paired,
        "signs": directional_signs(target, baseline, candidate),
    }


def partition_audit(features, target, years, formats, fit, held):
    slope, intercept, effects, schema, nuisance = fit_candidate(
        features, target, years, formats, fit
    )
    primary = (slope, intercept, effects)
    independent = independent_primal(features[fit], target[fit], nuisance)
    difference = max(
        float(np.max(np.abs(a - b), initial=0))
        for a, b in zip(primary, independent, strict=True)
    )
    if difference > PARITY_TOL:
        raise ValueError(
            "Primal and dual nuisance ridge coefficients did not reconcile"
        )
    unknown = held_metadata(np.array([0, 9999]), np.array(["", ".fake"]), schema)
    if np.any(unknown):
        raise ValueError("Unknown metadata is not neutral")
    x_edit, y_edit, year_edit, format_edit = (
        features.copy(),
        target.copy(),
        years.copy(),
        formats.astype("U32"),
    )
    x_edit[held] = -3 * x_edit[held] + 1
    y_edit[held] = -4 * y_edit[held] + 2
    year_edit[held] = 9999
    format_edit[held] = ".held_perturbation"
    repeated = fit_candidate(x_edit, y_edit, year_edit, format_edit, fit)
    if not all(
        np.array_equal(a, b) for a, b in zip(primary, repeated[:3], strict=True)
    ):
        raise ValueError("Held embedding, target or metadata altered the fitted head")
    if not all(np.array_equal(a, b) for a, b in zip(schema, repeated[3], strict=True)):
        raise ValueError("Held metadata altered the trained factor encoding")
    predictions = features[held] @ slope + intercept
    replayed_predictions = features[held] @ repeated[0] + repeated[1]
    if not np.array_equal(predictions, replayed_predictions):
        raise ValueError("Held metadata changed fixed-embedding deployment scores")
    metadata_on = (
        predictions + held_metadata(years[held], formats[held], schema) @ effects
    )
    return (
        predictions,
        metadata_on,
        {
            "max_coefficient_intercept_disagreement": difference,
            "held_feature_label_metadata_perturbation_parity": True,
            "held_metadata_always_omitted_from_deployment_prediction": True,
            "unknown_and_unseen_one_hot_mean_zero": True,
            "assay_year_category_count": len(schema[0]),
            "acquisition_format_category_count": len(schema[2]),
        },
    )


def run(args):
    x, y, reference, years, formats, folds, families, train, val, counts = load_inputs(
        args
    )
    assessments = reference_training_folds(y[train], folds[train], 5)
    original = [(train[fit], train[held]) for fit, held in assessments] + [(train, val)]
    score = np.full((len(y), 3), np.nan)
    audit = {}
    with threadpool_limits(limits=2, user_api="blas"):
        gram = x @ x.T
        parity = []
        partitions = []
        for old_fit, held in original:
            old_w, old_b = fit_weighted(
                x[old_fit],
                gram[np.ix_(old_fit, old_fit)],
                y[old_fit],
                np.ones(len(old_fit)),
            )
            parity.append(
                float(np.max(np.abs(x[held] @ old_w + old_b - reference[held])))
            )
            fit = purged_indices(families, old_fit, held)
            if (
                set(families[fit]) & set(families[held])
                or np.unique(y[fit] >= 0).size != 2
            ):
                raise ValueError("Normalized-accession inclusion failed")
            partitions.append((fit, held, len(old_fit) - len(fit)))
        manifest = json.loads((args.e09 / "manifest.json").read_text())
        with np.load(
            locked(args.e09 / "heads.npz", manifest["artifacts"]["heads.npz"]),
            allow_pickle=False,
        ) as archive:
            coef_parity = max(
                float(np.max(np.abs(old_w - archive["l2_cm5_weights"]))),
                float(np.abs(old_b - archive["l2_cm5_intercept"])),
            )
        if max(*parity, coef_parity) > PARITY_TOL or [row[2] for row in partitions] != [
            2,
            1,
            0,
            0,
            1,
            1,
        ]:
            raise ValueError(
                "Historical E09 parity or later family purge did not reproduce"
            )
        for index, (fit, held, purge_count) in enumerate(partitions):
            scope = f"fold_{index + 1}" if index < 5 else "archive"
            w, b = fit_weighted(
                x[fit], gram[np.ix_(fit, fit)], y[fit], np.ones(len(fit))
            )
            score[held, 0] = x[held] @ w + b
            score[held, 1], score[held, 2], details = partition_audit(
                x, y, years, formats, fit, held
            )
            audit[scope] = details | {
                "fit": len(fit),
                "held": len(held),
                "purged": purge_count,
            }
        if not np.isfinite(score).all():
            raise ValueError(
                "A score is missing in the sealed OOF or archived assessment cohort"
            )
        summaries = {}
        for scope, rows in (("train_oof", train), ("archived_validation", val)):
            eligible = rows[years[rows] == 2025]
            cohorts = {
                "all": rows,
                "2025_all": eligible,
                "2025_mrxs": eligible[formats[eligible] == ".mrxs"],
                "2025_tiff": eligible[formats[eligible] == ".tiff"],
            }
            summaries[scope] = {
                name: paired_results(y[indices], families[indices], score[indices])
                for name, indices in cohorts.items()
                if len(indices)
            }
    args.output.mkdir(mode=0o700)
    row_scores = args.output / "scores.private.npz"
    np.savez(
        row_scores,
        scores=score,
        labels=y,
        families=families,
        years=years,
        formats=formats,
        folds=folds,
    )
    result = {
        "experiment": "E130",
        "scope": "normalized-accession-purged original E09 development OOF and retrospective archived validation",
        "preregistered_protocol_sha256": args.protocol_sha256,
        "worker_sha256": file_digest(Path(__file__)),
        "e09_manifest_sha256": MANIFEST_SHA,
        "embedding_cache_sha256": CACHE_SHA,
        "development_roster_sha256": ROSTER_SHA,
        "original_format_mapping_sha256": MAPPING_SHA,
        "private_scores_sha256": file_digest(row_scores),
        "embedding_ridge_alpha": ALPHA,
        "nuisance_coefficients_alpha": NUISANCE_ALPHA,
        "minimum_tiles_per_slide": int(counts.min()),
        "paired_family_bootstraps": BOOTSTRAPS,
        "bootstrap_seed": SEED,
        "e09_unpurged_parity_max_abs": {
            "train_oof": max(parity[:5]),
            "archived_validation": parity[5],
            "archived_head_coefficient_and_intercept": coef_parity,
        },
        "partition_audits": audit,
        "results": summaries,
    }
    (args.output / "aggregate.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "e09", "mapping", "roster", "protocol", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    locked(args.protocol, args.protocol_sha256)
    run(args)


if __name__ == "__main__":
    main()
