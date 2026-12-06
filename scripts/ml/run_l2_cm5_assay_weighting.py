"""Locally test DV200-based training weights on the archived L2 CM5 ridge model."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_mask_pool_ridge import load_l2
from scripts.ml.run_l1_or_validation import (
    archived_baselines,
    load_cohorts,
    validation_bootstrap,
)
from scripts.ml.run_l2_cm5_epithelial_support import load_frozen_head


ALPHA = 100.0
FOLDS = 5
LOW_WEIGHT = 0.5
LOW_QUANTILE = 0.25
INDEX_EDGES = (-0.30, -0.10, 0.0, 0.10, 0.30)
SHAM_SEEDS = (20261205, 20261206, 20261207)
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261205
PARITY_TOLERANCE = 1e-10
BASELINE = "l2_cm5"
WEIGHTED = "low_dv200_weighted"
ARMS = (BASELINE, WEIGHTED, *(f"sham_{seed}" for seed in SHAM_SEEDS))


@dataclass(frozen=True)
class AssayQC:
    year: int
    dv200: float


def load_qc(path, expected_sha, roster):
    """Use directly reconciled slides and use no QC for ambiguous records."""
    if path.stat().st_mode & 0o077:
        raise ValueError("The assay QC input must be owner-only")
    if file_digest(path) != expected_sha:
        raise ValueError("Assay QC input differs from its lock")
    per_slide = {}
    delimiter = "\t" if path.suffix.casefold() == ".tsv" else ","
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        fields = reader.fieldnames or []
        if len(fields) != 4 or set(fields) != {
            "slide_id",
            "split",
            "assay_year",
            "dv200",
        }:
            raise ValueError("Expected slide_id, split, assay_year and dv200 columns")
        for row in reader:
            slide = row["slide_id"]
            if (
                slide not in roster
                or row["split"] != roster[slide]["split"]
                or slide in per_slide
            ):
                raise ValueError(
                    "Unknown, split-mismatched or duplicate assay QC slide"
                )
            year, dv200 = row["assay_year"].strip(), row["dv200"].strip()
            if not year or not dv200:
                per_slide[slide] = None
                continue
            value = float(dv200)
            if (
                len(year) != 4
                or not year.isascii()
                or not year.isdecimal()
                or not 0 <= value <= 1
            ):
                raise ValueError(
                    "Assay year must have four digits and DV200 must be a fraction"
                )
            per_slide[slide] = AssayQC(int(year), value)

    by_record = defaultdict(list)
    for slide, row in roster.items():
        by_record[row["record_num"]].append(per_slide.get(slide))
    quality, status = {}, {}
    for record, values in by_record.items():
        usable = {v for v in values if v is not None}
        if len(usable) > 1:
            status[record] = "conflicting_qc"
        elif not usable:
            status[record] = "missing_qc"
        elif None in values:
            status[record] = "partial_record_qc"
        else:
            status[record] = "usable"
            quality[record] = usable.pop()
    return quality, status


def fit_thresholds(train_records, quality):
    """Select the ceil(n/4)-th ordered record value, including exact ties."""
    years = defaultdict(list)
    for record in sorted(set(train_records) & quality.keys()):
        value = quality[record]
        years[value.year].append(value.dv200)
    return {
        year: float(np.quantile(values, LOW_QUANTILE, method="inverted_cdf"))
        for year, values in sorted(years.items())
    }


def classify(records, quality, status, thresholds):
    result = []
    for record in records:
        qc = quality.get(record)
        if qc is None:
            result.append(status[record])
        elif qc.year not in thresholds:
            result.append("unseen_assay_year")
        else:
            result.append(
                "low_dv200" if qc.dv200 <= thresholds[qc.year] else "other_qc"
            )
    return np.asarray(result)


def sham_flags(records, labels, quality, low):
    """Shuffle flags at record level while preserving each year/band/size count."""
    per_record = defaultdict(list)
    bands = np.searchsorted(INDEX_EDGES, labels, side="right")
    for record, band in zip(records, bands, strict=True):
        if record in quality:
            per_record[record].append(int(band))
    strata = defaultdict(list)
    for record, record_bands in sorted(per_record.items()):
        strata[(quality[record].year, tuple(sorted(record_bands)))].append(record)
    movable = sum(
        len(group)
        for group in strata.values()
        if 0 < sum(r in low for r in group) < len(group)
    )
    result = {}
    for seed in SHAM_SEEDS:
        rng = np.random.default_rng(seed)
        flags = set()
        for group in strata.values():
            n = sum(record in low for record in group)
            flags.update(rng.choice(group, size=n, replace=False))
        result[seed] = flags
    return result, movable


def normalized_weights(records, downweighted):
    weights = np.array(
        [LOW_WEIGHT if record in downweighted else 1.0 for record in records]
    )
    return weights / weights.mean()


def fit_weighted(features, gram, target, weights):
    """Solve weighted ridge with a centered kernel and unpenalized intercept."""
    proportions = weights / weights.sum()
    x_center, y_center = proportions @ features, float(proportions @ target)
    kernel_center = gram @ proportions
    center_norm = float(proportions @ kernel_center)
    kernel = gram - kernel_center[:, None] - kernel_center[None, :] + center_norm
    root = np.sqrt(weights)
    kernel *= root[:, None]
    kernel *= root[None, :]
    kernel.flat[:: len(weights) + 1] += ALPHA
    factor = cho_factor(kernel, lower=True, overwrite_a=True, check_finite=False)
    scaled_dual = root * cho_solve(
        factor, root * (target - y_center), check_finite=False
    )
    coef = features.T @ scaled_dual - x_center * scaled_dual.sum()
    return coef, float(y_center - x_center @ coef)


def fit_partition(features, gram, target, records, quality, status, fit, assess):
    fitted_records = records[fit]
    thresholds = fit_thresholds(fitted_records, quality)
    fit_qc = classify(fitted_records, quality, status, thresholds)
    assess_qc = classify(records[assess], quality, status, thresholds)
    actual = set(fitted_records[fit_qc == "low_dv200"])
    shuffled, movable = sham_flags(fitted_records, target[fit], quality, actual)
    flags = (set(), actual, *shuffled.values())
    fit_features = features[fit]
    fit_kernel = gram[np.ix_(fit, fit)]
    predictions, heads, balance = {}, {}, []
    for name, low in zip(ARMS, flags, strict=True):
        w = normalized_weights(fitted_records, low)
        coef, intercept = fit_weighted(fit_features, fit_kernel, target[fit], w)
        predictions[name] = features[assess] @ coef + intercept
        heads.update({f"{name}_weights": coef, f"{name}_intercept": intercept})
        balance.append(
            {
                "arm": name,
                "low_records": len(low),
                "low_slides": int(np.count_nonzero(np.isin(fitted_records, list(low)))),
                "low_records_shared_with_actual": len(low & actual),
                "movable_qc_records": movable if name.startswith("sham_") else None,
                "sum_weights": float(w.sum()),
                "effective_fit_sample_size": float(w.sum() ** 2 / (w @ w)),
            }
        )
    return predictions, heads, fit_qc, assess_qc, thresholds, balance


def meta_coverage(scope, phase, records, qc, quality):
    rows = []
    year = np.array(
        [quality[record].year if record in quality else 0 for record in records]
    )
    scopes = [("all", np.ones(len(records), dtype=bool))]
    scopes.extend((str(group), year == group) for group in sorted(set(year) - {0}))
    for year_name, use in scopes:
        total_records = len(set(records[use]))
        for status in sorted(set(qc[use])):
            select = use & (qc == status)
            rows.append(
                {
                    "scope": scope,
                    "phase": phase,
                    "assay_year": year_name,
                    "qc_stratum": status,
                    "slides": int(np.count_nonzero(select)),
                    "records": len(set(records[select])),
                    "year_total_slides": int(np.count_nonzero(use)),
                    "year_total_records": total_records,
                }
            )
    return rows


def baseline_residuals(scope, target, records, quality, qc, baseline):
    """Describe confounded residual strata without assuming assay variance."""
    residual = baseline - target
    result = []
    for year in ("all", *sorted({quality[r].year for r in records if r in quality})):
        filter_year = np.array(
            [
                year == "all" or (r in quality and quality[r].year == year)
                for r in records
            ]
        )
        for status in sorted(set(qc[filter_year])):
            select = filter_year & (qc == status)
            r = residual[select]
            y = target[select]
            result.append(
                {
                    "scope": scope,
                    "assay_year": year,
                    "qc_stratum": status,
                    "slides": len(r),
                    "records": len(set(records[select])),
                    "reference_a_fraction": float(np.mean(y >= 0)),
                    "mean_reference_index": float(y.mean()),
                    "mean_absolute_reference_index": float(np.abs(y).mean()),
                    "mean_prediction_minus_reference": float(r.mean()),
                    "residual_std": float(r.std()),
                    "index_mae": float(np.abs(r).mean()),
                    "index_rmse": float(np.sqrt(np.mean(r**2))),
                }
            )
    return result


def evaluate(scopes):
    estimates, contrasts = [], []
    pairs = [(name, BASELINE) for name in ARMS[1:]]
    pairs.extend((WEIGHTED, name) for name in ARMS[2:])
    for scope, target, records, predictions in scopes:
        labels = target >= 0
        metrics = {
            name: validation_metrics(target, values)
            for name, values in predictions.items()
        }
        estimates.extend(
            {"scope": scope, "arm": name, **values} for name, values in metrics.items()
        )
        boot = {}
        if scope in {"train_oof", "archived_val"}:
            draws = stratified_record_draws(
                labels, records, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
            )
            multiplicity = np.array(
                [np.bincount(draw, minlength=len(labels)) for draw in draws]
            )
            boot = {
                name: validation_bootstrap(target, values, multiplicity, draws)
                for name, values in predictions.items()
            }
        for candidate, reference in pairs:
            new = (predictions[candidate] >= 0) == labels
            old = (predictions[reference] >= 0) == labels
            row = {
                "scope": scope,
                "candidate": candidate,
                "reference": reference,
                "corrected": int(np.count_nonzero(new & ~old)),
                "introduced": int(np.count_nonzero(~new & old)),
            }
            for metric in ("auroc", "index_mae", "balanced_accuracy"):
                low, high = (None, None)
                if boot:
                    low, high = np.quantile(
                        boot[candidate][metric] - boot[reference][metric],
                        (0.025, 0.975),
                    )
                key = f"val_{metric}"
                row[f"delta_{metric}"] = (
                    metrics[candidate][key] - metrics[reference][key]
                )
                row[f"delta_{metric}_ci_low"] = low
                row[f"delta_{metric}_ci_high"] = high
            contrasts.append(row)
    return estimates, contrasts


def run(
    config_path: Path,
    overrides: dict,
    qc_path: Path,
    qc_sha: str,
    output: Path,
    workers: int,
):
    started = perf_counter()
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("At least one CPU worker is required")
    config = json.loads(config_path.read_bytes())
    config["mapping_path"] = str(overrides["mapping"])
    for name, source in (
        ("reference_roster", "roster"),
        ("l2_cm5_cache", "cache"),
        ("frozen_head", "frozen_head"),
    ):
        config[name]["path"] = str(overrides[source])
    for key in ("predictions", "ranking"):
        config["cm5"][key]["path"] = str(overrides[f"archived_{key}"])
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("An exact development roster is required")
    quality, status = load_qc(qc_path, qc_sha, roster)
    cohorts = load_cohorts(config, roster)
    train_cohort, val_cohort = (cohorts[split] for split in ("train", "val"))
    counts = [len(train_cohort.slides), len(val_cohort.slides)]
    if counts != config["counts"]:
        raise ValueError("Unexpected development cohort sizes")
    slides = np.asarray(train_cohort.slides + val_cohort.slides)
    records = np.concatenate((train_cohort.records, val_cohort.records))
    target = np.concatenate((train_cohort.target, val_cohort.target))
    splits = np.repeat(("train", "val"), counts)
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    if not (set(records[train]) & quality.keys()):
        raise ValueError("No reconciled training DV200 records are available")
    fold_ids = np.asarray([roster[s]["fold"] for s in slides])
    folds = reference_training_folds(target[train], fold_ids[train], FOLDS)
    features, _ = load_l2(
        config["l2_cm5_cache"],
        slides,
        records,
        target,
        splits,
        config["embedding_width"],
    )
    archived = archived_baselines(config["cm5"], val_cohort)[BASELINE]
    frozen_coef, frozen_intercept = load_frozen_head(
        config["frozen_head"], config["embedding_width"]
    )

    oof = {arm: np.empty(len(train)) for arm in ARMS}
    oof_qc = np.empty(len(train), dtype="U20")
    scope_scores, thresholds_log, coverage, sham_balance = [], [], [], []
    partitions = [
        (f"train_fold_{i}", train[fit], train[assess])
        for i, (fit, assess) in enumerate(folds, start=1)
    ]
    partitions.append(("archived_val", train, val))
    with threadpool_limits(limits=workers, user_api="blas"):
        gram = features @ features.T
        frozen_parity = float(
            np.max(np.abs(features[val] @ frozen_coef + frozen_intercept - archived))
        )
        for scope, fit, assess in partitions:
            pred, heads, qc_fit, qc_assess, thresholds, balance = fit_partition(
                features, gram, target, records, quality, status, fit, assess
            )
            for year, value in thresholds.items():
                thresholds_log.append(
                    {
                        "scope": scope,
                        "assay_year": year,
                        "low_dv200_cutoff_inclusive": value,
                    }
                )
            sham_balance.extend({"scope": scope, **row} for row in balance)
            coverage.extend(meta_coverage(scope, "fit", records[fit], qc_fit, quality))
            coverage.extend(
                meta_coverage(scope, "assessment", records[assess], qc_assess, quality)
            )
            if scope == "archived_val":
                refit_parity = float(np.max(np.abs(pred[BASELINE] - archived)))
                if max(frozen_parity, refit_parity) > PARITY_TOLERANCE:
                    raise ValueError(
                        "Unweighted or frozen baseline differs from archived scores"
                    )
                pred[BASELINE] = archived
                validation, val_qc = pred, qc_assess
            else:
                oof_qc[assess] = qc_assess
                for arm, scores in pred.items():
                    oof[arm][assess] = scores
            scope_scores.append((scope, target[assess], records[assess], pred))
    scope_scores.append(("train_oof", target[train], records[train], oof))
    aggregated = (
        ("train_oof", train, oof, oof_qc),
        ("archived_val", val, validation, val_qc),
    )
    metrics, comparisons = evaluate(scope_scores)
    residuals, predictions = [], []
    for scope, indices, scores, qc in aggregated:
        residuals.extend(
            baseline_residuals(
                scope, target[indices], records[indices], quality, qc, scores[BASELINE]
            )
        )
        predictions.extend(
            {
                "scope": scope,
                "slide_id": slides[row],
                "record_num": records[row],
                "fold": fold_ids[row],
                "target": target[row],
                "assay_qc_stratum": qc[i],
                **{arm: float(values[i]) for arm, values in scores.items()},
            }
            for i, row in enumerate(indices)
        )

    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".l2-cm5-assay-weighting-", dir=output.parent
    ) as stage:
        result = Path(stage) / "result"
        result.mkdir(mode=0o700)
        tables = {
            "metrics.csv": metrics,
            "comparisons.csv": comparisons,
            "qc_coverage.csv": coverage,
            "assay_year_thresholds.csv": thresholds_log,
            "sham_balance.csv": sham_balance,
            "baseline_residuals_by_qc.csv": residuals,
            "predictions.private.csv": predictions,
        }
        for name, rows in tables.items():
            write_rows(result / name, rows)
        np.savez(result / "heads.npz", **heads)
        policy = {
            "threshold_quantile": LOW_QUANTILE,
            "threshold_method": "inverted_cdf_inclusive",
            "weight_below_or_equal": LOW_WEIGHT,
            "other_weight": 1,
            "normalization": "sum_of_weights_equals_fit_slide_count",
            "sham_index_edges": INDEX_EDGES,
            "sham_stratum": "assay_year_and_sorted_record_index_bands",
            "sham_seeds": SHAM_SEEDS,
        }
        manifest = {
            "scope": "record_grouped_oof_and_retrospective_validation",
            "config_sha256": file_digest(config_path),
            "qc_sha256": qc_sha,
            "train_slides": counts[0],
            "validation_slides": counts[1],
            "fit_folds": FOLDS,
            "alpha": ALPHA,
            "policy": policy,
            "bootstraps": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "frozen_archive_parity_error": frozen_parity,
            "unweighted_refit_archive_parity_error": refit_parity,
            "interpretation": "Residual variation is jointly affected by model error, case mix, reference magnitude, assay year, and QC availability. DV200 measures RNA fragment length quality. These data have no replicate assay variance estimates.",
            "elapsed_seconds": perf_counter() - started,
            "artifacts": {p.name: file_digest(p) for p in sorted(result.iterdir())},
        }
        (result / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in (
        "config",
        "mapping",
        "roster",
        "cache",
        "archived-predictions",
        "archived-ranking",
        "frozen-head",
        "qc",
        "output",
    ):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--qc-sha256", required=True)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.config, vars(args), args.qc, args.qc_sha256, args.output, args.workers)


if __name__ == "__main__":
    main()
