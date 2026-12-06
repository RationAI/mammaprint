"""Compare assay-year training balance and audit year exposure in L2 CM5 locally."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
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
from scripts.ml.run_l2_cm5_assay_weighting import ALPHA, fit_weighted, load_qc
from scripts.ml.run_l2_cm5_epithelial_support import load_frozen_head
from scripts.ml.run_l2_cm5_outside_core_diagnostic import load_mapping


FOLDS = 5
BASELINE = "l2_cm5"
BALANCED = "assay_year_balanced"
OMIT = "without_assay_year"
SEEDS = (20261205, 20261206, 20261207)
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261205
PARITY_TOL = 1e-10


def year_weights(records, years):
    by_record = dict(zip(records, years, strict=True))
    count = Counter(year for year in by_record.values() if year)
    if not count:
        return np.ones(len(records)), count, {}
    raw = {year: n**-0.5 for year, n in count.items()}
    center = sum(n * raw[year] for year, n in count.items()) / sum(count.values())
    known_weights = {year: value / center for year, value in raw.items()}
    weights = np.array([known_weights.get(year, 1.0) for year in years])
    scale = weights.mean()
    return (
        weights / scale,
        count,
        {year: value / scale for year, value in known_weights.items()},
    )


def fit_arm(features, gram, target, fit, assess, weights):
    coef, bias = fit_weighted(
        features[fit], gram[np.ix_(fit, fit)], target[fit], weights
    )
    return features[assess] @ coef + bias, coef, bias


def record_strata(indices, records, target):
    grouped = defaultdict(list)
    for row in indices:
        grouped[records[row]].append(int(row))
    sets = defaultdict(list)
    for record, members in sorted(grouped.items()):
        sets[(len(members), int(np.count_nonzero(target[members] >= 0)))].append(
            (record, members)
        )
    return sets


def matched_draw(known, omitted, records, years, target, year, fold, seed):
    pools = record_strata(known, records, target)
    sizes = {
        key: len(rows) for key, rows in record_strata(omitted, records, target).items()
    }
    rng = np.random.default_rng([seed, int(year), fold])
    by_stratum = {}
    for key, size in sorted(sizes.items()):
        rows = pools[key]
        picked = rng.choice(len(rows), size=size, replace=False).tolist()
        by_stratum[key] = picked
    found = any(
        years[pools[k][j][1][0]] == year
        for k, chosen in by_stratum.items()
        for j in chosen
    )
    if not found:
        compatible = [
            (key, j)
            for key, chosen in by_stratum.items()
            for j, (_, group) in enumerate(pools[key])
            if j not in chosen and years[group[0]] == year
        ]
        if not compatible:
            return None
        key, index = compatible[int(rng.integers(len(compatible)))]
        picked = by_stratum[key]
        picked[int(rng.integers(len(picked)))] = index
    draw = np.array(
        sorted(
            row
            for key, chosen in by_stratum.items()
            for j in chosen
            for row in pools[key][j][1]
        ),
        dtype=int,
    )
    if len(draw) != len(omitted) or len(set(records[draw])) != len(
        set(records[omitted])
    ):
        raise ValueError("Size-matched exposure did not match omitted fit")
    return draw


def group_metrics(target, pred):
    if len(set(target >= 0)) == 2:
        return validation_metrics(target, pred)
    return {
        "val_auroc": None,
        "val_index_mae": float(np.abs(target - pred).mean()),
        "val_balanced_accuracy": None,
        "val_recall_a": float((pred >= 0).mean()) if (target >= 0).all() else None,
        "val_recall_b": float((pred < 0).mean()) if (target < 0).all() else None,
    }


def balancing_effect(scope, target, records, baseline, candidate):
    labels = target >= 0
    draws = stratified_record_draws(
        labels, records, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
    )
    counts = np.array([np.bincount(draw, minlength=len(labels)) for draw in draws])
    old_m, new_m = (validation_metrics(target, p) for p in (baseline, candidate))
    old_boot, new_boot = (
        validation_bootstrap(target, p, counts, draws) for p in (baseline, candidate)
    )
    old_correct, new_correct = (baseline >= 0) == labels, (candidate >= 0) == labels
    row = {
        "scope": scope,
        "corrected": int(np.count_nonzero(new_correct & ~old_correct)),
        "introduced": int(np.count_nonzero(old_correct & ~new_correct)),
    }
    for metric in ("auroc", "index_mae", "balanced_accuracy"):
        key = f"val_{metric}"
        low, high = np.quantile(new_boot[metric] - old_boot[metric], (0.025, 0.975))
        row.update(
            {
                f"delta_{metric}": new_m[key] - old_m[key],
                f"delta_{metric}_ci_low": low,
                f"delta_{metric}_ci_high": high,
            }
        )
    return (
        {"scope": scope, "arm": BASELINE, **old_m},
        {"scope": scope, "arm": BALANCED, **new_m},
    ), row


def year_audit(features, gram, target, records, years, partitions, base_oof):
    ledger, estimates = [], []
    assessed_years = {
        year for _, assessment in partitions for year in years[assessment] if year
    }
    for year in sorted(assessed_years):
        year_data = []
        for fold, (fit, assess) in enumerate(partitions, start=1):
            held = assess[years[assess] == year]
            if not len(held):
                continue
            known = fit[years[fit] > 0]
            omitted = known[years[known] != year]
            replay = (
                [
                    matched_draw(
                        known, omitted, records, years, target, year, fold, seed
                    )
                    for seed in SEEDS
                ]
                if len(omitted)
                else [None] * len(SEEDS)
            )
            previous = base_oof[held]
            available = (
                all(draw is not None for draw in replay)
                and len(set(target[omitted] >= 0)) == 2
            )
            fit_rows = [(BASELINE, fit)]
            outcomes = {BASELINE: previous}
            if available:
                fit_rows.extend(
                    (
                        (OMIT, omitted),
                        *(
                            (f"matched_exposure_{seed}", draw)
                            for seed, draw in zip(SEEDS, replay, strict=True)
                        ),
                    )
                )
                for name, latent in fit_rows[1:]:
                    if set(records[latent]) & set(records[held]):
                        raise ValueError(
                            "Year audit contains held-out records in training"
                        )
                    outcomes[name], _, _ = fit_arm(
                        features, gram, target, latent, held, np.ones(len(latent))
                    )
                year_data.append((held, outcomes))
            for name, indices in fit_rows:
                ledger.append(
                    {
                        "assay_year": int(year),
                        "fold": fold,
                        "arm": name,
                        "pair_available": bool(available),
                        "assessment_slides": len(held),
                        "assessment_records": len(set(records[held])),
                        "fit_slides": len(indices),
                        "fit_records": len(set(records[indices])),
                        "same_year_fit_slides": int(
                            np.count_nonzero(years[indices] == year)
                        ),
                        "same_year_fit_records": len(
                            set(records[indices][years[indices] == year])
                        ),
                        "unknown_year_fit_slides": int(
                            np.count_nonzero(years[indices] == 0)
                        ),
                        "fit_mean_absolute_index": float(
                            np.abs(target[indices]).mean()
                        ),
                        **group_metrics(target[held], outcomes[name]),
                    }
                )
        if year_data:
            held = np.concatenate([indices for indices, _ in year_data])
            for name in year_data[0][1]:
                predictions = np.concatenate([scores[name] for _, scores in year_data])
                estimates.append(
                    {
                        "assay_year": int(year),
                        "arm": name,
                        "assessment_slides": len(held),
                        "assessment_records": len(set(records[held])),
                        "matched_folds": len(year_data),
                        **group_metrics(target[held], predictions),
                    }
                )
    return ledger, estimates


def validation_descriptions(cohort, mapping, records, target, years, scores):
    formats = np.array(
        [Path(mapping[slide]["path"]).suffix.lower() for slide in cohort.slides]
    )
    all_formats = ["all", *sorted(set(formats))]
    result = []
    for year in (None, *sorted(set(years))):
        season = np.ones(len(years), dtype=bool) if year is None else years == year
        for format_name in all_formats:
            selected = (
                season if format_name == "all" else season & (formats == format_name)
            )
            if not selected.any():
                continue
            for arm, pred in scores.items():
                result.append(
                    {
                        "assay_year": "all"
                        if year is None
                        else (str(year) if year else "unknown"),
                        "wsi_format": format_name,
                        "arm": arm,
                        "slides": int(selected.sum()),
                        "records": len(set(records[selected])),
                        "reference_a_fraction": float(np.mean(target[selected] >= 0)),
                        "reference_mean_absolute_index": float(
                            np.abs(target[selected]).mean()
                        ),
                        "mean_prediction_minus_reference": float(
                            (pred[selected] - target[selected]).mean()
                        ),
                        **group_metrics(target[selected], pred[selected]),
                    }
                )
    return result


def run(config_path, overrides, qc_path, qc_sha, output, workers):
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
    quality, _ = load_qc(qc_path, qc_sha, roster)
    mapping = load_mapping(Path(config["mapping_path"]))
    cohorts = load_cohorts(config, roster)
    train_cohort, val_cohort = (cohorts[split] for split in ("train", "val"))
    sizes = [len(train_cohort.slides), len(val_cohort.slides)]
    if sizes != config["counts"]:
        raise ValueError("Unexpected development cohort sizes")
    slides = np.asarray(train_cohort.slides + val_cohort.slides)
    records = np.concatenate((train_cohort.records, val_cohort.records))
    target = np.concatenate((train_cohort.target, val_cohort.target))
    years = np.array(
        [quality[record].year if record in quality else 0 for record in records]
    )
    if not np.count_nonzero(years):
        raise ValueError("No linked assay years are available")
    splits = np.repeat(("train", "val"), sizes)
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    fold_ids = np.asarray([roster[s]["fold"] for s in slides])
    folds = [
        (train[fit], train[assess])
        for fit, assess in reference_training_folds(
            target[train], fold_ids[train], FOLDS
        )
    ]
    features, _ = load_l2(
        config["l2_cm5_cache"],
        slides,
        records,
        target,
        splits,
        config["embedding_width"],
    )
    archived = archived_baselines(config["cm5"], val_cohort)[BASELINE]
    frozen_w, frozen_b = load_frozen_head(
        config["frozen_head"], config["embedding_width"]
    )
    oof = {arm: np.empty(len(train)) for arm in (BASELINE, BALANCED)}
    fit_weights, folds_metrics, heads = [], [], {}
    with threadpool_limits(limits=workers, user_api="blas"):
        gram = features @ features.T
        frozen_parity = float(
            np.max(np.abs(features[val] @ frozen_w + frozen_b - archived))
        )
        for number, (fit, assess) in enumerate((*folds, (train, val)), start=1):
            scope = f"train_fold_{number}" if number <= FOLDS else "archived_val"
            year_weight, counts, by_year = year_weights(records[fit], years[fit])
            for year in sorted(set(years[fit])):
                choose = years[fit] == year
                fit_weights.append(
                    {
                        "scope": scope,
                        "assay_year": int(year) if year else "unknown",
                        "fit_slides": int(choose.sum()),
                        "fit_records": counts[year]
                        if year
                        else len(set(records[fit][choose])),
                        "normalized_slide_weight": by_year[year]
                        if year
                        else float(year_weight[choose][0]),
                        "sum_partition_weights": float(year_weight.sum()),
                    }
                )
            pred = {}
            for arm, weights in (
                (BASELINE, np.ones(len(fit))),
                (BALANCED, year_weight),
            ):
                pred[arm], w, b = fit_arm(features, gram, target, fit, assess, weights)
                if number <= FOLDS:
                    oof[arm][assess] = pred[arm]
                    folds_metrics.append(
                        {
                            "scope": scope,
                            "arm": arm,
                            **validation_metrics(target[assess], pred[arm]),
                        }
                    )
                else:
                    heads.update({f"{arm}_weights": w, f"{arm}_intercept": b})
            if number > FOLDS:
                refit_parity = float(np.max(np.abs(pred[BASELINE] - archived)))
                if max(frozen_parity, refit_parity) > PARITY_TOL:
                    raise ValueError(
                        "Unweighted or frozen baseline differs from archived scores"
                    )
                pred[BASELINE] = archived
                validation = pred
        year_ledger, year_metrics = year_audit(
            features, gram, target, records, years, folds, oof[BASELINE]
        )
    metrics, comparisons, predictions = folds_metrics, [], []
    for scope, indices, values in (
        ("train_oof", train, oof),
        ("archived_val", val, validation),
    ):
        arm_rows, effect = balancing_effect(
            scope, target[indices], records[indices], values[BASELINE], values[BALANCED]
        )
        metrics.extend(arm_rows)
        comparisons.append(effect)
        predictions.extend(
            {
                "scope": scope,
                "slide_id": slides[row],
                "record_num": records[row],
                "fold": fold_ids[row],
                "assay_year": int(years[row]) if years[row] else "unknown",
                "target": target[row],
                **{name: float(score[i]) for name, score in values.items()},
            }
            for i, row in enumerate(indices)
        )
    validation_rows = validation_descriptions(
        val_cohort, mapping, records[val], target[val], years[val], validation
    )
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".l2-cm5-assay-year-", dir=output.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir(mode=0o700)
        for name, rows in (
            ("metrics.csv", metrics),
            ("comparisons.csv", comparisons),
            ("fit_year_weights.csv", fit_weights),
            ("predictions.private.csv", predictions),
            ("year_exposure_by_fold.csv", year_ledger),
            ("year_exposure_summary.csv", year_metrics),
            ("validation_by_year_format.csv", validation_rows),
        ):
            if rows:
                write_rows(result / name, rows)
        np.savez(result / "heads.npz", **heads)
        manifest = {
            "scope": "record_grouped_oof_and_retrospective_validation",
            "config_sha256": file_digest(config_path),
            "assay_qc_sha256": qc_sha,
            "train_slides": sizes[0],
            "validation_slides": sizes[1],
            "folds": FOLDS,
            "alpha": ALPHA,
            "group_weighting": "sqrt inverse usable record count, normalized to mean 1 among known records, unknown neutral, then average slide weight 1 across fit",
            "year_exposure_estimand": "explanatory matched training exposure: same held-out records and exact fit record/slide counts, a label-composition-stratified subsample with some same-year exposure versus observed-other-year training; unknown excluded from both matched arms, no inference covariates",
            "year_exposure_caveat": "Conditional descriptive comparison, not a pure calendar or causal effect. Replacing cohorts changes scanner, case mix, unobserved year factors and training support.",
            "exposure_seeds": SEEDS,
            "bootstraps": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "frozen_archive_parity_error": frozen_parity,
            "unweighted_refit_archive_parity_error": refit_parity,
            "elapsed_seconds": perf_counter() - started,
            "artifacts": {p.name: file_digest(p) for p in sorted(result.iterdir())},
        }
        (result / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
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
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--qc-sha256", required=True)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.config, vars(args), args.qc, args.qc_sha256, args.output, args.workers)


if __name__ == "__main__":
    main()
