"""Plan and analyse a training-subset size calibration study.

The study deliberately changes only the training cohort.  Every generated mapping
contains a nested, label-stratified subset of the original train records and the
complete validation split.  Test records are omitted so they cannot be consulted
during hyperparameter or subset-size selection.

After running the same calibration configurations for every mapping, export one
validation score per configuration/repeat/subset size and use ``analyse``.  The
smallest subset is recommended only when its configuration ranking and selected
winner agree sufficiently well with the largest studied subset.

Use the same model seed for a given repeat across all subset sizes.  The results
CSV must have four columns: ``config`` (a stable configuration ID), ``subset_size``,
``repeat``, and ``score`` (one common validation metric).  For example::

    uv run python scripts/ml/subset_size_study.py make-mappings \
        --input /mnt/projects/mammaprint/data_mapping.csv \
        --output-dir /mnt/projects/mammaprint/subset_size_study \
        --sizes 200,400,800,all --repeats 5

    uv run python scripts/ml/subset_size_study.py analyse \
        --results subset_size_results.csv --output subset_size_summary.csv \
        --direction maximize --tolerance 0.02
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_MAPPING_COLUMNS = {
    "record_num",
    "mammaprint_index",
    "type",
    "split",
}
REQUIRED_RESULT_COLUMNS = {"config", "subset_size", "repeat", "score"}


def _record_table(mapping: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_MAPPING_COLUMNS.difference(mapping.columns)
    if missing:
        raise ValueError(f"Mapping is missing columns: {sorted(missing)}")

    working = mapping.copy()
    working["split"] = working["split"].astype(str).str.lower()
    unknown_splits = set(working["split"].dropna()) - {"train", "val", "test"}
    if unknown_splits:
        raise ValueError(f"Mapping has unexpected splits: {sorted(unknown_splits)}")
    if working["record_num"].isna().any():
        raise ValueError("Mapping contains missing record_num values.")

    consistent_columns = ("split", "mammaprint_index", "type")
    counts = working.groupby("record_num")[list(consistent_columns)].nunique(
        dropna=False
    )
    inconsistent = counts.index[(counts != 1).any(axis=1)].tolist()
    if inconsistent:
        raise ValueError(
            "Each record must have one split, index, and type; inconsistent records: "
            f"{inconsistent[:10]}"
        )

    return (
        working.groupby("record_num", as_index=False, sort=False)
        .first()[["record_num", *consistent_columns]]
        .reset_index(drop=True)
    )


def _add_strata(train_records: pd.DataFrame, quantile_bins: int) -> pd.DataFrame:
    if quantile_bins < 1:
        raise ValueError("quantile_bins must be positive.")
    result = train_records.copy()
    result["mammaprint_index"] = pd.to_numeric(
        result["mammaprint_index"], errors="coerce"
    )
    if result["mammaprint_index"].isna().any() or result["type"].isna().any():
        raise ValueError("Training records need numeric indices and non-missing types.")

    stratum = pd.Series(index=result.index, dtype="object")
    for type_value, group in result.groupby("type", sort=True):
        bins = min(quantile_bins, len(group), group["mammaprint_index"].nunique())
        if bins <= 1:
            labels = pd.Series("all", index=group.index)
        else:
            labels = pd.qcut(
                group["mammaprint_index"], bins, labels=False, duplicates="drop"
            ).astype(str)
        stratum.loc[group.index] = str(type_value) + "|q" + labels
    result["_stratum"] = stratum
    return result


def _stratified_order(records: pd.DataFrame, seed: int) -> list[object]:
    """Return a nested-prefix order with every prefix near proportional balance."""
    rng = np.random.default_rng(seed)
    groups: dict[str, list[object]] = {}
    for label, group in records.groupby("_stratum", sort=True):
        ids = group.sort_values(
            "record_num", key=lambda values: values.astype(str), kind="stable"
        )["record_num"].tolist()
        permutation = rng.permutation(len(ids))
        groups[str(label)] = [ids[index] for index in permutation]

    total = len(records)
    shares = {label: len(ids) / total for label, ids in groups.items()}
    positions = dict.fromkeys(groups, 0)
    order: list[object] = []
    for prefix_size in range(1, total + 1):
        available = [
            label for label, ids in groups.items() if positions[label] < len(ids)
        ]
        chosen = max(
            available,
            key=lambda label: (
                shares[label] * prefix_size - positions[label],
                -positions[label],
                label,
            ),
        )
        order.append(groups[chosen][positions[chosen]])
        positions[chosen] += 1
    return order


def _parse_sizes(value: str, available: int) -> list[int]:
    sizes = []
    for token in value.split(","):
        token = token.strip().lower()
        size = available if token == "all" else int(token)
        if not 1 <= size <= available:
            raise ValueError(
                f"Subset size {size} is outside the available range 1..{available}."
            )
        sizes.append(size)
    unique_sizes = sorted(set(sizes))
    if len(unique_sizes) < 2:
        raise ValueError(
            "Study at least two subset sizes, including a large reference."
        )
    return unique_sizes


def make_mappings(args: argparse.Namespace) -> None:
    mapping = pd.read_csv(args.input)
    records = _record_table(mapping)
    train_records = records[records["split"] == "train"].reset_index(drop=True)
    if train_records.empty:
        raise ValueError("Mapping has no training records.")
    train_records = _add_strata(train_records, args.quantile_bins)
    sizes = _parse_sizes(args.sizes, len(train_records))

    normalized_split = mapping["split"].astype(str).str.lower()
    validation_rows = mapping[normalized_split == "val"]
    if validation_rows.empty:
        raise ValueError(
            "Mapping has no validation rows; a fixed validation set is required."
        )
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for repeat in range(args.repeats):
        seed = args.seed + repeat
        order = _stratified_order(train_records, seed)
        for size in sizes:
            selected_ids = set(order[:size])
            train_rows = mapping[
                normalized_split.eq("train") & mapping["record_num"].isin(selected_ids)
            ]
            # Full validation is intentionally identical for every candidate size.
            study_mapping = pd.concat([train_rows, validation_rows], ignore_index=True)
            path = output_dir / f"mapping_n{size}_r{repeat + 1}_s{seed}.csv"
            study_mapping.to_csv(path, index=False)
            manifest_rows.append(
                {
                    "subset_size": size,
                    "repeat": repeat + 1,
                    "seed": seed,
                    "mapping": str(path),
                    "train_records": len(selected_ids),
                    "validation_records": records.loc[
                        records["split"] == "val", "record_num"
                    ].nunique(),
                    "test_records": 0,
                }
            )

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = output_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"Wrote {len(manifest):,} study mappings to {output_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Training sizes: {', '.join(map(str, sizes))}")
    print(
        "Each mapping contains its training subset plus the full validation split; "
        "test is omitted. Run training with test_after_fit=false."
    )


def _validate_results(
    results: pd.DataFrame,
) -> tuple[list[int], list[object], list[str]]:
    missing = REQUIRED_RESULT_COLUMNS.difference(results.columns)
    if missing:
        raise ValueError(f"Results are missing columns: {sorted(missing)}")
    if results[list(REQUIRED_RESULT_COLUMNS)].isna().any().any():
        raise ValueError("Required result columns cannot contain missing values.")
    if results.duplicated(["subset_size", "repeat", "config"]).any():
        raise ValueError("Results contain duplicate size/repeat/config observations.")

    sizes = sorted(results["subset_size"].astype(int).unique().tolist())
    repeats = sorted(results["repeat"].unique().tolist(), key=str)
    configs = sorted(results["config"].astype(str).unique().tolist())
    expected = len(sizes) * len(repeats) * len(configs)
    if len(results) != expected:
        raise ValueError(
            "Results must be a complete size x repeat x config table; expected "
            f"{expected} rows, found {len(results)}."
        )
    return sizes, repeats, configs


def _paired_repeat_statistics(
    results: pd.DataFrame,
    size: int,
    reference_size: int,
    direction: str,
    tolerance: float,
) -> pd.DataFrame:
    sign = 1.0 if direction == "maximize" else -1.0
    transformed = results.assign(_utility=sign * results["score"].astype(float))
    rows = []
    for repeat, group in transformed.groupby("repeat", sort=False):
        small = group[group["subset_size"] == size].set_index("config")["_utility"]
        reference = group[group["subset_size"] == reference_size].set_index("config")[
            "_utility"
        ]
        small = small.sort_index()
        reference = reference.reindex(small.index)
        correlation = small.rank(method="average").corr(
            reference.rank(method="average"), method="pearson"
        )
        selected = str(small.idxmax())
        reference_best = str(reference.idxmax())
        regret = float(reference.max() - reference.loc[selected])
        rows.append(
            {
                "repeat": repeat,
                "rank_correlation": correlation,
                "same_best": float(selected == reference_best),
                "within_tolerance": float(regret <= tolerance),
                "regret": regret,
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_mean_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    samples: int,
    confidence: float,
) -> tuple[float, float, float]:
    values = values[np.isfinite(values)]
    if len(values) < 2:
        raise ValueError(
            "At least two finite repeats are required for confidence intervals."
        )
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    return (
        float(values.mean()),
        float(np.quantile(means, alpha)),
        float(np.quantile(means, 1 - alpha)),
    )


def analyse(args: argparse.Namespace) -> None:
    results = pd.read_csv(args.results)
    results["config"] = results["config"].astype(str)
    results["subset_size"] = results["subset_size"].astype(int)
    results["score"] = pd.to_numeric(results["score"], errors="raise")
    sizes, repeats, configs = _validate_results(results)
    if len(repeats) < 3:
        raise ValueError(
            "Use at least three paired repeats; five or more is preferable."
        )
    reference_size = args.reference_size or max(sizes)
    if reference_size not in sizes:
        raise ValueError(f"Reference size {reference_size} is not present in results.")
    candidate_sizes = [size for size in sizes if size < reference_size]
    if not candidate_sizes:
        raise ValueError("Results need at least one size below the reference size.")

    rng = np.random.default_rng(args.seed)
    summary_rows = []
    for size in candidate_sizes:
        per_repeat = _paired_repeat_statistics(
            results, size, reference_size, args.direction, args.tolerance
        )
        row: dict[str, float | int | bool] = {"subset_size": size}
        for column in (
            "rank_correlation",
            "same_best",
            "within_tolerance",
            "regret",
        ):
            mean, low, high = _bootstrap_mean_ci(
                per_repeat[column].to_numpy(float),
                rng,
                args.bootstrap_samples,
                args.confidence,
            )
            row[f"{column}_mean"] = mean
            row[f"{column}_ci_low"] = low
            row[f"{column}_ci_high"] = high
        row["passes"] = bool(
            row["rank_correlation_ci_low"] >= args.min_rank_correlation
            and row["within_tolerance_ci_low"] >= args.min_success_probability
            and row["regret_ci_high"] <= args.tolerance
        )
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    # A recommendation must remain acceptable at all subsequently tested sizes.
    stable_sizes = []
    for size in candidate_sizes:
        at_or_above = summary[summary["subset_size"] >= size]
        if bool(at_or_above["passes"].all()):
            stable_sizes.append(size)
    recommendation = min(stable_sizes) if stable_sizes else None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    decision = {
        "recommended_subset_size": recommendation,
        "reference_size": reference_size,
        "configuration_count": len(configs),
        "paired_repeats": len(repeats),
        "confidence": args.confidence,
        "practical_score_tolerance": args.tolerance,
        "minimum_rank_correlation": args.min_rank_correlation,
        "minimum_near_best_probability": args.min_success_probability,
        "interpretation": (
            "Recommendation is calibrated against the largest studied subset, not "
            "against the unknown full-data ranking."
        ),
    }
    decision_path = args.output.with_suffix(".decision.json")
    decision_path.write_text(json.dumps(decision, indent=2) + "\n")
    print(summary.to_string(index=False))
    if recommendation is None:
        print(
            "No smaller size met the criteria consistently. Study a larger reference "
            "or use the largest current size."
        )
    else:
        print(f"Recommended training subset size: {recommendation}")
    print(f"Summary: {args.output}")
    print(f"Decision: {decision_path}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    make = commands.add_parser("make-mappings", help="Create nested pilot mappings.")
    make.add_argument("--input", type=Path, required=True)
    make.add_argument("--output-dir", type=Path, required=True)
    make.add_argument(
        "--sizes",
        default="200,400,800,all",
        help="Comma-separated training-record counts; 'all' means the full train split.",
    )
    make.add_argument("--repeats", type=int, default=5)
    make.add_argument("--seed", type=int, default=42)
    make.add_argument("--quantile-bins", type=int, default=5)
    make.set_defaults(handler=make_mappings)

    report = commands.add_parser("analyse", help="Analyse paired validation results.")
    report.add_argument("--results", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--direction", choices=("maximize", "minimize"), required=True)
    report.add_argument(
        "--tolerance",
        type=float,
        required=True,
        help="Largest validation-score loss considered practically equivalent.",
    )
    report.add_argument("--reference-size", type=int)
    report.add_argument("--confidence", type=float, default=0.95)
    report.add_argument("--min-rank-correlation", type=float, default=0.8)
    report.add_argument("--min-success-probability", type=float, default=0.8)
    report.add_argument("--bootstrap-samples", type=int, default=10_000)
    report.add_argument("--seed", type=int, default=2026)
    report.set_defaults(handler=analyse)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if getattr(args, "repeats", 1) < 1:
        raise ValueError("repeats must be positive.")
    if not 0 < getattr(args, "confidence", 0.95) < 1:
        raise ValueError("confidence must be between zero and one.")
    if getattr(args, "bootstrap_samples", 1) < 1:
        raise ValueError("bootstrap_samples must be positive.")
    if getattr(args, "tolerance", 0) < 0:
        raise ValueError("tolerance cannot be negative.")
    args.handler(args)


if __name__ == "__main__":
    main()
