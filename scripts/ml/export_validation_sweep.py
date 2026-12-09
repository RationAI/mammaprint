"""Join historical sweep runs to checkpoint validation F1 and export an offline dashboard."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np


if __package__:
    from scripts.ml.export_sweep_dashboard import render_dashboard
else:
    from export_sweep_dashboard import render_dashboard


FACTORS = ("level", "head", "aggregation", "mask", "objective")
SEEDS = (0, 1, 2)
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261209


def keyed_csv(path, key):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len({row[key] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate {key} in {path}")
    return {row[key]: row for row in rows}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def key_for(row):
    return "|".join(str(row[field]) for field in FACTORS)


def rank_runs(rows):
    by_config = defaultdict(dict)
    for row in rows:
        key = key_for(row)
        if row["seed"] in by_config[key]:
            raise ValueError(f"Duplicate seed {row['seed']} for {key}")
        by_config[key][row["seed"]] = row
    ranked = []
    for key, by_seed in by_config.items():
        if set(by_seed) != set(SEEDS):
            raise ValueError(f"Expected seeds {SEEDS} for {key}")
        runs = [by_seed[seed] for seed in SEEDS]
        scores = [run["validation_f1"] for run in runs]
        ranked.append(
            {
                "configuration": key,
                **{field: runs[0][field] for field in FACTORS},
                "validation_f1_mean": statistics.mean(scores),
                "validation_f1_seed_sd": statistics.stdev(scores),
                **{
                    f"seed_{seed}_validation_f1": score
                    for seed, score in zip(SEEDS, scores, strict=True)
                },
                **{
                    f"seed_{seed}_run_id": run["run_id"]
                    for seed, run in zip(SEEDS, runs, strict=True)
                },
            }
        )
    ranked.sort(
        key=lambda config: (-config["validation_f1_mean"], config["configuration"])
    )
    previous_score = None
    for index, config in enumerate(ranked, 1):
        score = config["validation_f1_mean"]
        if score != previous_score:
            rank = index
        config["rank"] = rank
        previous_score = score
    return ranked


def f1(counts):
    numerator = 2 * counts[..., 0]
    denominator = numerator + counts[..., 1] + counts[..., 2]
    return np.divide(
        numerator,
        denominator,
        where=denominator != 0,
        out=np.zeros_like(numerator, dtype=float),
    )


def load_predictions(path, rows_by_id, validation):
    """Accept binary calls made using each run's original decision rule."""
    predictions = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            run_id, slide, patient = (
                row[field] for field in ("run_id", "slide_id", "patient_id")
            )
            if (
                run_id not in rows_by_id
                or row["split"] != "validation"
                or not slide
                or not patient
                or row["checkpoint_step"] != validation[run_id]["best_loss_step"]
            ):
                raise ValueError(
                    f"Invalid validation prediction provenance for run {run_id}"
                )
            if slide in predictions[run_id] or {row["target"], row["prediction"]} - {
                "0",
                "1",
            }:
                raise ValueError(
                    f"Duplicate slide or nonbinary validation call for run {run_id}"
                )
            predictions[run_id][slide] = (
                patient,
                int(row["target"]),
                int(row["prediction"]),
            )
    for run_id, scores in predictions.items():
        counts = np.asarray(
            [confusion(target, call) for _, target, call in scores.values()]
        ).sum(axis=0)
        if not math.isclose(
            float(f1(counts)), rows_by_id[run_id]["validation_f1"], abs_tol=1e-6
        ):
            raise ValueError(
                f"Validation predictions do not replay logged F1 for run {run_id}"
            )
    return predictions


def confusion(target, call):
    return (target * call, (1 - target) * call, target * (1 - call))


@lru_cache(maxsize=8)
def bootstrap_weights(n_patients):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.multinomial(
        n_patients, np.full(n_patients, 1 / n_patients), size=BOOTSTRAP_DRAWS
    )


def paired_comparison(baseline, candidate, predictions):
    ids = [
        row[f"seed_{seed}_run_id"] for row in (baseline, candidate) for seed in SEEDS
    ]
    if any(run_id not in predictions for run_id in ids):
        return {"paired_status": "Missing validation predictions"}
    run_scores = [predictions[run_id] for run_id in ids]
    shared = set.intersection(*(set(scores) for scores in run_scores))
    by_patient = {}
    for slide in sorted(shared):
        entries = [scores[slide] for scores in run_scores]
        patient, target, _ = entries[0]
        if any(record[:2] != (patient, target) for record in entries):
            return {"paired_status": "Patient or target mismatch"}
        if patient not in by_patient:
            by_patient[patient] = np.zeros((len(ids), 3), dtype=int)
        by_patient[patient] += [confusion(target, call) for _, _, call in entries]
    coverage = {"shared_slides": len(shared), "shared_patients": len(by_patient)}
    if len(by_patient) < 2:
        return {**coverage, "paired_status": "Fewer than two shared patients"}
    counts = np.asarray([by_patient[patient] for patient in sorted(by_patient)])
    total = counts.sum(axis=0)
    if not total[0, 0] + total[0, 2] or all(
        run_scores[0][slide][1] for slide in shared
    ):
        return {**coverage, "paired_status": "Only one target class on shared slides"}
    draws = bootstrap_weights(len(by_patient)) @ counts.reshape(len(by_patient), -1)
    scores = f1(draws.reshape(BOOTSTRAP_DRAWS, len(ids), 3))
    delta = (scores[:, 3:] - scores[:, :3]).mean(axis=1)
    point = f1(total)
    low, high = np.quantile(delta, (0.025, 0.975))
    return {
        **coverage,
        "paired_status": "Paired patient bootstrap",
        "paired_delta_f1": float((point[3:] - point[:3]).mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def neighbors(ranked, predictions):
    pairs = []
    for factor in FACTORS:
        blocks = defaultdict(list)
        for config in sorted(ranked, key=lambda row: row["configuration"]):
            context = tuple(config[field] for field in FACTORS if field != factor)
            blocks[context].append(config)
        for configs in blocks.values():
            for baseline, candidate in itertools.combinations(configs, 2):
                pairs.append(
                    {
                        "baseline": baseline["configuration"],
                        "candidate": candidate["configuration"],
                        "changed_factor": factor,
                        "logged_delta_f1": candidate["validation_f1_mean"]
                        - baseline["validation_f1_mean"],
                        "paired_delta_f1": None,
                        "ci_low": None,
                        "ci_high": None,
                        "shared_slides": None,
                        "shared_patients": None,
                        **paired_comparison(baseline, candidate, predictions),
                    }
                )
    return pairs


def export(snapshot_dir, output, predictions_path=None):
    if snapshot_dir.resolve() == output.resolve():
        raise ValueError(
            "Choose a separate output directory for the validation dashboard"
        )
    payload = json.loads((snapshot_dir / "snapshot.json").read_text())
    source_csv = snapshot_dir / "sweep-runs.csv"
    if (
        hashlib.sha256(source_csv.read_bytes()).hexdigest()
        != payload["meta"]["csv_sha256"]
    ):
        raise ValueError("Published run CSV does not match the snapshot checksum")
    original_rows = keyed_csv(source_csv, "run_id")
    validation = keyed_csv(
        snapshot_dir / "mlflow" / "checkpoint-aligned-validation.csv", "run_id"
    )
    rows_by_id = {row["run_id"]: row for row in payload["rows"]}
    if (
        original_rows.keys() != validation.keys()
        or original_rows.keys() != rows_by_id.keys()
    ):
        raise ValueError("Validation and published run IDs differ")
    for run_id, row in rows_by_id.items():
        aligned = validation[run_id]
        if any(
            str(row[field]) != aligned[field]
            for field in (*FACTORS, "seed", "run_name")
        ):
            raise ValueError(
                f"Validation run metadata disagrees with snapshot for {run_id}"
            )
        score = float(aligned["best_validation_f1"])
        if not 0 <= score <= 1:
            raise ValueError(f"Invalid validation F1 for {run_id}")
        row["validation_f1"] = score
        original_rows[run_id]["validation_f1"] = score
    ranked = rank_runs(payload["rows"])
    predictions = (
        load_predictions(predictions_path, rows_by_id, validation)
        if predictions_path
        else {}
    )
    comparisons = neighbors(ranked, predictions)
    payload["validation"] = {"ranking": ranked, "neighbors": comparisons}

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "sweep-runs.csv", list(original_rows.values()))
    write_csv(output / "validation-ranking.csv", ranked)
    write_csv(output / "one-factor-comparisons.csv", comparisons)
    render_dashboard(output, payload)
    print(
        f"{len(rows_by_id)} runs, {len(ranked)} configurations, {len(comparisons)} one-factor pairs; "
        f"{len(predictions)} prediction-covered runs, "
        f"{sum(row['ci_low'] is not None for row in comparisons)} paired intervals"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot-dir", type=Path, default=Path("outputs/sweep-dashboard/2026-10-17")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/sweep-dashboard/validation-20261209"),
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        help=(
            "Optional private CSV with run_id, split (validation), checkpoint_step, slide_id, patient_id, "
            "and binary target and prediction columns. Use each run's original threshold."
        ),
    )
    args = parser.parse_args()
    export(args.snapshot_dir, args.output_dir, args.predictions)


if __name__ == "__main__":
    main()
