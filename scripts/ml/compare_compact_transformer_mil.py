"""Summarize a compact CM5 MIL batch using train and validation metrics.

Pass the generic batch runner's status.json or the JSON from its final
training_batch_result line. The MLflow status alone cannot confirm a child exited
successfully. This command reads run metadata and metric histories only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

from scripts.ml.submit_compact_transformer_mil_job import H1_JOB_NAME


TRACKING_URI = "https://mlflow-s3.rationai.cloud.trusted.e-infra.cz"
EXPERIMENT_ID = "3"
ARMS = ("mean", "gated", "query", "contextual")
SEEDS = (0, 1, 2)
CHILDREN = {(arm, seed): f"{arm}-seed-{seed}" for arm in ARMS for seed in SEEDS}
HISTORICAL = {
    "id": "REF-L2-CM5",
    "cohort": "archived validation",
    "paired": False,
    "valid/sign_auroc": 0.82943,
    "valid/mae": 0.18882,
}
H1_HISTORICAL = {
    "id": "E503",
    "cohort": "archived validation (ridge training excluded one overlapping family)",
    "paired": False,
    "valid/sign_auroc": 0.8514094601051123,
    "valid/mae": 0.18558715074420337,
}
H1_BATCH_IDS = {H1_JOB_NAME, "mp-h1-l1-cm5-compact-transformer-a40-20261208"}
METRICS = (
    "valid/mae",
    "valid/sign_auroc",
    "valid/mse",
    "valid/spearman",
    "valid/r2",
    "valid/prediction_sd",
    "valid/strong_high_risk_misses",
    "train/mae",
    "train/prediction_sd",
    "train/r2",
)
PAIRED_METRICS = (
    "valid/mae",
    "valid/sign_auroc",
    "valid/strong_high_risk_misses",
    "train/mae",
)
PAIRS = (
    ("gated", "mean"),
    ("query", "mean"),
    ("query", "gated"),
    ("contextual", "mean"),
    ("contextual", "gated"),
    ("contextual", "query"),
)


def receipt_tags(receipt: dict) -> dict[str, str]:
    tags = {}
    for key in ("batch_id", "attempt_id", "execution_id"):
        value = receipt.get(key)
        if not isinstance(value, str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", value
        ):
            raise ValueError(f"Invalid receipt {key}: {value!r}")
        tags[f"training_{key}"] = value
    return tags


def metric_values(client, run_id: str, key: str) -> dict[int, float]:
    values = {}
    for metric in client.get_metric_history(run_id, key):
        if metric.step in values:
            previous = values[metric.step]
            both_nan = math.isnan(previous) and math.isnan(metric.value)
            if metric.value != previous and not both_nan:
                raise ValueError(f"Conflicting {key} values at step {metric.step}.")
        values[metric.step] = metric.value
    return values


def selected_metrics(client, run_id: str) -> dict:
    validation_mae = metric_values(client, run_id, "valid/mae")
    finite_mae = {
        step: value for step, value in validation_mae.items() if math.isfinite(value)
    }
    if not finite_mae:
        raise ValueError("No finite validation MAE history.")
    best = min(finite_mae, key=lambda step: (finite_mae[step], step))
    metrics: dict[str, float | None] = {"valid/mae": finite_mae[best]}
    for key in METRICS[1:]:
        history = metric_values(client, run_id, key)
        if best not in history:
            raise ValueError(f"Missing {key} at selected step {best}.")
        value = history[best]
        if not math.isfinite(value):
            if key != "valid/spearman":
                raise ValueError(f"Nonfinite {key} at selected step {best}.")
            # Correlation can be undefined for constant predictions.
            metrics[key] = None
        else:
            metrics[key] = value

    flags = []
    if len(finite_mae) < len(validation_mae):
        flags.append("nonfinite_validation_mae_history")
    if (r2 := metrics["valid/r2"]) is not None and r2 <= 0:
        flags.append("validation_mse_at_or_above_validation_target_mean")
    if metrics["valid/prediction_sd"] == 0:
        flags.append("constant_validation_predictions")
    return {"selected_step": best, "metrics": metrics, "flags": flags}


def summary(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def compare(client, receipt: dict) -> dict:
    tags = receipt_tags(receipt)
    historical = H1_HISTORICAL if receipt["batch_id"] in H1_BATCH_IDS else HISTORICAL
    status_items = receipt.get("runs")
    if not isinstance(status_items, list) or not all(
        isinstance(item, dict) for item in status_items
    ):
        raise ValueError("Invalid receipt run list.")
    runner_status = {item.get("id"): item for item in status_items}
    if len(runner_status) != len(status_items) or runner_status.keys() != set(
        CHILDREN.values()
    ):
        raise ValueError("Receipt must contain exactly the 12 planned child IDs.")

    filters = " AND ".join(f"tags.{key} = '{value}'" for key, value in tags.items())
    tracked = {name: [] for name in CHILDREN.values()}
    for run in client.search_runs([EXPERIMENT_ID], filters, max_results=100):
        if any(run.data.tags.get(key) != value for key, value in tags.items()):
            raise ValueError("MLflow returned a run outside the selected execution.")
        name = run.data.tags.get("training_run_id")
        if name not in tracked:
            raise ValueError(
                f"Unexpected MLflow child in the selected execution: {name!r}."
            )
        tracked[name].append(run)

    errors = [] if receipt.get("ended_at") else ["Runner execution is still open."]
    rows = {}
    commits = set()
    for (arm, seed), name in CHILDREN.items():
        status = runner_status[name]
        matches = tracked[name]
        row = {
            "arm": arm,
            "seed": seed,
            "child_id": name,
            "runner_state": status.get("state"),
            "exit_code": status.get("exit_code"),
            "mlflow_runs": [
                {"run_id": run.info.run_id, "status": run.info.status}
                for run in matches
            ],
        }
        rows[arm, seed] = row
        issue = None
        if status.get("state") != "succeeded" or status.get("exit_code") != 0:
            issue = "Runner has not recorded a successful exit."
        elif len(matches) != 1:
            issue = f"Expected exactly one MLflow run, found {len(matches)}."
        elif matches[0].info.status != "FINISHED":
            issue = f"MLflow status is {matches[0].info.status}."
        else:
            run = matches[0]
            source = run.data.tags.get("training_source_commit")
            recipe = run.data.tags.get("training_recipe_commit")
            if not all(
                value and re.fullmatch(r"[0-9a-f]{40}", value)
                for value in (source, recipe)
            ):
                issue = "Missing or malformed MLflow source/recipe commit tags."
            else:
                commits.add((source, recipe))
                try:
                    row.update(selected_metrics(client, run.info.run_id))
                except ValueError as error:
                    issue = str(error)
        if issue:
            row["issue"] = issue
            errors.append(f"{name}: {issue}")
    if len(commits) > 1:
        errors.append("The execution contains different source or recipe commits.")

    arms = {}
    for arm in ARMS:
        complete_rows = [
            rows[arm, seed]["metrics"] for seed in SEEDS if "metrics" in rows[arm, seed]
        ]
        if len(complete_rows) != len(SEEDS) or len(commits) != 1:
            continue
        metrics = {}
        for key in METRICS:
            values = [row[key] for row in complete_rows if row[key] is not None]
            metrics[key] = summary(values) if len(values) == len(SEEDS) else None
        arms[arm] = {
            "metrics": metrics,
            "delta_vs_historical_unpaired": {
                key: metrics[key]["mean"] - historical[key]
                for key in ("valid/mae", "valid/sign_auroc")
            },
        }

    paired = []
    if not errors:
        for candidate, control in PAIRS:
            deltas = {
                key: [
                    rows[candidate, seed]["metrics"][key]
                    - rows[control, seed]["metrics"][key]
                    for seed in SEEDS
                ]
                for key in PAIRED_METRICS
            }
            paired.append(
                {
                    "candidate": candidate,
                    "control": control,
                    "metrics": {
                        key: {
                            **summary(values),
                            "by_seed": dict(zip(SEEDS, values, strict=True)),
                        }
                        for key, values in deltas.items()
                    },
                }
            )

    return {
        "status": "incomplete" if errors else "complete",
        "execution": tags,
        "commits": [
            {"source": source, "recipe": recipe} for source, recipe in sorted(commits)
        ],
        "selection": "first logged step at minimum finite validation MAE",
        "seeds": SEEDS,
        "historical_reference": historical,
        "runs": list(rows.values()),
        "arm_summaries": arms,
        "seed_paired_deltas_candidate_minus_control": paired,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--status", type=Path, required=True, help="Local copy of runner status.json"
    )
    parser.add_argument(
        "--output", type=Path, help="Write aggregate JSON here instead of stdout"
    )
    parser.add_argument("--tracking-uri", default=TRACKING_URI)
    args = parser.parse_args(argv)

    from mlflow import MlflowClient

    try:
        receipt = json.loads(args.status.read_text(encoding="utf-8"))
        if not isinstance(receipt, dict):
            raise TypeError("Expected a runner receipt object.")
        report = compare(MlflowClient(tracking_uri=args.tracking_uri), receipt)
    except (OSError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
