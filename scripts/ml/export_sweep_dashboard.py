"""Export the canonical seeds 0–2 sweep as CSV and a portable HTML dashboard.

Usage:
    uv run python scripts/ml/export_sweep_dashboard.py --output-dir outputs/sweep-dashboard
    uv run python scripts/ml/export_sweep_dashboard.py --output-dir outputs/sweep-dashboard --publish

Publication creates a separate analysis run; training runs are read only.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from mlflow import MlflowClient


TRACKING_URI = "https://mlflow-s3.rationai.cloud.trusted.e-infra.cz"
SEEDS = (0, 1, 2)
METRICS = ("f1", "precision", "recall", "specificity", "accuracy", "auroc", "mse", "mae")
NAME = re.compile(
    r"mammaprint-sweep-(?P<mask>tissue|cm5|cm9|e025|eor5|ean5)"
    r"-l(?P<level>[2345])-(?P<head>linear|mlp)"
    r"-(?P<aggregation>mean|max|attention|transformer)"
    r"-(?P<objective>bce|regression|joint)-s(?P<seed>\d+)$"
)
TEMPLATE_DIR = Path(__file__).with_name("sweep_dashboard")


def render_dashboard(output: Path, payload: dict) -> None:
    html = (TEMPLATE_DIR / "dashboard.html").read_text()
    html = html.replace("/* DASHBOARD_CSS */", (TEMPLATE_DIR / "dashboard.css").read_text())
    html = html.replace("/* CHARTS_JS */", (TEMPLATE_DIR / "charts.js").read_text())
    html = html.replace("/* DASHBOARD_JS */", (TEMPLATE_DIR / "dashboard.js").read_text())
    validation = payload.get("validation")
    html = html.replace("<!-- VALIDATION_PANEL -->", (TEMPLATE_DIR / "validation.html").read_text() if validation else "")
    html = html.replace("/* VALIDATION_JS */", (TEMPLATE_DIR / "validation.js").read_text() if validation else "")
    # Store column names once so the portable report stays small.
    embedded = {"meta": payload["meta"], "columns": list(payload["rows"][0]),
                "values": [list(row.values()) for row in payload["rows"]]}
    if validation:
        embedded["validation"] = validation
    html = html.replace("__SWEEP_DATA__", json.dumps(embedded, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"))
    (output / "index.html").write_text(html)


def grid() -> tuple[list[dict], list[dict], dict]:
    """Read the declared sweep dimensions without importing its job submitter."""
    tree = ast.parse(Path(__file__).with_name("run_train_sweep.py").read_text())
    constants = {}
    wanted = {"DATASETS", "LEVELS", "HEADS", "AGGREGATORS", "EXPERIMENTS"}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    constants[target.id] = ast.literal_eval(node.value)
    dimensions = {
        "mask": list(constants["DATASETS"]),
        "level": list(constants["LEVELS"]),
        "head": list(constants["HEADS"]),
        "aggregation": list(constants["AGGREGATORS"]),
        "objective": list(constants["EXPERIMENTS"]),
    }
    combinations = [
        dict(zip(dimensions, values))
        for values in itertools.product(*dimensions.values())
    ]
    expected = [config for config in combinations if not is_excluded(config)]
    excluded = [config for config in combinations if is_excluded(config)]
    return expected, excluded, dimensions


def is_excluded(config: dict) -> bool:
    return config["level"] in (2, 3) and config["aggregation"] == "transformer"


def finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def run_name(config: dict, seed: int) -> str:
    return (
        f"mammaprint-sweep-{config['mask']}-l{config['level']}-{config['head']}"
        f"-{config['aggregation']}-{config['objective']}-s{seed}"
    )


def metric_names(objective: str) -> dict[str, str]:
    prefix = {"bce": "", "joint": "joint_", "regression": "thresholded_"}[objective]
    result = {
        name: f"test/{prefix}{name}"
        for name in ("f1", "precision", "recall", "specificity")
    }
    if objective != "regression":
        result.update({name: f"test/{prefix}{name}" for name in ("accuracy", "auroc")})
    if objective in ("joint", "regression"):
        result["mse"] = "test/joint_mse" if objective == "joint" else "test/mse"
    if objective == "regression":
        result["mae"] = "test/mae"
    return result


def export(client: MlflowClient, experiment_id: str, output: Path) -> dict:
    expected, excluded, dimensions = grid()
    by_name = {}
    excluded_names = set()
    attempts = 0
    token = None
    while True:
        page = client.search_runs(
            [experiment_id], "attributes.run_name LIKE 'mammaprint-sweep-%'",
            max_results=5000, page_token=token,
        )
        for run in page:
            attempts += 1
            match = NAME.fullmatch(run.info.run_name or "")
            if not match:
                continue
            config = match.groupdict()
            config["level"] = int(config["level"])
            config["seed"] = int(config["seed"])
            if config["seed"] not in SEEDS:
                continue
            names = metric_names(config["objective"])
            if run.info.status != "FINISHED" or finite(run.data.metrics.get(names["f1"])) is None:
                continue
            if is_excluded(config):
                excluded_names.add(run.info.run_name)
                continue
            previous = by_name.get(run.info.run_name)
            if previous is None or (run.info.end_time or run.info.start_time, run.info.run_id) > (
                previous[0].info.end_time or previous[0].info.start_time, previous[0].info.run_id
            ):
                by_name[run.info.run_name] = (run, config, names)
        token = page.token
        if not token:
            break

    expected_names = {run_name(config, seed) for config in expected for seed in SEEDS}
    missing = expected_names - by_name.keys()
    unexpected = by_name.keys() - expected_names
    if missing or unexpected:
        raise ValueError(
            f"Snapshot is not the declared complete grid: {len(missing)} missing, "
            f"{len(unexpected)} unexpected. Examples: {sorted(missing | unexpected)[:10]}"
        )

    rows = []
    for name, (run, config, names) in sorted(by_name.items()):
        scores = {metric: finite(run.data.metrics.get(names.get(metric, ""))) for metric in METRICS}
        rows.append({
            **config,
            "encoder": "virchow2",
            # The dashboard and catalog read the unprefixed names; both hold test scores.
            **scores,
            **{f"test_{metric}": value for metric, value in scores.items()},
            "f1_metric": names["f1"],
            "run_name": name,
            "run_id": run.info.run_id,
            "mlflow_url": f"{TRACKING_URI}/#/experiments/{experiment_id}/runs/{run.info.run_id}",
            "status": run.info.status,
            "start_time_utc": datetime.fromtimestamp(run.info.start_time / 1000, timezone.utc).isoformat(),
            "end_time_utc": datetime.fromtimestamp(run.info.end_time / 1000, timezone.utc).isoformat(),
            "git_commit": run.data.tags.get("mlflow.source.git.commit", ""),
            "recovery_of": run.data.tags.get("recovery_of", ""),
        })

    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "sweep-runs.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    not_exported = []
    for config in excluded:
        finished = [seed for seed in SEEDS if run_name(config, seed) in excluded_names]
        not_exported.append({
            **config,
            "status": "missing from sweep-runs.csv",
            "reason": "excluded by configuration",
            "finished_seeds": " ".join(map(str, finished)),
            "seeds_without_finished_run": " ".join(str(seed) for seed in SEEDS if seed not in finished),
        })
    with (output / "missing-configurations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(not_exported[0]))
        writer.writeheader()
        writer.writerows(not_exported)
    metadata = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tracking_uri": TRACKING_URI,
        "experiment_id": experiment_id,
        "seeds": list(SEEDS),
        "dimensions": dimensions,
        "configuration_count": len(expected),
        "run_count": len(rows),
        "source_attempts": attempts,
        "excluded_configurations": "aggregation=transformer AND level IN (2,3)",
        "exclusion_basis": "Configuration, not actual assigned GPU; all other configurations are retained.",
        "missing_configuration_count": len(not_exported),
        "missing_finished_run_count": len(excluded_names),
        "metric_split": "test. The unprefixed metric columns, such as mae, equal the test_ columns. No validation metric is exported.",
        "canonical_rule": "Latest FINISHED attempt with a finite objective-specific test F1 per configuration and seed.",
        "averaging": "Mean selected seeds per configuration; equal configuration weighting within each matched context, then equal context weighting.",
        "f1_definition": "Positive class luminal A. BCE: test/f1; joint: test/joint_f1; regression: test/thresholded_f1 (index >= 0).",
        "missing_metrics": "Unavailable secondary metrics remain null. Never imputed as zero.",
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    payload = {"meta": metadata, "rows": rows}
    (output / "snapshot.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    render_dashboard(output, payload)
    (output / "README.txt").write_text(
        f"MammaPrint sweep explorer\nSnapshot: {metadata['generated_at']}\n"
        f"{len(rows)} canonical runs; {len(expected)} configurations; seeds 0, 1, 2.\n\n"
        "Open index.html in a browser. Data, styles and logic are embedded; no internet connection is required.\n"
        "Use comparison cards to fix one or more parameters; all remaining dimensions are averaged.\n"
        "Matching settings mode intersects the parameter dimensions whose selections are the same in every card.\n"
        "Different selections define the contrast and are averaged within each shared context.\n"
        "Each configuration must have every selected seed for the selected metric.\n"
        "First average selected seeds per configuration; then configurations within context; then contexts equally.\n"
        "In all available mode configurations receive equal weight, with no cross-group matching.\n"
        "Error bars describe SD across configuration seed means; they are not confidence intervals.\n"
        "Seed SD is the root mean within-configuration seed variance.\n"
        "Paired deltas and win/tie/loss counts use shared contexts, after averaging seeds and any contrast dimensions.\n"
        "These are descriptive comparisons on a shared test cohort, not independent patient-level experiments.\n"
        "Repeatedly selecting configurations by test performance can overfit this test cohort.\n"
        "Secondary metrics may be unavailable for some objectives; the UI reports all exclusions.\n"
        "Level 2 and 3 transformers are excluded by configuration; other configurations remain regardless of GPU.\n"
        f"missing-configurations.csv lists those {len(not_exported)} configurations and the seeds that did finish in MLflow "
        f"({len(excluded_names)} finished runs not exported).\n"
        "Every metric in sweep-runs.csv is a test metric. The unprefixed columns, such as mae, repeat the test_ columns.\n"
        "The CSV retains full-precision metrics, identifiers, metric names and source links.\n"
        "The dashboard is a dated snapshot. Regenerate and republish to incorporate new runs.\n"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sweep-dashboard"))
    parser.add_argument("--reuse-snapshot", action="store_true", help="Rebuild HTML from this output directory's existing snapshot, without fetching new runs.")
    parser.add_argument("--comparison-figures", action="store_true", help="Also render report figures with the dashboard's shared comparison and chart code (requires Node.js and Chrome/Chromium).")
    parser.add_argument("--publish", action="store_true", help="Create a separate MLflow analysis run and upload the snapshot.")
    args = parser.parse_args()
    client = MlflowClient(tracking_uri=TRACKING_URI)
    if args.reuse_snapshot:
        payload = json.loads((args.output_dir / "snapshot.json").read_text())
        meta = payload["meta"]
        if hashlib.sha256((args.output_dir / "sweep-runs.csv").read_bytes()).hexdigest() != meta["csv_sha256"]:
            raise ValueError("Existing CSV does not match the snapshot checksum")
        render_dashboard(args.output_dir, payload)
    else:
        experiment = client.get_experiment_by_name("MammaPrint")
        if experiment is None:
            raise ValueError("MammaPrint experiment is unavailable")
        meta = export(client, experiment.experiment_id, args.output_dir)
    print(json.dumps(meta, indent=2))
    print(f"Dashboard: {args.output_dir.resolve() / 'index.html'}")
    if args.comparison_figures:
        if __package__:
            from scripts.ml.export_sweep_comparison import build_figures
        else:
            from export_sweep_comparison import build_figures

        build_figures(args.output_dir / "snapshot.json", args.output_dir / "comparison-figures")
    if args.publish:
        run = client.create_run(
            meta["experiment_id"],
            run_name=f"mammaprint-sweep-analysis-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}",
            tags={"analysis.kind": "sweep-comparison", "analysis.snapshot": meta["generated_at"],
                  "analysis.scope": "seeds0-2-excluding-l2-l3-transformer",
                  "mlflow.note.content": "Portable interactive sweep comparison. Open index.html under artifacts; download and open locally if the preview is restricted."},
        )
        try:
            for key in ("configuration_count", "run_count", "excluded_configurations", "csv_sha256"):
                client.log_param(run.info.run_id, key, meta[key])
            client.log_artifacts(run.info.run_id, str(args.output_dir))
            client.set_terminated(run.info.run_id, "FINISHED")
        except Exception:
            client.set_terminated(run.info.run_id, "FAILED")
            raise
        publication = {"run_id": run.info.run_id, "url": f"{TRACKING_URI}/#/experiments/{meta['experiment_id']}/runs/{run.info.run_id}/artifacts"}
        (args.output_dir.parent / "publication.json").write_text(json.dumps(publication, indent=2) + "\n")
        print("Published:", publication["url"])


if __name__ == "__main__":
    main()
