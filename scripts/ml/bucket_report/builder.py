"""Validation, grouping and rendering for a single saved prediction cohort."""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import yaml


ASSETS = Path(__file__).resolve().parent
CONFIG_KEYS = {
    "task",
    "title",
    "value_label",
    "units",
    "columns",
    "positive_class",
    "negative_class",
    "class_threshold",
    "index_edges",
    "index_labels",
    "error_edges",
    "manifest_mae_key",
    "manifest_mae_tolerance",
}
OPTIONAL_CONFIG_KEYS = {"confidence"}
COLUMN_KEYS = {
    "slide_id",
    "record",
    "recorded",
    "predicted",
    "status",
    "viewer_url",
    "viewer_status",
    "overlay_status",
}


def finite_number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("Expected a numeric value rather than a boolean")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Expected a finite number")
    return number


def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or not CONFIG_KEYS <= set(config)
        or set(config) - CONFIG_KEYS - OPTIONAL_CONFIG_KEYS
    ):
        raise ValueError(
            f"Config must contain exactly: {', '.join(sorted(CONFIG_KEYS))}"
            f" (optional: {', '.join(sorted(OPTIONAL_CONFIG_KEYS))})"
        )
    if config["task"] not in ("regression", "classification"):
        raise ValueError("task must be regression or classification")
    for name in ("title", "value_label", "units", "positive_class", "negative_class"):
        if not isinstance(config[name], str) or not config[name].strip():
            raise ValueError(f"{name} must be a nonempty string")
    if config["positive_class"] == config["negative_class"]:
        raise ValueError("Positive and negative class names must differ")
    columns = config["columns"]
    if not isinstance(columns, dict) or set(columns) != COLUMN_KEYS:
        raise ValueError(
            f"columns must contain exactly: {', '.join(sorted(COLUMN_KEYS))}"
        )
    if any(
        not isinstance(value, str) or not value.strip() for value in columns.values()
    ):
        raise ValueError("Column mappings must be nonempty strings")
    config["class_threshold"] = finite_number(config["class_threshold"])
    config["manifest_mae_tolerance"] = finite_number(config["manifest_mae_tolerance"])
    if config["manifest_mae_tolerance"] < 0:
        raise ValueError("manifest_mae_tolerance cannot be negative")
    if config["manifest_mae_key"] is not None and not isinstance(
        config["manifest_mae_key"], str
    ):
        raise ValueError("manifest_mae_key must be a string or null")
    for name in ("index_edges", "error_edges"):
        edges = config[name]
        if not isinstance(edges, list) or len(edges) < 2:
            raise ValueError(f"{name} needs at least two edges")
        if any(isinstance(edge, bool) for edge in edges):
            raise ValueError(f"{name} cannot contain booleans")
        edges = [float(edge) for edge in edges]
        if any(math.isnan(edge) for edge in edges) or any(
            a >= b for a, b in pairwise(edges)
        ):
            raise ValueError(f"{name} must be strictly increasing without NaN")
        if any(not math.isfinite(edge) for edge in edges[1:-1]):
            raise ValueError(f"Only outer edges of {name} may be infinite")
        if edges[-1] != math.inf or edges[0] != (
            -math.inf if name == "index_edges" else 0
        ):
            raise ValueError(
                f"{name} must cover {'all real values' if name == 'index_edges' else '[0, +infinity)'}"
            )
        config[name] = edges
    if config["class_threshold"] not in config["index_edges"][1:-1]:
        raise ValueError("class_threshold must be an interior index edge")
    if config["task"] == "classification":
        if not 0 < config["class_threshold"] < 1:
            raise ValueError("A probability threshold must be between 0 and 1")
        for name in ("index_edges", "error_edges"):
            if any(not 0 < edge < 1 for edge in config[name][1:-1]):
                raise ValueError(
                    f"Interior probability bin edges in {name} must be between 0 and 1"
                )
    labels = config["index_labels"]
    if not isinstance(labels, list) or len(labels) != len(config["index_edges"]) - 1:
        raise ValueError("index_labels must match the number of index intervals")
    if any(not isinstance(label, str) or not label.strip() for label in labels) or len(
        set(labels)
    ) != len(labels):
        raise ValueError("index_labels must be unique nonempty strings")
    if len(labels) > 30 or len(config["error_edges"]) > 51:
        raise ValueError(
            "Use at most 30 index bins and 50 error bins for a readable report"
        )
    config["confidence"] = load_confidence(config.get("confidence"), config["task"])
    return config


def load_confidence(block: Any, task: str) -> dict | None:
    """Optional selective-prediction rule on |prediction - class_threshold|."""
    if block is None:
        return None
    if task != "regression":
        raise ValueError("confidence is supported for regression reports only")
    if not isinstance(block, dict) or set(block) != {"basis", "primary", "tiers"}:
        raise ValueError("confidence must contain exactly basis, primary and tiers")
    if not isinstance(block["basis"], str) or not block["basis"].strip():
        raise ValueError("confidence.basis must be a nonempty string")
    primary = finite_number(block["primary"])
    tiers = block["tiers"]
    if not isinstance(tiers, list) or not tiers:
        raise ValueError("confidence.tiers must be a nonempty list")
    parsed = []
    for tier in tiers:
        if not isinstance(tier, dict) or set(tier) != {"label", "threshold", "target"}:
            raise ValueError("Each confidence tier needs label, threshold and target")
        if not isinstance(tier["label"], str) or not tier["label"].strip():
            raise ValueError("Confidence tier labels must be nonempty strings")
        threshold, target = finite_number(tier["threshold"]), finite_number(tier["target"])
        if threshold <= 0 or not 0 < target < 1:
            raise ValueError("Tier thresholds must be > 0 and targets in (0, 1)")
        parsed.append({"label": tier["label"], "threshold": threshold, "target": target})
    parsed.sort(key=lambda tier: -tier["threshold"])
    if len({tier["threshold"] for tier in parsed}) != len(parsed):
        raise ValueError("Confidence tier thresholds must be unique")
    if primary not in [tier["threshold"] for tier in parsed]:
        raise ValueError("confidence.primary must equal one tier threshold")
    return {"basis": block["basis"], "primary": primary, "tiers": parsed}


def confidence_tier(margin: float, confidence: dict) -> str:
    for tier in confidence["tiers"]:
        if margin >= tier["threshold"]:
            return tier["label"]
    return "Unconfident"


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positives, negatives = labels.sum(), (~labels).sum()
    if not positives or not negatives:
        return None
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def subset_metrics(cases: list[dict], config: dict, *, seed: int = 0) -> dict:
    """Agreement metrics for one subset; positive = recorded >= class threshold."""
    n = len(cases)
    if not n:
        return {"n": 0}
    recorded = np.array([case["recorded"] for case in cases])
    predicted = np.array([case["predicted"] for case in cases])
    truth = np.array([case["recorded_positive"] for case in cases])
    call = np.array([case["predicted_positive"] for case in cases])
    correct = truth == call
    out: dict[str, Any] = {"n": n, "accuracy": float(correct.mean())}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(2000, n))
    boot = correct[draws].mean(axis=1)
    out["accuracy_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    for name, positive in ((config["positive_class"], True), (config["negative_class"], False)):
        is_true, is_call = truth == positive, call == positive
        tp = int((is_true & is_call).sum())
        precision = tp / int(is_call.sum()) if is_call.any() else None
        recall = tp / int(is_true.sum()) if is_true.any() else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else None
        )
        out[name] = {
            "recorded": int(is_true.sum()),
            "predicted": int(is_call.sum()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    recalls = [out[name]["recall"] for name in (config["positive_class"], config["negative_class"])]
    out["balanced_accuracy"] = (
        float(np.mean(recalls)) if all(value is not None for value in recalls) else None
    )
    out["auroc"] = _auroc(truth, predicted)
    out["spearman"] = (
        float(
            np.corrcoef(
                pd.Series(recorded).rank(method="average"),
                pd.Series(predicted).rank(method="average"),
            )[0, 1]
        )
        if n > 2
        else None
    )
    out["mae"] = float(np.abs(predicted - recorded).mean())
    strong = np.abs(recorded - config["class_threshold"]) >= 0.30
    out["strong_recorded"] = int(strong.sum())
    out["strong_wrong"] = int((strong & ~correct).sum())
    return out


def confidence_summary(cases: list[dict], config: dict) -> dict:
    confidence = config["confidence"]
    n = len(cases)
    summary = {
        "basis": confidence["basis"],
        "primary_threshold": confidence["primary"],
        "all": subset_metrics(cases, config),
        "confident": subset_metrics([c for c in cases if c["confident"]], config),
        "unconfident": subset_metrics([c for c in cases if not c["confident"]], config),
        "tiers": [],
    }
    for name in ("all", "confident", "unconfident"):
        summary[name]["coverage"] = summary[name]["n"] / n
    for tier in confidence["tiers"]:
        answered = [c for c in cases if c["predicted_margin"] >= tier["threshold"]]
        row = {**tier, **subset_metrics(answered, config)}
        row["coverage"] = len(answered) / n
        summary["tiers"].append(row)
    return summary


def interval(low: float, high: float) -> str:
    if low == -math.inf:
        return f"< {high:g}"
    if high == math.inf:
        return f"≥ {low:g}"
    return f"[{low:g}, {high:g})"


def safe_url(value: Any) -> str | None:
    if (
        not isinstance(value, str)
        or not value.strip()
        or any(ord(char) < 32 for char in value)
    ):
        return None
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            return None
    except ValueError:
        return None
    return value


def present(value: Any) -> str:
    return "" if value is None or pd.isna(value) else str(value)


def prepare_cases(frame: pd.DataFrame, config: dict) -> tuple[list[dict], list[dict]]:
    columns = config["columns"]
    required = [columns[name] for name in ("slide_id", "recorded", "predicted")]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    ids = frame[columns["slide_id"]].map(present)
    if (ids.str.strip() == "").any() or ids.duplicated().any():
        raise ValueError(
            "Slide IDs must be nonempty and unique, including excluded rows"
        )
    cases, excluded = [], []
    for source in frame.to_dict("records"):
        slide = present(source[columns["slide_id"]])
        reasons = []
        if columns["status"] in frame and present(source[columns["status"]]) != "ok":
            reasons.append("status_not_ok")
        values = {}
        for key in ("recorded", "predicted"):
            try:
                values[key] = finite_number(source[columns[key]])
            except (ValueError, TypeError, OverflowError):
                reasons.append(f"invalid_{key}")
        if config["task"] == "classification":
            if "recorded" in values and values["recorded"] not in (0, 1):
                reasons.append("recorded_label_not_binary")
            if "predicted" in values and not 0 <= values["predicted"] <= 1:
                reasons.append("predicted_probability_out_of_range")
        if reasons:
            excluded.append({"slide_id": slide, "reasons": reasons})
            continue
        recorded, predicted = values["recorded"], values["predicted"]
        error = abs(predicted - recorded)
        if not math.isfinite(error):
            excluded.append({"slide_id": slide, "reasons": ["nonfinite_error"]})
            continue
        viewer = safe_url(source.get(columns["viewer_url"]))
        link_reasons = []
        if viewer is None:
            link_reasons.append("missing_or_unsafe_viewer_url")
        for name in ("viewer_status", "overlay_status"):
            if columns[name] in frame and present(source[columns[name]]) != "ok":
                link_reasons.append(f"{name}_not_ok")
        if link_reasons:
            viewer = None
        threshold = config["class_threshold"]
        cases.append(
            {
                "slide_id": slide,
                "record": present(source.get(columns["record"])),
                **values,
                "signed_error": predicted - recorded,
                "absolute_error": error,
                "recorded_positive": recorded >= threshold,
                "predicted_positive": predicted >= threshold,
                "same_class": (recorded >= threshold) == (predicted >= threshold),
                "recorded_margin": abs(recorded - threshold),
                "predicted_margin": abs(predicted - threshold),
                "viewer_url": viewer,
                "link_issues": link_reasons,
            }
        )
        if config.get("confidence"):
            margin = abs(predicted - threshold)
            cases[-1]["confident"] = margin >= config["confidence"]["primary"]
            cases[-1]["confidence_tier"] = confidence_tier(margin, config["confidence"])
    if not cases:
        raise ValueError(
            f"No eligible {config['task']} slides; exclusions: {excluded[:5]}"
        )
    cases.sort(key=lambda row: (-row["absolute_error"], row["slide_id"]))
    return cases, excluded


def make_groups(cases: list[dict], config: dict) -> dict:
    labels = config["index_labels"]
    index_edges, error_edges = config["index_edges"], config["error_edges"]
    error_labels = [interval(a, b) for a, b in pairwise(error_edges)]
    class_labels = [config["negative_class"], config["positive_class"]]
    specs = {
        "index": {
            "title": "Recorded × predicted index",  # noqa: RUF001
            "x_label": "Predicted " + config["value_label"],
            "y_label": "Recorded " + config["value_label"],
            "x": labels,
            "y": labels,
        },
        "error": {
            "title": "Absolute error × class agreement",  # noqa: RUF001
            "x_label": "Class agreement",
            "y_label": "Absolute-error bucket",
            "x": ["Same class", "Different class"],
            "y": error_labels,
        },
        "class": {
            "title": "Recorded × predicted class",  # noqa: RUF001
            "x_label": "Predicted class",
            "y_label": "Recorded class",
            "x": class_labels,
            "y": class_labels,
        },
    }
    if config["task"] == "classification":
        specs["index"].update(
            title="Recorded class by predicted probability",
            x_label=f"Predicted {config['value_label']} bucket",
            y_label="Recorded class",
            y=class_labels,
        )
        error_labels[-1] = f"[{error_edges[-2]:g}, 1]"
    for name, spec in specs.items():
        cells = []
        for y, y_label in enumerate(spec["y"]):
            for x, x_label in enumerate(spec["x"]):
                cells.append(
                    {
                        "id": f"{name}-{y}-{x}",
                        "x": x,
                        "y": y,
                        "x_label": x_label,
                        "y_label": y_label,
                        "cases": [],
                    }
                )
        spec["cells"] = cells
    for i, case in enumerate(cases):
        rb = bisect_right(index_edges, case["recorded"]) - 1
        pb = bisect_right(index_edges, case["predicted"]) - 1
        eb = bisect_right(error_edges, case["absolute_error"]) - 1
        if config["task"] == "classification":
            rb = int(case["recorded_positive"])
        positions = {
            "index": (rb, pb),
            "error": (eb, 0 if case["same_class"] else 1),
            "class": (int(case["recorded_positive"]), int(case["predicted_positive"])),
        }
        for name, (y, x) in positions.items():
            cell = specs[name]["cells"][y * len(specs[name]["x"]) + x]
            cell["cases"].append(i)
            case[f"{name}_bucket"] = cell["id"]
    mae = math.fsum(row["absolute_error"] for row in cases) / len(cases)
    for name, spec in specs.items():
        members = [i for cell in spec["cells"] for i in cell["cases"]]
        if sorted(members) != list(range(len(cases))):
            raise ValueError(f"{name}: each eligible slide must occur exactly once")
        for cell in spec["cells"]:
            selected = [cases[i] for i in cell["cases"]]
            cell["count"] = len(selected)
            cell["mae"] = (
                math.fsum(row["absolute_error"] for row in selected) / len(selected)
                if selected
                else None
            )
            cell["title"] = (
                f"{spec['y_label']}: {cell['y_label']} · {spec['x_label']}: {cell['x_label']}"
            )
        weighted = math.fsum(
            cell["count"] * (cell["mae"] or 0) for cell in spec["cells"]
        ) / len(cases)
        if not math.isclose(weighted, mae, abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError(f"{name}: bucket MAE does not reconcile")
    return specs


def selected_cases(path: Path | None, cases: list[dict]) -> list[dict]:
    if path is None:
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    known = {row["slide_id"] for row in cases}
    if not isinstance(rows, list):
        raise ValueError("Selected cases must be a JSON array")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"slide_id", "note"}:
            raise ValueError("Each selected case needs exactly slide_id and note")
        if not isinstance(row["slide_id"], str) or not isinstance(row["note"], str):
            raise ValueError("Selected slide_id and note must be strings")
        if row["slide_id"] not in known or row["slide_id"] in seen:
            raise ValueError(
                f"Unknown, excluded or duplicate selected slide: {row['slide_id']}"
            )
        seen.add(row["slide_id"])
    return rows


def json_safe(value: Any) -> Any:
    """Represent infinite interval endpoints explicitly in strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return "-Infinity" if value < 0 else "Infinity"
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def dump(value: Any) -> str:
    return (
        json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False, indent=2)
        + "\n"
    )


def build_report(
    input_dir: Path,
    config_path: Path,
    output: Path,
    *,
    selected_path: Path | None = None,
    force: bool = False,
    expected_run_id: str | None = None,
    expected_experiment_id: str | None = None,
) -> dict:
    input_dir, output = Path(input_dir).resolve(), Path(output).resolve()
    if output == input_dir:
        raise ValueError("Output must differ from the input artifact directory")
    if output.exists() and (
        not output.is_dir() or (any(output.iterdir()) and not force)
    ):
        raise ValueError("Output is not an empty directory; use a new path or --force")
    config = load_config(config_path)
    source = input_dir / "slides.parquet"
    manifest_path = input_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json must be an object")
    if expected_run_id and manifest.get("explanation_run_id") != expected_run_id:
        raise ValueError(
            "Downloaded manifest does not match the requested explanation run"
        )
    if (
        expected_experiment_id
        and str(manifest.get("explanation_experiment_id")) != expected_experiment_id
    ):
        raise ValueError("Downloaded manifest does not match the requested experiment")
    frame = pd.read_parquet(source)
    cases, excluded = prepare_cases(frame, config)
    groups = make_groups(cases, config)
    picks = selected_cases(selected_path, cases)
    mae = math.fsum(case["absolute_error"] for case in cases) / len(cases)
    key = config["manifest_mae_key"]
    expected_mae = manifest.get("cohort_metrics", {}).get(key) if key else None
    # A manifest metric over the full successful cohort need not equal a reduced
    # cohort with missing truth. Record that distinction rather than comparing it.
    numeric_exclusions = any(
        any(reason != "status_not_ok" for reason in row["reasons"]) for row in excluded
    )
    metric_check = (
        "not_available"
        if expected_mae is None
        else "different_cohort"
        if numeric_exclusions
        else "passed"
    )
    if metric_check == "passed" and not math.isclose(
        mae,
        finite_number(expected_mae),
        rel_tol=0,
        abs_tol=config["manifest_mae_tolerance"],
    ):
        raise ValueError(
            f"Calculated MAE {mae} differs from manifest metric {expected_mae}; verify column mappings"
        )
    validation = {
        "input_rows": len(frame),
        "included_slides": len(cases),
        "excluded_slides": len(excluded),
        "exclusion_reasons": dict(
            Counter(reason for row in excluded for reason in row["reasons"])
        ),
        "slides_without_heatmap_link": sum(
            case["viewer_url"] is None for case in cases
        ),
        "overall_mae": mae,
        "same_class": sum(case["same_class"] for case in cases),
        "each_slide_once_per_grouping": True,
        "weighted_mae_matches_each_grouping": True,
        "manifest_mae_check": metric_check,
        "manifest_mae": expected_mae,
        "live_heatmap_access": "not_checked",
        "selected_slides": len(picks),
    }
    if config.get("confidence"):
        validation["confidence"] = confidence_summary(cases, config)
    provenance = {
        "explanation_run_id": manifest.get("explanation_run_id"),
        "source_run_id": manifest.get("source_run_id"),
        "split": manifest.get("split"),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "source_run_url": safe_url(manifest.get("mlflow_run_url")),
    }
    payload = {
        "schema_version": 1,
        "config": config,
        "provenance": provenance,
        "summary": validation,
        "cases": cases,
        "excluded": excluded,
        "groups": groups,
        "selected_cases": picks,
        "index_intervals": [interval(a, b) for a, b in pairwise(config["index_edges"])],
    }
    embedded = dump(payload).replace("<", "\\u003c")
    template = (ASSETS / "template.html").read_text(encoding="utf-8")
    # Insert data last: strings in user metadata must not become template tokens.
    document = template.replace(
        "/* REPORT_CSS */", (ASSETS / "report.css").read_text(encoding="utf-8")
    )
    document = document.replace(
        "/* REPORT_JS */", (ASSETS / "report.js").read_text(encoding="utf-8")
    )
    document = document.replace(
        "/* REVIEW_JS */", (ASSETS / "review.js").read_text(encoding="utf-8")
    )
    document = document.replace("__BUCKET_DATA__", embedded)
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(document, encoding="utf-8")
    (output / "bucket-data.json").write_text(dump(payload), encoding="utf-8")
    (output / "validation.json").write_text(dump(validation), encoding="utf-8")
    (output / "source-manifest.json").write_text(dump(manifest), encoding="utf-8")
    (output / "resolved-config.json").write_text(dump(config), encoding="utf-8")
    pd.DataFrame(cases).to_parquet(output / "assignments.parquet", index=False)
    (output / "excluded-slides.json").write_text(dump(excluded), encoding="utf-8")
    return {"report": str(output / "index.html"), **validation}
