"""Measure E636 sign agreement when low-margin scores are deferred to the assay."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
from matplotlib import pyplot as plt

from preprocessing.slide_statistics import file_digest, load_membership, write_json
from scripts.ml.e595_ridge_core import DRAWS, SEED, STRONG, arm_metrics
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws, write_rows
from scripts.ml.panther_core import load_dev_cohort
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e642_e636_test_inference import ARM, OOF, TEST, TEST_SLIDES
from scripts.ml.run_l1_mask_pool_ridge import check_file


EXPERIMENT = "E643"
AGREEMENT_TARGETS = (0.85, 0.90, 0.95)


def lock_operating_points(target, scores):
    """Choose the widest answer set attaining each E505-style OOF target."""
    margins = np.abs(scores)
    order = np.argsort(-margins, kind="stable")
    margins = margins[order]
    endpoints = np.r_[np.flatnonzero(np.diff(margins) != 0), len(order) - 1]
    correct = (scores >= 0) == (target >= 0)
    agreement = np.cumsum(correct[order])[endpoints] / (endpoints + 1)
    thresholds = {"all": 0.0}
    for aim in AGREEMENT_TARGETS:
        eligible = margins[endpoints[agreement >= aim]]
        thresholds[f"oof_{aim:.0%}"] = float(eligible[-1]) if len(eligible) else None
    return thresholds


def selection(target, scores, threshold):
    accept = np.abs(scores) >= threshold
    error = (scores >= 0) != (target >= 0)
    strong_high, strong_low = target <= -STRONG, target >= STRONG
    return (
        {
            "threshold": float(threshold),
            "slides": len(target),
            "answered": int(accept.sum()),
            "coverage": float(accept.mean()),
            "agreement_answered": float((~error)[accept].mean())
            if accept.any()
            else None,
            "wrong_answered": int((accept & error).sum()),
            "high_risk_answered": int((accept & (target < 0)).sum()),
            "low_risk_answered": int((accept & (target >= 0)).sum()),
            "strong_high_risk_answered": int((accept & strong_high).sum()),
            "strong_high_risk_wrong_answered": int(
                (accept & strong_high & error).sum()
            ),
            "strong_low_risk_answered": int((accept & strong_low).sum()),
            "strong_low_risk_wrong_answered": int((accept & strong_low & error).sum()),
        },
        accept,
        error,
    )


def ci(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return (
        np.quantile(finite, [0.025, 0.975]).tolist()
        if len(finite) >= 0.95 * len(values)
        else None
    )


def read_scores(directory, receipt, name, ids):
    path = directory / name
    if file_digest(path) != receipt["artifacts"][name]:
        raise ValueError(f"{name} checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["ids"], ids):
            raise ValueError(f"{name} slide order mismatch")
        return {key: data[key] for key in data.files if key != "ids"}


def require_finite_scores(name, scores, expected):
    if scores.shape != (expected,) or not np.isfinite(scores).all():
        raise ValueError(f"{name} is missing complete finite scores")


def assess(target, scores, families, thresholds):
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    points = {}
    for name, threshold in thresholds.items():
        if threshold is None:
            points[name] = None
            continue
        row, accepted, error = selection(target, scores, threshold)
        coverage, agreement = [], []
        for draw in draws:
            answered = accepted[draw]
            coverage.append(answered.mean())
            agreement.append(
                (~error[draw])[answered].mean() if answered.any() else np.nan
            )
        points[name] = row | {
            "deferred": len(target) - row["answered"],
            "coverage_ci": ci(coverage),
            "agreement_answered_ci": ci(agreement),
            "agreement_deferred": float((~error)[~accepted].mean())
            if (~accepted).any()
            else None,
            "strong_high_risk_deferred": int(((target <= -STRONG) & ~accepted).sum()),
            "strong_low_risk_deferred": int(((target >= STRONG) & ~accepted).sum()),
        }
    curve = []
    for threshold in np.unique(np.r_[0.0, np.abs(scores)])[::-1]:
        row, _, _ = selection(target, scores, threshold)
        curve.append(row | {"risk": 1.0 - row["agreement_answered"]})
    return {
        "slides": len(target),
        "families": len(set(families)),
        "all_scores": arm_metrics(target, scores)
        if len(np.unique(target >= 0)) == 2
        else None,
        "operating_points": points,
    }, curve


def plot_coverage(path, curves, results):
    fig, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    labels = {
        "training_oof": "Training OOF",
        "test": "Test (all slides)",
        "test_family_disjoint": "Test (family-disjoint)",
    }
    for name, rows in curves.items():
        (line,) = axis.plot(
            [row["coverage"] for row in rows],
            [row["risk"] for row in rows],
            label=labels[name],
            linewidth=1.5,
        )
        points = [
            row
            for row in results[name]["operating_points"].values()
            if row is not None and row["agreement_answered"] is not None
        ]
        axis.scatter(
            [row["coverage"] for row in points],
            [1.0 - row["agreement_answered"] for row in points],
            color=line.get_color(),
            s=20,
            zorder=3,
        )
    axis.set(
        xlabel="Coverage (share of slides answered)",
        ylabel="Sign error among answered slides",
        title="E636 risk-coverage",
        xlim=(0, 1.01),
        ylim=(0, None),
    )
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_report(path, results):
    lines = [
        "# E636 abstention study",
        "",
        "An answer requires an absolute predicted index at or above the frozen margin.",
        "The 85%, 90% and 95% targets use the lowest margin meeting each target on grouped training OOF scores, including all ties.",
        "The 90% training target is the primary operating point. The full curves are descriptive.",
        "A strong high-risk miss is an answered low-risk call on a slide with index ≤ -0.30.",
        "",
        "![Risk-coverage curves](risk-coverage.png)",
        "",
        "| Cohort | Training agreement target | Margin | Answered | Agreement among answers | Strong high-risk misses |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for cohort, result in results.items():
        for tier, row in result["operating_points"].items():
            label = "Answer all" if tier == "all" else tier.removeprefix("oof_")
            if row is None:
                lines.append(f"| {cohort} | {label} | Unavailable | | | |")
                continue
            agreement = row["agreement_answered"]
            agreement_text = (
                f"{agreement:.1%}" if agreement is not None else "Unavailable"
            )
            lines.append(
                f"| {cohort} | {label} | {row['threshold']:.5f} | "
                f"{row['answered']}/{row['slides']} ({row['coverage']:.1%}) | {agreement_text} | "
                f"{row['strong_high_risk_wrong_answered']} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config: dict, output: Path, scratch: Path) -> dict:
    if output.exists():
        raise FileExistsError("E643 output already exists")
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "stage").write_text("oof-thresholds", encoding="utf-8")
    directory = Path(config["inference_directory"])
    manifest_path = directory / "manifest.json"
    manifest_sha = file_digest(manifest_path)
    receipt = json.loads(manifest_path.read_bytes())
    if (
        receipt["experiment"] != "E642"
        or receipt["arm"] != ARM
        or receipt["config_sha256"] != config["inference_config_sha256"]
        or receipt["test_labels_opened"] is not False
    ):
        raise ValueError("Expected the pinned E642 inference output")
    cohort = load_dev_cohort(config)
    train = cohort.train_idx
    oof = read_scores(directory, receipt, OOF, cohort.ids[train].astype(str))["scores"]
    require_finite_scores("Training OOF", oof, len(train))
    thresholds = lock_operating_points(cohort.target[train], oof)
    threshold_receipt = {
        "arm": ARM,
        "source_cohort": "record_grouped_oof_v1",
        "oof_predictions_sha256": receipt["artifacts"][OOF],
        "primary_operating_point": "oof_90%",
        "margins": thresholds,
    }
    write_json(scratch / "thresholds.json", threshold_receipt)

    (scratch / "stage").write_text("test-evaluation", encoding="utf-8")
    mapping = load_membership(check_file(config["data_mapping"]), labels="test")
    ids = sorted(slide for slide, row in mapping.items() if row.split == "test")
    test = read_scores(directory, receipt, TEST, ids)
    target = np.array([mapping[slide].target for slide in ids], dtype=np.float64)
    require_finite_scores("Test predictions", test["scores"], TEST_SLIDES)
    require_finite_scores("Test labels", target, TEST_SLIDES)
    families = np.array([canonical_family(mapping[slide].record_num) for slide in ids])
    disjoint = test["family_disjoint"]
    if (
        disjoint.shape != (TEST_SLIDES,)
        or disjoint.dtype != np.bool_
        or disjoint.sum() != receipt["test_family_disjoint_slides"]
        or not disjoint.any()
    ):
        raise ValueError("Invalid E642 test family-overlap flags")
    partitions = {
        "training_oof": (cohort.target[train], oof, cohort.families[train]),
        "test": (target, test["scores"], families),
    }
    primary = "test"
    if not disjoint.all():
        primary = "test_family_disjoint"
        partitions[primary] = (
            target[disjoint],
            test["scores"][disjoint],
            families[disjoint],
        )
    results, curves = {}, {}
    for name, arrays in partitions.items():
        results[name], curves[name] = assess(*arrays, thresholds)

    (scratch / "stage").write_text("publish", encoding="utf-8")
    result = {
        "experiment": EXPERIMENT,
        "arm": ARM,
        "primary_test_cohort": primary,
        "inference_manifest_sha256": manifest_sha,
        "test_family_overlap_families": receipt["test_family_overlap_families"],
        "family_bootstrap_draws": DRAWS,
        "family_bootstrap_seed": SEED,
        "thresholds": threshold_receipt,
        "cohorts": results,
    }
    with TemporaryDirectory(prefix=".e643-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir(mode=0o700)
        write_json(stage / "thresholds.json", threshold_receipt)
        write_rows(
            stage / "risk-coverage.csv",
            [
                {"cohort": cohort, **row}
                for cohort, rows in curves.items()
                for row in rows
            ],
        )
        plot_coverage(stage / "risk-coverage.png", curves, results)
        write_report(stage / "report.md", results)
        result["artifacts"] = {p.name: file_digest(p) for p in sorted(stage.iterdir())}
        write_json(stage / "aggregate.json", result)
        stage.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    matplotlib.use("Agg")
    result = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
