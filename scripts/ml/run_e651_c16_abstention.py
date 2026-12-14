"""Summarize C16 test abstention and render a figure from aggregate counts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from preprocessing.slide_statistics import file_digest, load_membership


EXPERIMENT = "E651"
PREDICTIONS = "test-predictions.private.npz"


def coverage_counts(target, scores):
    """Include all slides with tied absolute scores at each threshold."""
    margins = np.abs(scores)
    order = np.argsort(-margins, kind="stable")
    ordered = margins[order]
    endpoints = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(order) - 1]
    correct = (scores[order] >= 0) == (target[order] >= 0)
    return np.column_stack((endpoints + 1, np.cumsum(correct)[endpoints])).tolist()


def load_test_predictions(config):
    predictions = Path(config["predictions"]["path"])
    mapping_path = Path(config["data_mapping"]["path"])
    for spec, path in (
        (config["predictions"], predictions),
        (config["data_mapping"], mapping_path),
    ):
        if file_digest(path) != spec["sha256"]:
            raise ValueError("An E650 input failed its checksum")
    mapping = load_membership(mapping_path, labels="test")
    ids = sorted(slide for slide, row in mapping.items() if row.split == "test")
    target = np.array([mapping[slide].target for slide in ids], dtype=np.float64)
    with np.load(predictions, allow_pickle=False) as data:
        if (
            not np.array_equal(data["ids"], ids)
            or data["family_disjoint"].shape != (len(ids),)
            or data["family_disjoint"].dtype != np.bool_
            or not data["family_disjoint"].all()
        ):
            raise ValueError("Unexpected E650 test roster")
        scores = data["scores"]
    if (
        len(ids) != config["slides"]
        or scores.shape != target.shape
        or not np.isfinite(scores).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Incomplete E650 test scores or labels")
    return ids, target, scores, mapping


def aggregate(config):
    ids, target, scores, _ = load_test_predictions(config)
    points = coverage_counts(target, scores)
    if points[-1] != [len(ids), len(ids) - config["wrong_signs"]]:
        raise ValueError("The answer-all point differs from E650")
    return {
        "experiment": EXPERIMENT,
        "source_experiment": "E650",
        "arm": config["arm"],
        "cohort": "historical_test",
        "slides": len(ids),
        "families": config["families"],
        "predictions_sha256": config["predictions"]["sha256"],
        "data_mapping_sha256": config["data_mapping"]["sha256"],
        "points": points,
    }


def render_report(receipt, stem):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    slides = receipt["slides"]
    counts = np.asarray(receipt["points"], dtype=np.int64)
    answered, correct = counts.T
    if (
        answered[0] <= 0
        or answered[-1] != slides
        or (correct < 0).any()
        or (correct > answered).any()
        or (np.diff(answered) <= 0).any()
        or (np.diff(correct) < 0).any()
        or (np.diff(answered - correct) < 0).any()
    ):
        raise ValueError("Invalid coverage curve counts")
    coverage, agreement = answered / slides, correct / answered
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ("slides", "answered", "correct", "coverage", "agreement_answered")
        )
        writer.writerows(
            (slides, n, k, f"{x:.12f}", f"{y:.12f}")
            for n, k, x, y in zip(answered, correct, coverage, agreement, strict=True)
        )

    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42}):
        fig, axis = plt.subplots(figsize=(5.4, 3.45), layout="constrained")
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e4e9ef", linewidth=0.7)
        axis.plot(coverage, agreement, color="#177c71", linewidth=1.5)
        axis.scatter(coverage[-1], agreement[-1], color="#177c71", s=18, zorder=3)
        axis.set(
            xlim=(0, 1.025),
            ylim=(max(0, float(agreement.min()) - 0.025), 1.025),
            xticks=np.linspace(0, 1, 6),
            xlabel="Coverage (share of test slides answered)",
            ylabel="Agreement among answers",
        )
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set_title(f"C16 historical test · {slides} slides", loc="left")
        fig.savefig(stem.with_suffix(".pdf"))
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("aggregate")
    worker.add_argument("--config", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("--receipt", type=Path, required=True)
    report.add_argument("--stem", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "aggregate":
        print(
            json.dumps(
                aggregate(json.loads(args.config.read_bytes())),
                separators=(",", ":"),
                allow_nan=False,
            )
        )
    else:
        render_report(json.loads(args.receipt.read_bytes()), args.stem)


if __name__ == "__main__":
    main()
