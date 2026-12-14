"""Plot validation-selected abstention and fixed-cutoff test evaluation."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from matplotlib.ticker import PercentFormatter
from plot_sweep import (
    COLORS,
    GRID,
    MUTED,
    OUTPUT,
    ROOT,
    plt,
    save_figure,
    set_figure_style,
)


E646 = (
    ROOT
    / "outputs/experiment-overview/evidence"
    / "e646-e636-validation-abstention-result-20261213.json"
)
VALIDATION_CURVE = OUTPUT / "abstention-validation-curve-data.json"


def validation_envelope(result):
    """Return maximum coverage at each agreement breakpoint in the saved grid."""
    validation = result["cohorts"]["validation"]
    slides = validation["slides"]
    if result["experiment"] == "E646":
        data = json.loads(VALIDATION_CURVE.read_text())
        if (
            data["source_sha256"] != result["artifacts"]["risk-coverage.csv"]
            or data["slides"] != slides
        ):
            raise ValueError(
                "The saved curve does not match the E646 validation receipt"
            )
        counts = dict(data["points"])
    else:
        counts = dict(result["validation_points"])
        if max(counts) != slides:
            raise ValueError(
                "The validation curve does not cover the full validation set"
            )
    for point in validation["operating_points"].values():
        if point is None:
            continue
        answered = point["answered"]
        correct = answered - point["wrong_answered"]
        if counts.get(answered, correct) != correct:
            raise ValueError(
                "The saved curve disagrees with a verified operating point"
            )
        counts[answered] = correct

    observations = [(Fraction(correct, n), n) for n, correct in counts.items()]
    targets = sorted({Fraction(0), *(agreement for agreement, _ in observations)})
    answered = [
        max(n for agreement, n in observations if agreement >= target)
        for target in targets
    ]
    return [float(target) for target in targets], [n / slides for n in answered]


def render(result):
    experiment = result["experiment"]
    is_c16 = experiment == "E652"
    if not is_c16 and experiment != "E646":
        raise ValueError("Expected the E646 or E652 receipt")
    title = "16-prototype model" if is_c16 else "24-prototype example"
    validation_slides = result["cohorts"]["validation"]["slides"]
    validation = result["cohorts"]["validation"]["operating_points"]
    subtitle = f"{title} ({experiment}) · {validation_slides} validation slides"
    if not is_c16:
        subtitle += f" · {result['cohorts']['test']['slides']} test slides"
    targets, coverage = validation_envelope(result)
    set_figure_style()
    fig = plt.figure(figsize=(9.3, 4.65), facecolor="white")
    fig.text(
        0.028,
        0.954,
        "Selecting an abstention cutoff on validation",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.028,
        0.871,
        subtitle,
        fontsize=10,
        color=MUTED,
        va="top",
    )

    ax = fig.add_axes((0.093, 0.215, 0.858, 0.57))
    ax.set(
        xlim=(0.77, 1.005 if is_c16 else 0.99),
        ylim=(0, 1),
        xlabel="Minimum assay agreement required on validation",
        ylabel="Coverage (slides answered)",
        xticks=[0.80, 0.85, 0.90, 0.95, 1.00] if is_c16 else [0.80, 0.85, 0.90, 0.95],
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y")
    ax.axvspan(0.897, 0.903, color=GRID, alpha=0.55, linewidth=0)
    ax.step(
        targets,
        coverage,
        where="pre",
        color=COLORS["joint"],
        linewidth=1.65,
        label="Maximum validation coverage",
    )
    if not is_c16:
        ax.scatter(
            [], [], color=COLORS["bce"], marker="s", label="Test at the same cutoff"
        )

    for target in (90,) if is_c16 else (85, 90, 95):
        key = f"val_{target}%"
        val_point = validation[key]
        if val_point is None:
            continue
        threshold = val_point["threshold"]
        if val_point["agreement_answered"] < target / 100:
            raise ValueError(f"{key} does not meet the validation target")

        x = target / 100
        points = [(val_point, x, COLORS["joint"], "o")]
        if not is_c16:
            test_point = result["cohorts"]["test"]["operating_points"][key]
            if threshold != test_point["threshold"]:
                raise ValueError(
                    f"{key} used different thresholds on validation and test"
                )
            test_x = x + 0.0028
            ax.plot(
                (x, test_x),
                (val_point["coverage"], test_point["coverage"]),
                color=COLORS["bce"],
                linewidth=0.85,
                linestyle="dotted",
            )
            points.append((test_point, test_x, COLORS["bce"], "s"))
        for point, marker_x, color, marker in points:
            ax.scatter(
                marker_x,
                point["coverage"],
                s=38,
                color=color,
                marker=marker,
                edgecolors="white",
                linewidths=0.65,
                zorder=3,
            )
            if target == 90 and point["agreement_answered"] is not None:
                is_test = marker == "s"
                label = (
                    f"{point['coverage']:.1%} answered\n"
                    f"{point['agreement_answered']:.1%} agreement"
                )
                if is_c16:
                    label += f"\nCutoff {threshold:.5f}"
                ax.annotate(
                    label,
                    xy=(marker_x, point["coverage"]),
                    xytext=((-12, -16) if is_test else (15, 11)),
                    textcoords="offset points",
                    ha="right" if is_test else "left",
                    va="top" if is_test else "bottom",
                    fontsize=8.5,
                    color=color,
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.75},
                )
        if not is_c16:
            ax.text(
                x,
                0.035,
                f"Cutoff {threshold:.3f}",
                ha="center",
                fontsize=8.5,
                color=MUTED,
            )

    if not is_c16:
        ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.text(
        0.028,
        0.061,
        "Curve from every attainable validation coverage. The shaded band marks the primary 90% target."
        if is_c16
        else "Curve from the saved validation coverage grid. The highlighted 90% target was primary in E646.",
        fontsize=8.5,
        color=MUTED,
    )
    save_figure(
        fig,
        "abstention-validation-targets-c16"
        if is_c16
        else "abstention-validation-targets-c24-preview",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, default=E646)
    args = parser.parse_args()
    render(json.loads(args.receipt.read_text()))


if __name__ == "__main__":
    main()
