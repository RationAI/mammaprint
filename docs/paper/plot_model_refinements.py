"""Plot validation-set AUROC changes and high-risk miss counts."""

import argparse
import json
from itertools import pairwise
from math import isclose
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from matplotlib.transforms import blended_transform_factory
from plot_sweep import (
    COLORS,
    GRID,
    MUTED,
    ROOT,
    TEXT,
    plt,
    save_figure,
    set_figure_style,
)


EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
E636 = EVIDENCE / "e636-h1-panther-multiscale-epi-fcos-results-20261212.json"
E628 = EVIDENCE / "e628-h1-panther-epithelial-fcos-aggregate-20261211.json"
E653 = EVIDENCE / "e653-c16-validation-refinement-ci-result-20261214.json"
E654 = EVIDENCE / "e654-c16-validation-baseline-ci-result-20261214.json"
ARMS = (
    ("Mean-pooled ridge (E563)", "uniform"),
    ("Epithelial-weighted mean", "epithelial_weighted"),
    ("+ PANTHER (16 prototypes)", "panther_c16_epi"),
    ("+ Mitotic density (linear)", "panther_c16_epi_plus_fcos_lin"),
    ("+ Score-density interaction", "panther_c16_epi_plus_fcos_inter"),
)

# E628 records baseline contrasts for epithelial weighting and C16 PANTHER.
E628_ARMS = {
    "uniform": "uniform",
    "epithelial_weighted": "epithelial_weighted",
    "panther_c16_epi": "panther_c16_epithelial",
}


def paired_intervals(cohort, receipt):
    source = json.loads(E628.read_text())["cohorts"]["validation_304"]
    if cohort["slides"] != source["slides"]:
        raise ValueError("The E628 and E636 validation set sizes differ")
    for arm, source_arm in E628_ARMS.items():
        for metric in ("auroc", "index_mae"):
            if not isclose(
                cohort["arm_metrics"][arm][metric],
                source["arm_metrics"][source_arm][metric],
                rel_tol=0.0,
                abs_tol=1e-10,
            ):
                raise ValueError(f"The E628 replay differs for {arm} ({metric})")

    intervals = {
        arm: source["contrasts"][f"{E628_ARMS[arm]}_minus_uniform"]["delta_auroc_ci"]
        for arm in ("epithelial_weighted", "panther_c16_epi")
    }
    adjacent = json.loads(E653.read_text())["cohorts"]["validation_304"]
    if adjacent["bootstrap_draw_sha256"] != cohort["bootstrap_draw_sha256"]:
        raise ValueError("The E653 bootstrap draws differ from E636")
    steps = {}
    for (_, previous), (_, arm) in pairwise(ARMS):
        if arm in E628_ARMS:
            key = f"{E628_ARMS[arm]}_minus_{E628_ARMS[previous]}"
            contrast = source["contrasts"][key]
        else:
            contrast = adjacent["contrasts"][f"{arm}_minus_{previous}"]
        expected = (
            cohort["arm_metrics"][arm]["auroc"]
            - cohort["arm_metrics"][previous]["auroc"]
        )
        if not isclose(expected, contrast["delta_auroc"], rel_tol=0.0, abs_tol=1e-10):
            raise ValueError(f"The preceding-configuration contrast differs for {arm}")
        steps[arm] = contrast
    if receipt is not None:
        replay = receipt["cohorts"]["validation_304"]
        if (
            receipt["experiment"] != "E654"
            or receipt["source_experiment"] != "E636"
            or replay["slides"] != cohort["slides"]
            or replay["bootstrap_draw_sha256"] != cohort["bootstrap_draw_sha256"]
        ):
            raise ValueError(
                "The paired intervals do not match the E636 validation set"
            )
        for _, arm in ARMS[-2:]:
            contrast = replay["contrasts"][f"{arm}_minus_uniform"]
            expected = (
                cohort["arm_metrics"][arm]["auroc"]
                - cohort["arm_metrics"]["uniform"]["auroc"]
            )
            if not isclose(
                expected, contrast["delta_auroc"], rel_tol=0.0, abs_tol=1e-10
            ):
                raise ValueError(
                    f"The validation AUROC change differs from E636 for {arm}"
                )
            intervals[arm] = contrast["delta_auroc_ci"]
    return intervals, steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--receipt", type=Path, default=E654 if E654.is_file() else None
    )
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text()) if args.receipt else None
    cohort = json.loads(E636.read_text())["cohorts"]["validation_304"]
    intervals, steps = paired_intervals(cohort, receipt)
    baseline = cohort["arm_metrics"]["uniform"]["auroc"]
    gains = [100 * (cohort["arm_metrics"][arm]["auroc"] - baseline) for _, arm in ARMS]
    high_risk = cohort["high_risk"]
    strong_high_risk = cohort["strong_high_risk"]
    set_figure_style()
    fig = plt.figure(figsize=(10.2, 4.12), facecolor="white")
    fig.text(
        0.028,
        0.954,
        "Model refinements on the validation set",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.028,
        0.870,
        f"{cohort['slides']} slides · The plot uses mean-pooled ridge as the reference.",
        fontsize=10,
        color=MUTED,
        va="top",
    )

    ax = fig.add_axes((0.342, 0.210, 0.206, 0.481), facecolor="none")
    lower_limit = min(-0.55, min(ci[0] for ci in intervals.values()) * 100 - 0.08)
    upper_limit = max(1.85, max(ci[1] for ci in intervals.values()) * 100 + 0.08)
    ax.set(
        xlim=(lower_limit, upper_limit),
        ylim=(len(ARMS) - 0.5, -0.5),
        yticks=[],
        xlabel="AUROC gain vs. baseline (pp)",
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(axis="x")
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.plot(gains, range(len(ARMS)), color=COLORS["bce"], alpha=0.30, linewidth=1.1)

    columns = (
        (0.028, "Configuration", TEXT),
        (0.285, "AUROC", TEXT),
        (0.616, "vs. baseline\n(pp) [95% CI]", COLORS["bce"]),
        (0.750, "vs. preceding row\n(pp) [95% CI]", TEXT),
        (0.866, "High-risk\nmisses", TEXT),
        (0.955, "Strong\nmisses", COLORS["regression"]),
    )
    for x, label, color in columns:
        fig.text(
            x,
            0.750,
            label,
            ha="left" if x == columns[0][0] else "center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color=color,
        )

    coordinates = blended_transform_factory(fig.transFigure, ax.transData)
    for y, ((label, arm), gain) in enumerate(zip(ARMS, gains, strict=True)):
        metrics = cohort["arm_metrics"][arm]
        auroc = metrics["auroc"]
        correctly_called = high_risk * metrics["recall_b"]
        if not isclose(
            correctly_called, round(correctly_called), rel_tol=0.0, abs_tol=1e-10
        ):
            raise ValueError(
                f"High-risk recall does not resolve to a slide count for {arm}"
            )
        misses = high_risk - round(correctly_called)
        strong_misses = metrics["strong_high_risk_misses"]
        if (
            metrics["strong_high_risk_eligible"] != strong_high_risk
            or not 0 <= strong_misses <= misses
        ):
            raise ValueError(f"Inconsistent high-risk counts for {arm}")

        change_label = "0.00 (reference)"
        step_label = "—"
        if arm != "uniform":
            change_label = f"{gain:+.2f}"
            step = steps[arm]
            step_lower, step_upper = (100 * bound for bound in step["delta_auroc_ci"])
            step_label = f"{100 * step['delta_auroc']:+.2f}\n[{step_lower:+.2f}, {step_upper:+.2f}]"
            if arm in intervals:
                lower, upper = (100 * bound for bound in intervals[arm])
                change_label = f"{gain:+.2f}\n[{lower:+.2f}, {upper:+.2f}]"
                ax.hlines(y, lower, upper, color=COLORS["bce"], linewidth=1.35)
                ax.vlines(
                    [lower, upper],
                    y - 0.08,
                    y + 0.08,
                    color=COLORS["bce"],
                    linewidth=1.35,
                )
        ax.plot(gain, y, "o", color=COLORS["bce"], markersize=5)

        fig.add_artist(
            Line2D(
                [0.028, 0.985],
                [y - 0.5, y - 0.5],
                transform=coordinates,
                color=GRID,
                linewidth=0.8,
            )
        )
        weight = "bold" if y == len(ARMS) - 1 else "normal"
        fig.text(
            0.028,
            y,
            label,
            transform=coordinates,
            va="center",
            fontsize=9.4,
            fontweight=weight,
        )
        values = (
            f"{auroc:.5f}",
            change_label,
            step_label,
            str(misses),
            str(strong_misses),
        )
        for (x, _, color), value in zip(columns[1:], values, strict=True):
            fig.text(
                x,
                y,
                value,
                transform=coordinates,
                ha="center",
                va="center",
                fontsize=8.8,
                color=color,
                fontweight=weight,
                linespacing=1.15,
            )

    fig.text(
        0.028,
        0.044,
        "Whiskers show paired 95% CIs against the mean-pooled ridge.",
        color=MUTED,
        fontsize=8,
    )
    save_figure(fig, "model-refinements-risk-misses")


if __name__ == "__main__":
    main()
