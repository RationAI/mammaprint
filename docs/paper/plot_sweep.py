"""Render the main and supplementary figures for the Virchow2 sweep."""

import csv
from pathlib import Path

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FormatStrFormatter, FuncFormatter
from matplotlib.transforms import blended_transform_factory


ROOT = Path(__file__).resolve().parents[2]
SWEEP = ROOT / "outputs/sweep-dashboard/validation-20261209"
OUTPUT = ROOT / "outputs/paper-draft"
FACTORS = ("level", "head", "aggregation", "mask", "objective")
CONTRASTS = (
    ("level", "5", "2", "L5 to L2"),
    ("level", "3", "2", "L3 to L2"),
    ("aggregation", "max", "mean", "Max to mean"),
    ("aggregation", "transformer", "mean", "Transformer to mean"),
    ("aggregation", "mean", "attention", "Mean to attention"),
    ("mask", "tissue", "cm5", "Tissue to CM5"),
    ("mask", "cm5", "cm9", "CM5 to CM9"),
    ("head", "linear", "mlp", "Linear to MLP"),
    ("objective", "bce", "regression", "BCE to regression"),
    ("objective", "bce", "joint", "BCE to joint"),
)
POOLING = ("mean", "attention", "max", "transformer")
MASKS = {
    "tissue": "Tissue only",
    "cm5": "Cancer threshold 0.5",
    "cm9": "Cancer threshold 0.9",
    "e025": "Epithelium threshold 0.25",
    "ean5": "Epithelium and cancer (0.5)",
    "eor5": "Epithelium or cancer (0.5)",
}
RESOLUTIONS = {"2": 0.97, "3": 1.94, "4": 3.88, "5": 7.76}
OBJECTIVES = {"bce": "BCE", "regression": "Regression", "joint": "Joint"}
COLORS = {"bce": "#326da1", "regression": "#aa4b22", "joint": "#177c71"}
TEXT = "#172635"
MUTED = "#536578"
GRID = "#e4e9ef"
CONTRAST_LIMIT = 12
INTERACTION_FLOOR = 0.50


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def contrast_values(pairs, factor, before, after):
    column = FACTORS.index(factor)
    values = []
    for pair in pairs:
        if pair["changed_factor"] != factor:
            continue
        baseline = pair["baseline"].split("|")[column]
        candidate = pair["candidate"].split("|")[column]
        if (baseline, candidate) == (before, after):
            values.append(100 * float(pair["logged_delta_f1"]))
        elif (baseline, candidate) == (after, before):
            values.append(-100 * float(pair["logged_delta_f1"]))
    return np.asarray(values)


def draw_leaderboard(ax, ranking):
    top = ranking[:25]
    means = [float(row["validation_f1_mean"]) for row in top]
    fig = ax.figure
    table_coordinates = blended_transform_factory(fig.transFigure, ax.transData)
    columns = (0.028, 0.071, 0.112, 0.156, 0.209, 0.254)
    headings = ("Rank", "Level", "Mask", "Pooling", "Head", "Objective")
    for x, heading in zip(columns, headings, strict=True):
        fig.text(
            x,
            -1.08,
            heading,
            transform=table_coordinates,
            va="center",
            fontsize=7.65,
            fontweight="bold",
        )
    fig.add_artist(
        Line2D(
            [columns[0], 0.307],
            [-0.62, -0.62],
            transform=table_coordinates,
            color=GRID,
            linewidth=0.8,
        )
    )
    for y, row in enumerate(top):
        values = [float(row[f"seed_{seed}_validation_f1"]) for seed in range(3)]
        pooling = {
            "mean": "Mean",
            "attention": "Attn.",
            "max": "Max",
            "transformer": "Transf.",
        }[row["aggregation"]]
        head = "MLP" if row["head"] == "mlp" else "Linear"
        objective = (
            "Reg." if row["objective"] == "regression" else OBJECTIVES[row["objective"]]
        )
        cells = (
            f"{int(row['rank']):02d}",
            f"L{row['level']}",
            row["mask"].upper(),
            pooling,
            head,
            objective,
        )
        for x, value in zip(columns, cells, strict=True):
            fig.text(
                x,
                y,
                value,
                transform=table_coordinates,
                va="center",
                fontsize=8,
                color=MUTED,
            )
        ax.hlines(y, min(values), max(values), color="#c4d2df", linewidth=0.9)
        ax.scatter(
            values, [y] * len(values), s=17, color="#7b94ab", linewidths=0, zorder=3
        )
    ax.scatter(
        means, range(len(top)), marker="D", s=24, color=TEXT, linewidths=0, zorder=4
    )
    ax.axhspan(-0.5, 4.5, color="#f0f5f8", zorder=0)
    ax.set(ylim=(24.6, -0.6), xlabel="Validation F1", yticks=[])
    ax.xaxis.set_major_locator(FixedLocator([0.76, 0.77, 0.78, 0.79, 0.80]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(axis="x")


def draw_contrasts(ax, pairs, rng):
    labels = []
    for y, (factor, before, after, label) in enumerate(CONTRASTS):
        values = contrast_values(pairs, factor, before, after)
        labels.append(f"{label}  ({len(values)})")
        visible = values[np.abs(values) <= CONTRAST_LIMIT]
        ax.scatter(
            visible,
            y + rng.uniform(-0.20, 0.20, len(visible)),
            s=11,
            color="#527e9e",
            alpha=0.35,
            linewidths=0,
            zorder=2,
        )
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        ax.hlines(
            y,
            max(q1, -CONTRAST_LIMIT),
            min(q3, CONTRAST_LIMIT),
            color=TEXT,
            linewidth=2.3,
            zorder=3,
        )
        ax.scatter(
            median,
            y,
            marker="D",
            s=24,
            color=TEXT,
            edgecolor="white",
            linewidth=0.4,
            zorder=4,
        )
        below = np.count_nonzero(values < -CONTRAST_LIMIT)
        above = np.count_nonzero(values > CONTRAST_LIMIT)
        if below:
            ax.text(
                -14,
                y,
                f"\N{LEFTWARDS ARROW} {below}",
                ha="center",
                va="center",
                color=MUTED,
                fontsize=8,
            )
        if above:
            ax.text(
                14,
                y,
                f"{above} \N{RIGHTWARDS ARROW}",
                ha="center",
                va="center",
                color=MUTED,
                fontsize=8,
            )

    ax.axvspan(-16, -CONTRAST_LIMIT, color="#f0f5f8", linewidth=0)
    ax.axvspan(CONTRAST_LIMIT, 16, color="#f0f5f8", linewidth=0)
    ax.set(
        xlim=(-16, 16),
        ylim=(len(labels) - 0.5, -0.5),
        xlabel="Change in validation F1 (percentage points)",
        yticks=range(len(labels)),
        yticklabels=labels,
    )
    ax.xaxis.set_major_locator(FixedLocator([-12, -6, 0, 6, 12]))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: FuncFormatter.fix_minus(f"{value:g}"))
    )
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", labelsize=8.5, length=0)
    ax.minorticks_off()
    ax.axvline(0, color="#8493a3", linewidth=1.05, zorder=1)
    ax.grid(axis="x")


def draw_interactions(ax, ranking, head, rng):
    for position, pooling in enumerate(POOLING):
        for offset, objective in zip((-0.23, 0, 0.23), OBJECTIVES, strict=True):
            scores = np.asarray(
                [
                    float(row["validation_f1_mean"])
                    for row in ranking
                    if row["head"] == head
                    and row["aggregation"] == pooling
                    and row["objective"] == objective
                ]
            )
            x = position + offset
            visible = scores[scores >= INTERACTION_FLOOR]
            ax.scatter(
                x + rng.uniform(-0.078, 0.078, len(visible)),
                visible,
                s=17,
                color=COLORS[objective],
                alpha=0.52,
                linewidths=0,
                zorder=3,
            )
            median = np.median(scores)
            if median >= INTERACTION_FLOOR:
                ax.hlines(
                    median,
                    x - 0.104,
                    x + 0.104,
                    color=COLORS[objective],
                    linewidth=1.8,
                    zorder=4,
                )
            else:
                ax.annotate(
                    f"Median {median:.3f}",
                    xy=(x, 0.510),
                    xytext=(x - 0.11, 0.556),
                    ha="right",
                    va="center",
                    color=COLORS[objective],
                    fontsize=8.5,
                    arrowprops={
                        "arrowstyle": "-",
                        "color": COLORS[objective],
                        "linewidth": 0.8,
                    },
                )
            omitted = len(scores) - len(visible)
            if omitted:
                ax.text(
                    x,
                    0.484,
                    f"{omitted}\N{DOWNWARDS ARROW}",
                    ha="center",
                    va="center",
                    color=COLORS[objective],
                    fontsize=8.5,
                )
    ax.set(
        xlim=(-0.47, 3.47),
        ylim=(0.470, 0.831),
        xticks=range(len(POOLING)),
        xticklabels=[pool.title() for pool in POOLING],
        yticks=[0.50, 0.60, 0.70, 0.80],
    )
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(axis="y")
    ax.axhspan(0.470, INTERACTION_FLOOR, color="#f0f5f8", linewidth=0)
    ax.axhline(INTERACTION_FLOOR, color="#a6b0bb", linewidth=0.85, zorder=1)
    ax.set_title(
        "Linear head" if head == "linear" else "MLP head",
        loc="left",
        pad=7,
        fontsize=11,
        fontweight="bold",
    )


def draw_mask_supplement(ranking):
    fig = plt.figure(figsize=(9.3, 4.12), facecolor="white")
    fig.text(
        0.026,
        0.951,
        "Validation F1 across masks",
        fontsize=17,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.027,
        0.874,
        "One dot per configuration, averaged across three seeds",
        fontsize=9.5,
        color=MUTED,
        va="top",
    )
    distributions = fig.add_axes((0.231, 0.235, 0.454, 0.525))
    top_counts = fig.add_axes((0.755, 0.235, 0.204, 0.525), sharey=distributions)
    distributions.set_title(
        "F1 distribution", loc="left", pad=9, fontsize=11, fontweight="bold"
    )
    top_counts.set_title(
        "Top 25 configurations", loc="left", pad=9, fontsize=11, fontweight="bold"
    )

    rng = np.random.default_rng(20261214)
    counts = []
    for row_index, mask in enumerate(MASKS):
        scores = [
            float(row["validation_f1_mean"]) for row in ranking if row["mask"] == mask
        ]
        counts.append(sum(row["mask"] == mask for row in ranking[:25]))
        distributions.scatter(
            scores,
            row_index + rng.uniform(-0.2, 0.2, len(scores)),
            s=15,
            color="#7693aa",
            alpha=0.46,
            linewidths=0,
            zorder=2,
        )
        q1, median, q3 = np.percentile(scores, [25, 50, 75])
        distributions.hlines(row_index, q1, q3, color=TEXT, linewidth=2.1, zorder=3)
        distributions.scatter(
            median,
            row_index,
            s=33,
            color=TEXT,
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
        )
        distributions.scatter(
            max(scores),
            row_index,
            s=47,
            marker="D",
            color=COLORS["regression"],
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
        )

    positions = np.arange(len(MASKS))
    distributions.set(
        xlim=(0, 0.82),
        ylim=(len(MASKS) - 0.5, -0.5),
        xlabel="Validation F1",
        yticks=positions,
        yticklabels=list(MASKS.values()),
    )
    distributions.xaxis.set_major_locator(FixedLocator([0, 0.2, 0.4, 0.6, 0.8]))
    distributions.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    distributions.tick_params(axis="y", length=0)
    distributions.grid(axis="x")

    bars = top_counts.barh(positions, counts, height=0.48, color="#527e9e", zorder=2)
    top_counts.bar_label(bars, padding=4, color=TEXT, fontsize=9)
    top_counts.set(xlim=(0, 15), xlabel="Configuration count", xticks=[0, 5, 10, 15])
    top_counts.tick_params(axis="y", labelleft=False, length=0)
    top_counts.grid(axis="x")

    legend = [
        Line2D(
            [], [], color=TEXT, marker="o", linewidth=1.5, label="Median and middle 50%"
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="D",
            color=COLORS["regression"],
            label="Highest F1",
        ),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.016),
        ncol=2,
        frameon=False,
    )
    save_figure(fig, "sweep-s1-masks")


def draw_resolution_supplement(ranking):
    fig = plt.figure(figsize=(9.3, 4.12), facecolor="white")
    fig.text(
        0.026,
        0.951,
        "Validation F1 by resolution and pooling",
        fontsize=17,
        fontweight="bold",
        va="top",
    )
    ax = fig.add_axes((0.173, 0.182, 0.644, 0.562))
    colorbar_ax = fig.add_axes((0.86, 0.182, 0.019, 0.562))
    scores = np.full((len(RESOLUTIONS), len(POOLING)), np.nan)
    counts = np.zeros_like(scores, dtype=int)
    for y, level in enumerate(RESOLUTIONS):
        for x, pooling in enumerate(POOLING):
            values = [
                float(row["validation_f1_mean"])
                for row in ranking
                if row["level"] == level and row["aggregation"] == pooling
            ]
            counts[y, x] = len(values)
            if values:
                scores[y, x] = np.median(values)

    count_per_cell = np.unique(counts[counts > 0]).item()
    fig.text(
        0.027,
        0.874,
        f"Median validation F1 with n = {count_per_cell} configurations per populated cell",
        fontsize=9.5,
        color=MUTED,
        va="top",
    )
    matrix = ax.imshow(
        scores, cmap="Blues", vmin=0.65, vmax=0.78, aspect="auto", interpolation="none"
    )
    for (y, x), score in np.ndenumerate(scores):
        if np.isnan(score):
            ax.add_patch(
                Rectangle(
                    (x - 0.5, y - 0.5),
                    1,
                    1,
                    facecolor="#f1f3f5",
                    edgecolor=GRID,
                    hatch="///",
                )
            )
            ax.text(
                x,
                y,
                "Outside\npublished grid",
                ha="center",
                va="center",
                fontsize=8.5,
                color=MUTED,
                bbox={"facecolor": "#f1f3f5", "edgecolor": "none", "pad": 2.5},
            )
            continue
        red, green, blue, _ = matrix.cmap(matrix.norm(score))
        color = (
            "white" if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.51 else TEXT
        )
        ax.text(
            x,
            y,
            f"{score:.3f}",
            ha="center",
            va="center",
            color=color,
            fontsize=13,
            fontweight="bold",
        )

    ax.set(
        xticks=range(len(POOLING)),
        xticklabels=[pool.title() for pool in POOLING],
        yticks=range(len(RESOLUTIONS)),
        yticklabels=[
            f"L{level}\n{resolution:.2f} \N{MICRO SIGN}m/px"
            for level, resolution in RESOLUTIONS.items()
        ],
    )
    ax.xaxis.tick_top()
    ax.tick_params(which="both", length=0, pad=7)
    ax.set_xticks(np.arange(len(POOLING) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(RESOLUTIONS) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.3)
    ax.spines["bottom"].set_visible(False)
    colorbar = fig.colorbar(matrix, cax=colorbar_ax, ticks=[0.65, 0.70, 0.75, 0.78])
    colorbar.set_label("Median validation F1")
    colorbar.ax.tick_params(length=2.5)
    save_figure(fig, "sweep-s2-resolution-pooling")


def save_figure(fig, stem):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{stem}.pdf")
    fig.savefig(OUTPUT / f"{stem}.png", dpi=200)
    plt.close(fig)


def set_figure_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": "#9aa8b5",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.linewidth": 0.65,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "pdf.fonttype": 42,
        }
    )


def main():
    ranking = sorted(
        read_csv(SWEEP / "validation-ranking.csv"), key=lambda row: int(row["rank"])
    )
    pairs = read_csv(SWEEP / "one-factor-comparisons.csv")
    rng = np.random.default_rng(20261213)
    set_figure_style()
    fig = plt.figure(figsize=(9.3, 9.3), facecolor="white")
    fig.text(
        0.027,
        0.968,
        "Validation performance across the Virchow2 sweep",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.028,
        0.931,
        f"{len(ranking)} configurations  ·  {3 * len(ranking):,} runs  ·  3 seeds per configuration",
        color=MUTED,
        fontsize=10,
        va="top",
    )

    fig.text(0.028, 0.883, "A   Top 25 configurations", fontsize=12, fontweight="bold")
    fig.text(
        0.028,
        0.858,
        "Dots are seeds, diamonds are configuration means",
        color=MUTED,
        fontsize=8.5,
    )
    draw_leaderboard(fig.add_axes((0.313, 0.484, 0.205, 0.354)), ranking)

    fig.text(0.535, 0.883, "B   One-factor contrasts", fontsize=12, fontweight="bold")
    fig.text(
        0.535,
        0.858,
        "Median and middle 50%. Pair counts in parentheses.",
        color=MUTED,
        fontsize=8.5,
    )
    draw_contrasts(fig.add_axes((0.708, 0.484, 0.265, 0.354)), pairs, rng)
    fig.text(
        0.71,
        0.434,
        f"Arrows count changes outside \N{PLUS-MINUS SIGN}{CONTRAST_LIMIT} points.",
        color=MUTED,
        fontsize=8,
    )

    fig.text(
        0.028, 0.394, "C   Pooling, objective and head", fontsize=12, fontweight="bold"
    )
    fig.text(
        0.028,
        0.369,
        f"Dots are three-seed means. Bars are medians. Arrows count scores below {INTERACTION_FLOOR:.2f}.",
        color=MUTED,
        fontsize=8.5,
    )
    linear = fig.add_axes((0.1, 0.089, 0.376, 0.234))
    mlp = fig.add_axes((0.575, 0.089, 0.376, 0.234), sharey=linear)
    draw_interactions(linear, ranking, "linear", rng)
    draw_interactions(mlp, ranking, "mlp", rng)
    linear.set_ylabel("Validation F1")
    mlp.set_ylabel("Validation F1")
    mlp.tick_params(axis="y", labelleft=True)
    legend = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            color=COLORS[key],
            label=label,
            markersize=5,
        )
        for key, label in OBJECTIVES.items()
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        ncol=3,
        frameon=False,
    )

    save_figure(fig, "sweep-figure")
    draw_mask_supplement(ranking)
    draw_resolution_supplement(ranking)


if __name__ == "__main__":
    main()
