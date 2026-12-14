"""Render the single-encoder comparisons from the verified E638 and E573 aggregates."""

import json
from math import isclose

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter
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
OOF = "grouped_oof_1428"
VALIDATION = "validation_304"


def load_matched_results():
    e638 = json.loads(
        (
            EVIDENCE / "e638-published-encoder-stacking-aggregate-20261212.json"
        ).read_text()
    )
    e573 = json.loads(
        (EVIDENCE / "e573-prov-gigapath-ridge-aggregate-20261212.json").read_text()
    )
    for split in (OOF, VALIDATION):
        matched = e638["cohorts"][split]
        gigapath = e573["cohorts"][split]
        same_draws = (
            matched["bootstrap_draw_sha256"] == gigapath["bootstrap_draw_sha256"]
        )
        same_reference = isclose(
            matched["arm_metrics"]["h1_residual90"]["auroc"],
            gigapath["arm_metrics"]["e563"]["auroc"],
            abs_tol=1e-12,
        )
        if not (same_draws and same_reference):
            raise ValueError(
                f"Encoder results have different reference evaluations for {split}"
            )
    return e638["cohorts"], e573["cohorts"]


def format_delta(value):
    return f"{value:+.4f}".replace("-", "\N{MINUS SIGN}")


def main():
    matched, gigapath = load_matched_results()
    encoders = (
        ("H-optimus-1", matched, "h1_residual90", None),
        ("H-optimus-0", matched, "h0_residual90", "h0_residual90_minus_h1_residual90"),
        (
            "Virchow2",
            matched,
            "virchow2_residual90",
            "virchow2_residual90_minus_h1_residual90",
        ),
        (
            "Prov-GigaPath",
            gigapath,
            "prov_gigapath_mean",
            "prov_gigapath_mean_minus_e563",
        ),
    )

    set_figure_style()
    fig = plt.figure(figsize=(9.3, 3.38), facecolor="white")
    fig.text(
        0.028,
        0.946,
        "Tile encoder comparison",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.028,
        0.849,
        "Mean-pooled ridge on matched L1 CM5 Residual90 tiles",
        fontsize=10,
        color=MUTED,
        va="top",
    )

    fig.add_artist(
        Rectangle(
            (0.824, 0.193),
            0.151,
            0.59,
            transform=fig.transFigure,
            facecolor="#f0f5f8",
            linewidth=0,
        )
    )
    fig.text(0.028, 0.719, "Tile encoder", fontsize=10, fontweight="bold", va="center")
    fig.text(0.211, 0.743, "OOF AUROC", fontsize=10, fontweight="bold", ha="center")
    fig.text(
        0.211, 0.689, f"{matched[OOF]['slides']:,} slides", color=MUTED, ha="center"
    )
    fig.text(
        0.286, 0.743, "Paired OOF AUROC difference", fontsize=10, fontweight="bold"
    )
    fig.text(0.286, 0.689, "Encoder minus H-optimus-1", color=MUTED)
    fig.text(
        0.627, 0.719, "Difference [95% CI]", fontsize=9, fontweight="bold", va="center"
    )
    fig.text(
        0.899,
        0.743,
        "Validation set",
        fontsize=10,
        fontweight="bold",
        ha="center",
    )
    fig.text(
        0.899,
        0.689,
        f"AUROC · {matched[VALIDATION]['slides']:,} slides",
        color=MUTED,
        ha="center",
    )

    ax = fig.add_axes((0.286, 0.193, 0.317, 0.453), facecolor="none")
    ax.set(
        xlim=(-0.039, 0.0040),
        ylim=(len(encoders) - 0.5, -0.5),
        yticks=[],
        xticks=[-0.03, -0.02, -0.01, 0],
        xlabel="AUROC difference",
    )
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.axvline(0, color="#8594a4", linewidth=1.0, linestyle="--", zorder=1)
    ax.grid(axis="x")
    row_coordinates = blended_transform_factory(fig.transFigure, ax.transData)
    for y, (name, source, arm, contrast) in enumerate(encoders):
        fig.add_artist(
            Line2D(
                [0.028, 0.975],
                [y - 0.5, y - 0.5],
                transform=row_coordinates,
                color=GRID,
                linewidth=0.8,
            )
        )
        fig.text(
            0.028,
            y,
            name,
            transform=row_coordinates,
            va="center",
            fontsize=11,
            fontweight="bold" if contrast is None else "normal",
        )
        fig.text(
            0.211,
            y,
            f"{source[OOF]['arm_metrics'][arm]['auroc']:.5f}",
            transform=row_coordinates,
            ha="center",
            va="center",
            fontsize=11,
        )
        fig.text(
            0.899,
            y,
            f"{source[VALIDATION]['arm_metrics'][arm]['auroc']:.5f}",
            transform=row_coordinates,
            ha="center",
            va="center",
            color=MUTED,
            fontsize=11,
        )

        if contrast is None:
            ax.scatter(
                0,
                y,
                s=33,
                marker="D",
                facecolor="white",
                edgecolor=TEXT,
                linewidth=1.1,
                zorder=3,
            )
            fig.text(
                0.627,
                y,
                "Reference",
                transform=row_coordinates,
                va="center",
                color=MUTED,
            )
            continue
        comparison = source[OOF]["contrasts"][contrast]
        delta = comparison["delta_auroc"]
        low, high = comparison["delta_auroc_ci"]
        ax.errorbar(
            delta,
            y,
            xerr=[[delta - low], [high - delta]],
            fmt="o",
            color=COLORS["bce"],
            markersize=5,
            linewidth=1.6,
            capsize=3,
            zorder=3,
        )
        fig.text(
            0.627,
            y,
            f"{format_delta(delta)} [{format_delta(low)}, {format_delta(high)}]",
            transform=row_coordinates,
            va="center",
            fontsize=8.5,
        )

    save_figure(fig, "encoder-comparison")


if __name__ == "__main__":
    main()
