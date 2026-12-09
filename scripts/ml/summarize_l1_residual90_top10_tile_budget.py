"""Verify ten completed Jobs and summarize their paired tile-budget curves."""

import argparse
import csv
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

from preprocessing.slide_statistics import write_json
from scripts.ml.render_l1_residual90_top10_tile_budget_jobs import (
    CONFIG,
    RANKS,
    directory_name,
    render,
)
from scripts.ml.render_l2_mask_threshold_grid_job import PROJECT, ROOT


SPLITS = ("train_oof", "validation")
METRICS = ("auroc", "mae")


def load_report(rank, experiment, config_sha256):
    def read(name):
        source = f"/projects/{PROJECT}/{directory_name(rank)}/{name}"
        url = "https://xopat.rationai.cloud.trusted.e-infra.cz/api/raw?" + urlencode(
            {"path": source}
        )
        limit = 2 * 1024**2
        with urlopen(url, timeout=30) as response:
            data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"Unexpected artifact size for rank {rank}: {name}")
        return data

    receipt = json.loads(read("receipt.json"))
    if (receipt["experiment"], receipt["candidate_rank"]) != (experiment, rank):
        raise ValueError(f"Unexpected receipt for rank {rank}")
    if receipt["config_sha256"] != config_sha256:
        raise ValueError(f"Configuration checksum mismatch for rank {rank}")
    files = {}
    for name in ("curve.csv", "family_bootstrap.npz"):
        data = read(name)
        if hashlib.sha256(data).hexdigest() != receipt["artifacts"][name]:
            raise ValueError(f"Checksum mismatch for rank {rank} {name}")
        files[name] = data
    with np.load(
        io.BytesIO(files["family_bootstrap.npz"]), allow_pickle=False
    ) as archive:
        bootstrap = dict(archive)
    return {
        "rank": rank,
        "receipt": receipt,
        "bootstrap": bootstrap,
        "rows": [
            r
            for r in csv.DictReader(io.StringIO(files["curve.csv"].decode()))
            if r["cohort"] == "full_roster"
        ],
    }


def aggregate(reports, study):
    budgets = [*map(str, study["tile_budgets"]), "full"]
    if [r["rank"] for r in reports] != [r["rank"] for r in study["configs"]]:
        raise ValueError("The aggregate requires every pinned rank exactly once")
    summary, individual = [], []
    for split in SPLITS:
        by_rank = [
            [r for r in report["rows"] if r["split"] == split] for report in reports
        ]
        fingerprints = {r["bootstrap"][f"{split}_draws_sha256"].item() for r in reports}
        if len(fingerprints) != 1 or any(
            [str(r["budget"]) for r in rows] != budgets for rows in by_rank
        ):
            raise ValueError("Rank reports disagree on budgets or paired family draws")
        for i, rows in enumerate(by_rank):
            evaluation = study["configs"][i]["expected"]
            prefix = "val" if split == "validation" else "train_oof"
            for metric in METRICS:
                if not np.isclose(
                    float(rows[-1][metric]),
                    evaluation[f"{prefix}_with_fallback_{metric}"],
                    rtol=0,
                    atol=1e-9,
                ):
                    raise ValueError(
                        "A full-budget result differs from the selected sweep row"
                    )
        for metric in METRICS:
            point = np.asarray([[float(r[metric]) for r in rows] for rows in by_rank])
            bootstrap = np.stack([r["bootstrap"][f"{split}_{metric}"] for r in reports])
            if (
                bootstrap.shape
                != (len(reports), len(budgets), study["bootstrap_draws"])
                or not np.isfinite(bootstrap).all()
            ):
                raise ValueError("Malformed paired bootstrap values")
            delta = point - point[:, -1:]
            mean_draws = (bootstrap - bootstrap[:, -1:, :]).mean(axis=0)
            for i, budget in enumerate(budgets):
                low, high = map(float, np.quantile(mean_draws[i], (0.025, 0.975)))
                summary.append(
                    {
                        "split": split,
                        "metric": metric,
                        "budget": budget,
                        "mean_score": float(point[:, i].mean()),
                        "mean_delta_from_full": float(delta[:, i].mean()),
                        "paired_family_ci_low": low,
                        "paired_family_ci_high": high,
                        "min_config_delta": float(delta[:, i].min()),
                        "max_config_delta": float(delta[:, i].max()),
                        "mean_actual_tiles_per_nonempty_slide": float(
                            np.mean(
                                [
                                    float(rows[i]["mean_tiles_nonempty"])
                                    for rows in by_rank
                                ]
                            )
                        ),
                    }
                )
                individual.extend(
                    {
                        "rank": report["rank"],
                        "split": split,
                        "metric": metric,
                        "budget": budget,
                        "score": float(point[j, i]),
                        "delta_from_full": float(delta[j, i]),
                        "mean_actual_tiles_per_nonempty_slide": float(
                            by_rank[j][i]["mean_tiles_nonempty"]
                        ),
                    }
                    for j, report in enumerate(reports)
                )
    return summary, individual


def plot(summary, individual, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for i, split in enumerate(SPLITS):
        for j, metric in enumerate(METRICS):
            ax = grid[i, j]
            panel = [r for r in summary if (r["split"], r["metric"]) == (split, metric)]
            x = np.arange(len(panel))
            for rank in RANKS:
                rows = [
                    r
                    for r in individual
                    if (r["rank"], r["split"], r["metric"]) == (rank, split, metric)
                ]
                ax.plot(
                    x,
                    [r["delta_from_full"] for r in rows],
                    color="#95a7b3",
                    alpha=0.55,
                    linewidth=1,
                )
            ax.axhline(0, color="#5f7280", linestyle="--", linewidth=1)
            ax.fill_between(
                x,
                [r["paired_family_ci_low"] for r in panel],
                [r["paired_family_ci_high"] for r in panel],
                color="#137a82",
                alpha=0.18,
            )
            ax.plot(
                x,
                [r["mean_delta_from_full"] for r in panel],
                "o-",
                color="#137a82",
                markersize=4,
            )
            ax.set(
                xticks=x,
                xticklabels=[r["budget"] for r in panel],
                xlabel="Tile cap per slide",
                ylabel=f"Change in {metric.upper()} vs full",
            )
            ax.set_title(
                ("Grouped training OOF" if i == 0 else "Archived validation")
                + f" · {metric.upper()}"
            )
            ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Ten validation-selected L1 AND masks\nIndividual curves and equal-weight mean with paired 95% intervals"
    )
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    study = json.loads((ROOT / CONFIG).read_text())
    config_hashes = {
        rank: job["metadata"]["annotations"][
            "mammaprint.rationai.org/input-config-sha256"
        ]
        for rank, job in zip(RANKS, render()["items"], strict=True)
    }
    with ThreadPoolExecutor(max_workers=5) as pool:
        reports = list(
            pool.map(
                lambda rank: load_report(
                    rank, study["experiment"], config_hashes[rank]
                ),
                RANKS,
            )
        )
    summary, individual = aggregate(reports, study)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f".{args.output.name}-", dir=args.output.parent
    ) as temp:
        stage = Path(temp)
        for name, rows in (
            ("average_curve.csv", summary),
            ("individual_curves.csv", individual),
        ):
            with (stage / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        plot(summary, individual, stage / "average_curve.png")
        write_json(stage / "source_receipts.json", [r["receipt"] for r in reports])
        os.rename(stage, args.output)


if __name__ == "__main__":
    main()
