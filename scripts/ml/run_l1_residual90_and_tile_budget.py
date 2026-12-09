"""Vary the tile count under the locked L1 Residual90 AND mask."""

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import roc_auc_score

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.fit_magnification_mask_screen import auc_draws, stratified_record_draws
from scripts.ml.run_l2_mask_threshold_grid import (
    fit_arm,
    fit_plan,
    load_development_data,
    paired_results,
    pooled_thresholds,
    read_scored_tiles,
    residual_keep,
    verify_replay,
)


def budget_means(vectors, full_mean, slide, seeds, budgets):
    """Uniform nested prefixes of a different permutation for each slide and seed."""
    means = np.zeros((len(budgets), len(seeds), len(full_mean)), dtype=np.float32)
    if not len(vectors):
        return means
    for seed_index, seed in enumerate(seeds):
        key = hashlib.sha256(f"{seed}:{slide}".encode()).digest()
        permutation = np.random.default_rng(int.from_bytes(key, "little")).permutation(
            len(vectors)
        )
        total = np.zeros(vectors.shape[1], dtype=np.float64)
        previous = 0
        for i, size in enumerate(budgets):
            if size >= len(vectors):
                means[i, seed_index] = full_mean
                continue
            total += vectors[permutation[previous:size]].sum(axis=0, dtype=np.float64)
            means[i, seed_index] = total / size
            previous = size
    return means


def pool_slide(item, *, archives, scratch, config, budgets, seeds):
    vectors, raw, xy = read_scored_tiles(
        item,
        archives=archives,
        scan=None,
        stride=config["stride"],
        width=config["width"],
        scratch=scratch,
        with_residual=True,
    )
    qc = residual_keep(raw, config["residual_cutoff"])
    lock = config["fixed_and_replay"]
    cutoffs = np.array([lock["epithelium"], lock["cancer"]])
    if qc.any():
        means, counts = pooled_thresholds(
            vectors[qc], raw[qc, :-1], config["thresholds"], fixed_and=cutoffs
        )
    else:
        means = np.zeros((2, config["width"]), dtype=np.float32)
        counts = np.zeros(2, dtype=np.int64)
    mask = qc & np.all(raw[:, 1:3].astype(np.float64) > cutoffs, axis=1)
    eligible = vectors[mask]
    if len(eligible) != counts[1]:
        raise ValueError(
            f"Fixed-mask tile count differs from the original sweep at bag {item[0]}"
        )
    coords = xy[mask]
    order = np.lexsort((coords[:, 1], coords[:, 0]))
    sampled = budget_means(eligible[order], means[1], item[1], seeds, budgets)
    return means, counts, sampled, len(vectors)


def predict(features, counts, target, fit, val, folds, alpha, fallback=None):
    val_fallback, oof_fallback = fallback if fallback is not None else (None, None)
    val_scores, _ = fit_arm(features, counts, target, fit, val, alpha, val_fallback)
    oof = np.full(len(target), np.nan)
    for eligible, held in folds:
        held_fallback = None if oof_fallback is None else oof_fallback[held]
        oof[held], _ = fit_arm(
            features, counts, target, eligible, held, alpha, held_fallback
        )
    return val_scores, oof


def evaluate(
    scored,
    used,
    available,
    target,
    members,
    budget,
    cohort,
    split,
    seeds,
    draws,
    boot_weights,
):
    y = target[members]
    predictions = np.asarray(scored)
    if not np.isfinite(predictions).all():
        raise ValueError("An assessment model failed to predict the fixed cohort")
    error = np.abs(predictions - y)
    seed_auc = np.asarray([roc_auc_score(y >= 0, pred) for pred in predictions])
    seed_mae = error.mean(axis=1)
    boot_auc = np.mean([auc_draws(y >= 0, pred, draws) for pred in predictions], axis=0)
    boot_mae = boot_weights @ error.mean(axis=0)
    retained = used[members]
    base_tiles = available[members]
    row = {
        "cohort": cohort,
        "split": split,
        "budget": budget,
        "slides": len(members),
        "nonempty_slides": int(np.count_nonzero(retained)),
        "mean_tiles_nonempty": float(retained[retained > 0].mean()),
        "tiles_used": int(retained.sum()),
        "pct_slides_reaching_budget": None
        if budget == "full"
        else float(100 * (base_tiles >= budget).mean()),
        "auroc": float(seed_auc.mean()),
        "mae": float(seed_mae.mean()),
        "auroc_seed_sd": float(seed_auc.std(ddof=1)) if len(seeds) > 1 else 0.0,
        "mae_seed_sd": float(seed_mae.std(ddof=1)) if len(seeds) > 1 else 0.0,
    }
    per_seed = [
        {
            "cohort": cohort,
            "split": split,
            "budget": budget,
            "seed": seed,
            "auroc": float(auc),
            "mae": float(mae),
        }
        for seed, auc, mae in zip(seeds, seed_auc, seed_mae, strict=True)
    ]
    return row, per_seed, {"auroc": boot_auc, "mae": boot_mae}


def score_curve(
    features, counts, samples, splits, folds, families, target, config, scope, cohort
):
    budgets, seeds = config["tile_budgets"], config["seeds"]
    train, val, fit, groups = fit_plan(splits, folds, families)
    train, val, fit = (members[scope[members]] for members in (train, val, fit))
    groups = [(a[scope[a]], b[scope[b]]) for a, b in groups]
    if (
        len(fit) < 2
        or any(len(a) < 2 or not len(b) for a, b in groups)
        or any(len(np.unique(target[m] >= 0)) != 2 for m in (train, val))
    ):
        return [], [], {}
    fallback = predict(
        features[0], counts[0], target, fit, val, groups, config["alpha"]
    )
    tasks = {
        name: (
            members,
            stratified_record_draws(
                target[members] >= 0,
                families[members],
                config["bootstrap_draws"],
                config["bootstrap_seed"],
            ),
        )
        for name, members in (("validation", val), ("train_oof", train))
    }
    boot_weights = {
        name: np.asarray(
            [np.bincount(d, minlength=len(members)) / len(d) for d in draws]
        )
        for name, (members, draws) in tasks.items()
    }
    results = {name: [] for name in tasks}
    seed_rows = []
    settings = [
        (budget, samples[i], np.minimum(counts[1], budget), seeds)
        for i, budget in enumerate(budgets)
        if cohort == "full_roster" or budget <= config["exact_cohort_minimum"]
    ]
    settings.append(("full", features[1:2], counts[1], ["full"]))
    for budget, means, used, sample_seeds in settings:
        scores = [
            predict(x, used, target, fit, val, groups, config["alpha"], fallback)
            for x in means
        ]
        for name, (members, draws) in tasks.items():
            preds = [
                val if name == "validation" else oof[members] for val, oof in scores
            ]
            row, seed_metrics, boot = evaluate(
                preds,
                used,
                counts[1],
                target,
                members,
                budget,
                cohort,
                name,
                sample_seeds,
                draws,
                boot_weights[name],
            )
            seed_rows.extend(seed_metrics)
            results[name].append((row, boot))
        print(f"{cohort}: scored budget {budget}", flush=True)

    summary, shared_draws = [], {}
    for split, scored in results.items():
        if cohort == "full_roster" and config.get("export_bootstrap"):
            members, draws = tasks[split]
            fingerprint = hashlib.sha256(np.asarray(members, dtype="<i8").tobytes())
            for draw in draws:
                fingerprint.update(
                    np.asarray([len(draw), *draw], dtype="<i8").tobytes()
                )
            shared_draws[f"{split}_draws_sha256"] = np.asarray(fingerprint.hexdigest())
            for metric in ("auroc", "mae"):
                shared_draws[f"{split}_{metric}"] = np.stack(
                    [boot[metric] for _, boot in scored]
                )
        full_row, full_boot = scored[-1]
        previous = None
        for row, boot in scored:
            for name in ("auroc", "mae"):
                low, high = np.quantile(boot[name], (0.025, 0.975))
                row[f"{name}_ci_low"], row[f"{name}_ci_high"] = float(low), float(high)
                for label, other in (
                    ("full", (full_row, full_boot)),
                    ("previous", previous),
                ):
                    delta = low = high = None
                    if other is not None:
                        other_row, other_boot = other
                        delta = row[name] - other_row[name]
                        low, high = map(
                            float,
                            np.quantile(boot[name] - other_boot[name], (0.025, 0.975)),
                        )
                    row[f"delta_{name}_vs_{label}"] = delta
                    row[f"delta_{name}_vs_{label}_ci_low"] = low
                    row[f"delta_{name}_vs_{label}_ci_high"] = high
            summary.append(row)
            previous = row, boot
    return summary, seed_rows, shared_draws


def plot(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    cohorts = list(dict.fromkeys(r["cohort"] for r in rows))
    fig, grid = plt.subplots(
        2,
        len(cohorts),
        squeeze=False,
        figsize=(6 * len(cohorts), 7.5),
        layout="constrained",
    )
    for j, cohort in enumerate(cohorts):
        for i, metric in enumerate(("auroc", "mae")):
            ax = grid[i, j]
            for split, label in (
                ("train_oof", "Grouped training OOF"),
                ("validation", "Archived validation"),
            ):
                data = [r for r in rows if (r["cohort"], r["split"]) == (cohort, split)]
                x = [r["mean_tiles_nonempty"] for r in data]
                y = [r[metric] for r in data]
                (line,) = ax.plot(x, y, "o-", label=label, markersize=4)
                ax.fill_between(
                    x,
                    [r[f"{metric}_ci_low"] for r in data],
                    [r[f"{metric}_ci_high"] for r in data],
                    color=line.get_color(),
                    alpha=0.14,
                )
                ax.scatter(x[-1], y[-1], color=line.get_color(), marker="D", s=35)
            ax.set(
                xscale="log",
                xlabel="Mean tiles used per nonempty slide",
                ylabel="AUROC" if metric == "auroc" else "Index MAE",
            )
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.grid(alpha=0.22)
        grid[0, j].set_title(
            "Full roster with tile caps"
            if cohort == "full_roster"
            else "Fixed subset with exact tile counts"
        )
        grid[0, j].legend(fontsize=8, loc="best")
    fig.suptitle("Fixed L1 Residual90 AND mask · Diamonds show all eligible tiles")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def run(config_path, output, scratch, workers):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(config_path.read_text())
    budgets, seeds = config["tile_budgets"], config["seeds"]
    if (config["level"], config["scores"]["mode"], config["residual_cutoff"]) != (
        1,
        "embedded",
        0.9,
    ):
        raise ValueError(
            "The budget experiment requires the locked L1 Residual90 input"
        )
    if (
        not budgets
        or budgets != sorted(set(budgets))
        or budgets[0] < 1
        or len(set(seeds)) != len(seeds)
        or not seeds
    ):
        raise ValueError("Expected increasing positive caps and distinct seeds")
    slides, splits, target, folds, families, archives, inventories = (
        load_development_data(config, scratch)
    )
    shape = (len(slides), config["width"])
    full = np.empty((2, *shape), dtype=np.float32)
    counts = np.empty((2, len(slides)), dtype=np.int64)
    samples = np.empty((len(budgets), len(seeds), *shape), dtype=np.float32)
    source_counts = np.empty(len(slides), dtype=np.int64)
    items = [(i, s.slide_id, s.split) for i, s in enumerate(slides)]
    pool_one = partial(
        pool_slide,
        archives=archives,
        scratch=scratch,
        config=config,
        budgets=budgets,
        seeds=seeds,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in batched(items, 4 * workers):
            for item, (means, sizes, sampled, total) in zip(
                batch, pool.map(pool_one, batch), strict=True
            ):
                i = item[0]
                full[:, i], counts[:, i], samples[:, :, i], source_counts[i] = (
                    means,
                    sizes,
                    sampled,
                    total,
                )
                if (i + 1) % 100 == 0 or i + 1 == len(slides):
                    print(f"Pooled {i + 1}/{len(slides)} fixed-mask bags", flush=True)

    lock = config["fixed_and_replay"]
    arms = [
        ("all_tiles", None, None, None),
        ("and", None, lock["epithelium"], lock["cancer"]),
    ]
    reference, weights, _, _ = paired_results(
        full,
        counts,
        target,
        splits,
        folds,
        families,
        arms,
        config["alpha"],
        source_counts,
    )
    parity = verify_replay(lock, reference, weights)
    rows, seed_rows, shared_draws = score_curve(
        full,
        counts,
        samples,
        splits,
        folds,
        families,
        target,
        config,
        np.ones(len(slides), dtype=bool),
        "full_roster",
    )
    if not rows:
        raise ValueError("The sealed full roster is ineligible for the planned curve")
    exact = counts[1] >= config["exact_cohort_minimum"]
    exact_status = "outside scope"
    if config.get("run_exact_cohort", True):
        exact_rows, exact_seeds, _ = score_curve(
            full,
            counts,
            samples,
            splits,
            folds,
            families,
            target,
            config,
            exact,
            "exact_count",
        )
        rows.extend(exact_rows)
        seed_rows.extend(exact_seeds)
        exact_status = "scored" if exact_rows else "insufficient fold or class coverage"

    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        stage = Path(temp)
        for name, records in (("curve.csv", rows), ("per_seed.csv", seed_rows)):
            with (stage / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        if shared_draws:
            np.savez_compressed(stage / "family_bootstrap.npz", **shared_draws)
        plot(rows, stage / "tile_budget_curves.png")
        write_json(
            stage / "receipt.json",
            {
                "experiment": config["experiment"],
                "config_sha256": file_digest(config_path),
                "embedding_inventories": inventories,
                "replay_parity": parity,
                "candidate_rank": config.get("candidate_rank"),
                "exact_cohort": {
                    "minimum": config["exact_cohort_minimum"],
                    "counts": {
                        split: int(np.count_nonzero(exact & (splits == split)))
                        for split in ("train", "val")
                    },
                    "status": exact_status,
                },
                "artifacts": {
                    file.name: file_digest(file) for file in sorted(stage.iterdir())
                },
            },
        )
        os.rename(stage, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.config, args.output, args.scratch, args.workers)


if __name__ == "__main__":
    main()
