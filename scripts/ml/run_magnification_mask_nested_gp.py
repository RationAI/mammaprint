"""Evaluate adaptive mask selection on held-out training-record folds."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import _matrix, digest, file_digest, write_json
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import (
    SCORE_COLUMNS,
    Archive,
    coordinates,
    load_scores,
    mask_groups,
    pool_masks,
)
from scripts.ml.run_magnification_mask_full_gp import (
    GATES,
    evaluate,
    fit_distinct,
    fold_predictions,
    key,
    proposal,
    proposals,
    reference_features,
)
from scripts.ml.run_magnification_mask_gp import (
    TrainingCohort,
    best_alpha,
    load_cohort,
    pool_batch,
    stage_training,
)


@dataclass
class OuterFold:
    number: int
    train: np.ndarray
    assess: np.ndarray
    inner: TrainingCohort
    reference_alpha: float
    reference_auc: np.ndarray
    reference_draws: np.ndarray
    draw_sets: list
    history: list[dict] = field(default_factory=list)
    seen_features: dict = field(default_factory=dict)
    radius_um: float = 0.0


def make_outer_folds(cohort, cm5, roster, alphas, seed, repeats) -> list[OuterFold]:
    folds = []
    for outer, (train, assess) in enumerate(cohort.folds):
        slices = []
        slides = tuple(cohort.slides[i] for i in train)
        records = np.array([roster[s]["record_num"] for s in slides])
        target = cohort.target[train]
        draw_sets = []
        for other, (_, held) in enumerate(cohort.folds):
            if other == outer:
                continue
            inner_val = np.searchsorted(train, held)
            if (inner_val >= len(train)).any() or not np.array_equal(
                train[inner_val], held
            ):
                raise ValueError(
                    "An inner assessment fold overlaps the outer assessment"
                )
            inner_fit = np.setdiff1d(np.arange(len(train)), inner_val)
            slices.append((inner_fit, inner_val))
            labels = target[inner_val] >= 0
            draws = stratified_record_draws(
                labels, records[inner_val], repeats, seed + 100 * outer + other
            )
            draw_sets.append((labels, draws))
        inner = TrainingCohort(slides, target, tuple(slices), len(set(records)))
        auc, scores = fold_predictions(cm5[train], inner, alphas)
        column = best_alpha(auc, alphas)
        boot = np.stack(
            [
                auc_draws(labels, pred[:, column], draws)
                for (labels, draws), pred in zip(draw_sets, scores, strict=True)
            ]
        )
        folds.append(
            OuterFold(
                outer + 1,
                train,
                assess,
                inner,
                alphas[column],
                auc[:, column],
                boot,
                draw_sets,
            )
        )
    return folds


def initial_points(cap: float, stride_um: float, seed: int) -> list[dict]:
    points = qmc.Sobol(3, scramble=True, seed=seed).random_base2(4)
    rows = []
    for gate_index, gate in enumerate(GATES):
        for i, (e, c, u) in enumerate(points[gate_index * 5 : gate_index * 5 + 5]):
            radii = [
                0.0,
                float(stride_um * np.expm1(u * np.log1p(cap / stride_um))),
                float(u * cap),
                float(u * cap),
                cap,
            ]
            rows.append(proposal(gate, float(e), float(c), radii[i], "sobol_initial"))
    return rows


def slide_bounds(archive, cache, cohort, stride, mpp):
    def diagonal(slide):
        table = pq.ParquetFile(cache / archive.files[slide]["name"]).read(
            columns=["x", "y"], use_threads=False
        )
        xy = coordinates(table, stride, slide)
        if not len(xy):
            raise ValueError("Empty training tile coordinates")
        return float(np.linalg.norm(np.ptp(xy, axis=0))) * mpp

    with ThreadPoolExecutor(max_workers=8) as executor:
        return np.array(list(executor.map(diagonal, cohort.slides)))


def search_round(
    *,
    archive,
    cache,
    cohort,
    outer,
    scan,
    settings,
    width,
    batch,
    seed,
    alphas,
    small,
    executor,
):
    choices, pool_policies, locations = [], [], {}
    mpp, stride = settings["mpp"], settings["stride"]
    for fold in outer:
        fold_seed = seed + fold.number * 1009
        batch_specs = (
            initial_points(fold.radius_um, stride * mpp, fold_seed)
            if batch == 1
            else proposals(fold.history, fold.radius_um, stride * mpp, fold_seed, batch)
        )
        seen = {key(p) for p in fold.history}
        if (
            len(batch_specs) != 10
            or len({key(p) for p in batch_specs}) != 10
            or any(key(p) in seen for p in batch_specs)
        ):
            raise ValueError("A fold proposed duplicate or missing policies")
        positions = []
        for policy in batch_specs:
            pkey = key(policy)
            if pkey not in locations:
                locations[pkey] = len(pool_policies)
                pool_policies.append(policy)
            positions.append(locations[pkey])
        choices.append((fold, batch_specs, np.asarray(positions)))
    means, counts, total = pool_batch(
        archive, cache, cohort, pool_policies, scan, width, mpp, stride, 8
    )
    for fold, batch_specs, positions in choices:
        fit = partial(
            evaluate,
            cohort=fold.inner,
            alphas=alphas,
            draw_sets=fold.draw_sets,
            reference_auc=fold.reference_auc,
            reference_draws=fold.reference_draws,
            total=total[fold.train],
            small_tiles=small,
        )
        # The outer-assessment rows of the shared label-free pool never enter this evaluator.
        rows = fit_distinct(
            executor,
            fit,
            batch_specs,
            means[np.ix_(positions, fold.train)],
            counts[np.ix_(positions, fold.train)],
            fold.seen_features,
        )
        fold.history.extend(
            {**row, "batch": batch, "outer_fold": fold.number} for row in rows
        )


def control_pool(
    *, cohort, archive, cache, scan, settings, width, winners, seed, random_seeds
):
    policies = []
    for winner in winners:
        policies.extend(
            (
                winner,
                winner | {"gate": "or", "cancer_threshold": np.inf},
                winner | {"gate": "or", "epithelium_threshold": np.inf},
            )
        )
    stride, mpp = settings["stride"], settings["mpp"]
    groups = mask_groups([{"id": "tissue"}, {"id": "cm5"}, *policies], mpp)
    columns = (
        ["x", "y", "embedding", *SCORE_COLUMNS]
        if scan is None
        else ["x", "y", "embedding"]
    )

    def pool(item):
        index, slide = item
        table = pq.ParquetFile(cache / archive.files[slide]["name"]).read(
            columns=columns, use_threads=False
        )
        xy = coordinates(table, stride, slide)
        vectors = _matrix(table["embedding"].combine_chunks(), width)
        if scan is None:
            scores = np.column_stack(
                [table[c].combine_chunks().to_numpy() for c in SCORE_COLUMNS]
            )
        else:
            scores, issue = scan.align(slide, xy)
            if scores is None or issue:
                raise ValueError("Missing mask scores when pooling controls")
        full = vectors.mean(axis=0, dtype=np.float64)
        means, counts = pool_masks(xy, vectors, scores, mpp, full, groups)
        result = []
        for i in range(len(winners)):
            winner_count = int(counts[3 * i])
            vectors_i = [*means[3 * i : 3 * i + 3], full]
            for trial in range(random_seeds):
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, i, index, trial])
                )
                if 0 < winner_count < len(vectors):
                    selected = rng.choice(
                        len(vectors), size=winner_count, replace=False
                    )
                    vectors_i.append(
                        vectors[np.sort(selected)].mean(axis=0, dtype=np.float64)
                    )
                else:
                    vectors_i.append(full)
            result.append(vectors_i)
        return np.asarray(result, dtype=np.float32), counts.reshape(-1, 3), len(vectors)

    vectors = np.empty(
        (len(winners), 4 + random_seeds, len(cohort.slides), width), dtype=np.float32
    )
    selected = np.empty((len(winners), 3, len(cohort.slides)), dtype=np.int64)
    totals = np.empty(len(cohort.slides), dtype=np.int64)
    with ThreadPoolExecutor(max_workers=8) as executor:
        for index, (values, counts, total) in enumerate(
            executor.map(pool, enumerate(cohort.slides))
        ):
            vectors[:, :, index] = values
            selected[:, :, index] = counts
            totals[index] = total
    return vectors, selected, totals


def score_outer(task, *, cohort, alphas):
    name, matrix, outer, fixed_alpha = task
    if fixed_alpha is None:
        auc, _ = fold_predictions(matrix[outer.train], outer.inner, alphas)
        fixed_alpha = alphas[best_alpha(auc, alphas)]
    with threadpool_limits(limits=2, user_api="blas"):
        coef, bias = ridge_path(
            matrix[outer.train].astype(np.float64),
            cohort.target[outer.train],
            (fixed_alpha,),
        )
        pred = matrix[outer.assess] @ coef[:, 0] + bias[0]
    return name, fixed_alpha, pred


def assess(
    *,
    cohort,
    outer,
    roster,
    cm5,
    winners,
    controls,
    selected,
    totals,
    alphas,
    seed,
    repeats,
    executor,
):
    n_random = controls.shape[1] - 4
    names = [
        "nested_gp",
        "epithelium_only",
        "cancer_only",
        "full_tissue",
        *[f"random_{i + 1}" for i in range(n_random)],
    ]
    fold_rows, predictions = [], []
    boot = {name: [] for name in [*names, "cm5"]}
    for i, (fold, winner) in enumerate(zip(outer, winners, strict=True)):
        tasks = [
            (name, x, fold, winner["alpha"] if name == "nested_gp" else None)
            for name, x in zip(names, controls[i], strict=True)
        ] + [("cm5", cm5, fold, fold.reference_alpha)]
        target = cohort.target[fold.assess]
        labels = target >= 0
        records = np.array(
            [roster[cohort.slides[j]]["record_num"] for j in fold.assess]
        )
        draws = stratified_record_draws(
            labels, records, repeats, seed + 10000 + fold.number
        )
        for name, alpha, pred in executor.map(
            partial(score_outer, cohort=cohort, alphas=alphas), tasks
        ):
            if name in names[:3]:
                counts = selected[i, names.index(name), fold.assess]
            elif name.startswith("random_"):
                counts = selected[i, 0, fold.assess]
            elif name == "full_tissue":
                counts = totals[fold.assess]
            else:
                counts = np.full(len(target), -1)
            fold_rows.append(
                {
                    "outer_fold": fold.number,
                    "arm": name,
                    "alpha": alpha,
                    **validation_metrics(target, pred),
                    "empty": int(np.count_nonzero(counts == 0))
                    if name != "cm5"
                    else "",
                    "median_tiles": float(np.median(counts)) if name != "cm5" else "",
                }
            )
            boot[name].append(auc_draws(labels, pred, draws))
            for row, value, count in zip(fold.assess, pred, counts, strict=True):
                predictions.append(
                    {
                        "outer_fold": fold.number,
                        "arm": name,
                        "slide_id": cohort.slides[row],
                        "target": float(cohort.target[row]),
                        "predicted_index": float(value),
                        "selected_tiles": int(count) if name != "cm5" else "",
                    }
                )
    metrics = {
        name: {
            metric: float(
                np.mean([row[metric] for row in fold_rows if row["arm"] == name])
            )
            for metric in (
                "val_auroc",
                "val_index_mae",
                "val_balanced_accuracy",
                "val_recall_a",
                "val_recall_b",
            )
        }
        for name in boot
    }
    averaged_boot = {name: np.mean(samples, axis=0) for name, samples in boot.items()}
    random_names = names[-n_random:]
    metrics["random_mean"] = {
        metric: float(np.mean([metrics[name][metric] for name in random_names]))
        for metric in metrics["nested_gp"]
    }
    averaged_boot["random_mean"] = np.mean(
        [averaged_boot[name] for name in random_names], axis=0
    )
    comparisons = {
        name: {
            "delta_auroc": metrics["nested_gp"]["val_auroc"]
            - metrics[name]["val_auroc"],
            "paired_95pct": np.quantile(
                averaged_boot["nested_gp"] - samples, [0.025, 0.975]
            ).tolist(),
        }
        for name, samples in averaged_boot.items()
        if name != "nested_gp"
    }
    return fold_rows, predictions, metrics, comparisons


def run(config_path: Path, level: int, output: Path, scratch: Path) -> None:
    config = json.loads(config_path.read_text())
    spec = config["nested"]
    settings = config["levels"][str(level)]
    if output.exists():
        raise FileExistsError(output)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("A pinned roster is required")
    cohort = load_cohort(config, roster, spec["outer_folds"])
    if len(cohort.slides) != spec["training_slides"]:
        raise ValueError("Unexpected training slide count")
    alphas = tuple(float(alpha) for alpha in config["fit"]["alphas"])
    if spec["batches"] < 2 or spec["outer_folds"] < 3 or spec["random_repeats"] < 1:
        raise ValueError("Invalid nested search controls or fold budget")
    archive = Archive.open(settings["tissue"]["train"])
    if digest(archive.files) != settings["training_inventory_sha256"]:
        raise ValueError("Training tissue inventory differs from the lock")
    if any(
        slide in archive.files for slide, row in roster.items() if row["split"] == "val"
    ):
        raise ValueError("Validation slides appear in the training archive")
    cm5 = reference_features(settings["cm5_pool"], cohort)
    seed = spec["seed"]
    outer = make_outer_folds(cohort, cm5, roster, alphas, seed, spec["inner_bootstrap"])
    output.mkdir(mode=0o700, parents=True)
    width = config["embedding_width"]
    with (
        TemporaryDirectory(prefix="nested-gp-", dir=scratch) as staged,
        ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as executor,
    ):
        cache = Path(staged) / "bags"
        bytes_staged = stage_training(archive, cohort.slides, scratch, cache, 4)
        score_settings = settings["scores"]
        if score_settings["mode"] not in ("scan", "embedded"):
            raise ValueError("Unknown mask score mode")
        scan = (
            load_scores(
                score_settings, set(cohort.slides), level, settings["stride"], scratch
            )
            if score_settings["mode"] == "scan"
            else None
        )
        diagonals = slide_bounds(
            archive, cache, cohort, settings["stride"], settings["mpp"]
        )
        for fold in outer:
            fold.radius_um = float(diagonals[fold.train].max())
        for batch in range(1, spec["batches"] + 1):
            search_round(
                archive=archive,
                cache=cache,
                cohort=cohort,
                outer=outer,
                scan=scan,
                settings=settings,
                width=width,
                batch=batch,
                seed=seed,
                alphas=alphas,
                small=spec["small_tile_count"],
                executor=executor,
            )
            pending = output / "progress.partial.json"
            write_json(
                pending,
                {
                    "completed_batches": batch,
                    "trials": [row for fold in outer for row in fold.history],
                },
            )
            pending.replace(output / "progress.json")
            print(
                f"L{level}: all {len(outer)} inner searches completed round {batch}/{spec['batches']}",
                flush=True,
            )
        winners = [
            max(
                fold.history,
                key=lambda row: (row["objective"], row["paired_p025"], row["id"]),
            )
            for fold in outer
        ]
        write_rows(output / "frozen_winners.csv", winners)
        controls, selected, totals = control_pool(
            cohort=cohort,
            archive=archive,
            cache=cache,
            scan=scan,
            settings=settings,
            width=width,
            winners=winners,
            seed=seed,
            random_seeds=spec["random_repeats"],
        )
        fold_rows, predictions, metrics, comparisons = assess(
            cohort=cohort,
            outer=outer,
            roster=roster,
            cm5=cm5,
            winners=winners,
            controls=controls,
            selected=selected,
            totals=totals,
            alphas=alphas,
            seed=seed,
            repeats=spec["outer_bootstrap"],
            executor=executor,
        )
    write_rows(output / "outer_fold_metrics.csv", fold_rows)
    write_rows(output / "outer_predictions.csv", predictions)
    write_json(
        output / "outer_summary.json",
        {"mean_outer_fold_metrics": metrics, "paired_comparisons": comparisons},
    )
    write_json(
        output / "manifest.json",
        {
            "level": level,
            "config_sha256": file_digest(config_path),
            "training_slides": len(cohort.slides),
            "outer_folds": len(outer),
            "staged_training_bytes": bytes_staged,
            "inner_trial_count": sum(len(fold.history) for fold in outer),
            "distinct_inner_fits": sum(len(fold.seen_features) for fold in outer),
            "random_repeats": spec["random_repeats"],
            "radius_caps_um": [fold.radius_um for fold in outer],
            "artifacts": {
                file.name: file_digest(file) for file in sorted(output.iterdir())
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--level", type=int, required=True, choices=(1, 2))
    args = parser.parse_args()
    run(args.config, args.level, args.output, args.scratch)


if __name__ == "__main__":
    main()
