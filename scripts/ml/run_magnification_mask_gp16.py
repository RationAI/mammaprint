"""Run ten-policy GP batches with a staged cache and parallel ridge fits."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from preprocessing.slide_statistics import digest, file_digest, write_json
from scripts.ml.fit_magnification_mask_screen import write_rows
from scripts.ml.magnification_mask_gp import propose_batch
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, load_scores
from scripts.ml.run_magnification_mask_gp import (
    History,
    TrainingCohort,
    evaluate_batch,
    load_cohort,
    load_history,
    pool_batch,
    stage_training,
)


STAGING_WORKERS = 4
POOL_WORKERS = 8
FIT_WORKERS = 8
BLAS_THREADS = 2
BASELINE_BLAS_THREADS = 4


def fit_one(
    work: tuple[dict, np.ndarray, np.ndarray],
    *,
    tile_counts: np.ndarray,
    cohort: TrainingCohort,
    level: int,
    batch: int,
    alphas: tuple[float, ...],
    history: History,
) -> tuple[list[dict], list[dict]]:
    proposal, vectors, counts = work
    # BLAS controls are process-wide. Each subprocess sets its own limit.
    return evaluate_batch(
        [proposal],
        vectors[None],
        counts[None],
        tile_counts,
        cohort,
        level,
        batch,
        alphas,
        history,
        BLAS_THREADS,
    )


def fit_parallel(
    executor: ProcessPoolExecutor, inputs: tuple
) -> tuple[list[dict], list[dict]]:
    proposals, matrix, counts, tile_counts, cohort, level, batch, alphas, history = (
        inputs
    )
    worker = partial(
        fit_one,
        tile_counts=tile_counts,
        cohort=cohort,
        level=level,
        batch=batch,
        alphas=alphas,
        history=history,
    )
    by_policy = executor.map(worker, zip(proposals, matrix, counts, strict=True))
    rankings, metrics = [], []
    for ranking, fold_rows in by_policy:
        rankings.extend(ranking)
        metrics.extend(fold_rows)
    return rankings, metrics


def check_parity(serial: tuple, parallel: tuple) -> dict:
    serial_ranking, serial_folds = serial
    parallel_ranking, parallel_folds = parallel
    for reference, actual in zip(serial_ranking, parallel_ranking, strict=True):
        if (reference["id"], reference["alpha"]) != (actual["id"], actual["alpha"]):
            raise ValueError("The fit modes selected different policies or alphas")
    max_auroc_error, max_mae_error = 0.0, 0.0
    for reference, actual in zip(serial_folds, parallel_folds, strict=True):
        fields = ("level", "batch", "policy", "fold", "alpha")
        if any(reference[field] != actual[field] for field in fields):
            raise ValueError("The fit modes produced different fold rows")
        max_auroc_error = max(
            max_auroc_error, abs(reference["auroc"] - actual["auroc"])
        )
        max_mae_error = max(
            max_mae_error, abs(reference["index_mae"] - actual["index_mae"])
        )
    if max_auroc_error > 1e-12 or max_mae_error > 1e-10:
        raise ValueError(
            f"Parallel fit parity failed: AUROC error {max_auroc_error}, MAE error {max_mae_error}"
        )
    return {"max_auroc_error": max_auroc_error, "max_mae_error": max_mae_error}


def run(config_path: Path, level: int, output: Path, scratch: Path) -> None:
    started = perf_counter()
    config = json.loads(config_path.read_text())
    settings = config["levels"][str(level)]
    gp = config["gp"]
    domain = gp["level_domains"][str(level)]
    if gp["batches"] != 2 or (domain["gp_per_batch"], domain["sobol_per_batch"]) != (
        8,
        2,
    ):
        raise ValueError("Expected two batches of eight GP and two Sobol proposals")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("A pinned reference roster is required")
    alphas = tuple(float(alpha) for alpha in config["fit"]["alphas"])
    folds_count = config["fit"]["cv_folds"]
    cohort = load_cohort(config, roster, folds_count)
    history = load_history(
        gp["training_history"], roster, level, alphas, folds_count, domain
    )
    archive = Archive.open(settings["tissue"]["train"])
    inventory_sha = digest(archive.files)
    inventory_bytes = sum(entry["bytes"] or 0 for entry in archive.files.values())
    if (inventory_sha, inventory_bytes) != (
        settings["training_inventory_sha256"],
        settings["training_inventory_bytes"],
    ):
        raise ValueError("Training tissue inventory differs from the lock")
    if any(
        slide in archive.files for slide, row in roster.items() if row["split"] == "val"
    ):
        raise ValueError("Validation slides appear in the training tissue inventory")
    scores = settings["scores"]
    if scores["mode"] not in ("embedded", "scan"):
        raise ValueError("Unknown mask score mode")

    timing = {"input_checks_seconds": perf_counter() - started, "batches": []}
    ranking, folds, batch_plans = [], [], []
    old_domain = domain | {"gp_per_batch": 6}
    old_batch = propose_batch(
        history.observations, old_domain, seed=gp["seed"], batch=1
    )
    old_ids = [policy["id"] for policy in old_batch]
    print(
        f"L{level}: staging one training copy with {STAGING_WORKERS} workers",
        flush=True,
    )
    with (
        TemporaryDirectory(prefix="gp16-training-", dir=scratch) as staged,
        ProcessPoolExecutor(
            max_workers=FIT_WORKERS, mp_context=get_context("spawn")
        ) as executor,
    ):
        cache = Path(staged) / "bags"
        tick = perf_counter()
        staged_bytes = stage_training(
            archive, cohort.slides, scratch, cache, STAGING_WORKERS
        )
        timing["stage_seconds"] = perf_counter() - tick
        tick = perf_counter()
        scan = (
            load_scores(
                scores, set(cohort.slides), level, int(settings["stride"]), scratch
            )
            if scores["mode"] == "scan"
            else None
        )
        timing["load_scores_seconds"] = perf_counter() - tick
        for batch in (1, 2):
            tick = perf_counter()
            observations = history.observations + ranking
            proposals = propose_batch(
                observations, domain, seed=gp["seed"], batch=batch
            )
            ids = {policy["id"] for policy in proposals}
            if (
                len(proposals) != 10
                or len(ids) != 10
                or not ids.isdisjoint(policy["id"] for policy in observations)
                or sum(policy["proposal"] == "gp" for policy in proposals) != 8
                or sum(policy["proposal"] == "sobol" for policy in proposals) != 2
            ):
                raise ValueError("Wrong batch size, proposal mix, or repeated policy")
            phase = {"batch": batch, "propose_seconds": perf_counter() - tick}
            batch_plans.append({"batch": batch, "proposals": proposals})
            print(
                f"L{level}: pooling batch {batch} ({len(proposals)} policies)",
                flush=True,
            )
            tick = perf_counter()
            matrix, counts, tile_counts = pool_batch(
                archive,
                cache,
                cohort,
                proposals,
                scan,
                int(config["embedding_width"]),
                float(settings["mpp"]),
                int(settings["stride"]),
                POOL_WORKERS,
            )
            phase["pool_seconds"] = perf_counter() - tick
            inputs = (
                proposals,
                matrix,
                counts,
                tile_counts,
                cohort,
                level,
                batch,
                alphas,
                history,
            )
            if batch == 1:
                print(f"L{level}: benchmarking the serial 4-thread fit", flush=True)
                tick = perf_counter()
                serial = evaluate_batch(*inputs, BASELINE_BLAS_THREADS)
                phase["serial_fit_seconds"] = perf_counter() - tick
            print(
                f"L{level}: fitting batch {batch} with up to {FIT_WORKERS} processes",
                flush=True,
            )
            tick = perf_counter()
            parallel = fit_parallel(executor, inputs)
            phase["parallel_fit_seconds"] = perf_counter() - tick
            if batch == 1:
                phase.update(check_parity(serial, parallel))
                phase["fit_speedup"] = (
                    phase["serial_fit_seconds"] / phase["parallel_fit_seconds"]
                )
                phase["overlap_with_4core_batch_one"] = sorted(
                    ids.intersection(old_ids)
                )
            timing["batches"].append(phase)
            ranking.extend(parallel[0])
            folds.extend(parallel[1])
            print(f"L{level}: timing {json.dumps(phase)}", flush=True)

    timing["elapsed_before_write_seconds"] = perf_counter() - started
    timing["serial_benchmark_extra_seconds"] = timing["batches"][0][
        "serial_fit_seconds"
    ]
    timing["search_seconds_excluding_serial_benchmark"] = (
        timing["elapsed_before_write_seconds"]
        - timing["serial_benchmark_extra_seconds"]
    )
    ranking.sort(key=lambda row: (-row["objective"], row["id"]))
    best = ranking[0]
    with TemporaryDirectory(prefix=".gp16-results-", dir=output.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir(mode=0o700)
        write_rows(result / "ranking.csv", ranking)
        write_rows(result / "training_cv.csv", folds)
        write_rows(result / "warm_start.csv", history.observations)
        write_json(result / "batches.json", batch_plans)
        write_json(result / "benchmark.json", timing)
        (result / "report.md").write_text(
            f"# L{level} 16-core GP screen\n\n"
            f"Best new policy `{best['id']}` scored {best['train_cv_auroc']:.5f} AUROC on fixed training folds "
            f"({best['objective']:+.5f} versus CM5).\n\n"
            f"Same-input batch-one fit speedup was {timing['batches'][0]['fit_speedup']:.2f}x. "
            "The comparison includes parallel process startup. See `benchmark.json` for phase timings.\n",
            encoding="utf-8",
        )
        write_json(
            result / "manifest.json",
            {
                "level": level,
                "config_sha256": file_digest(config_path),
                "reference_roster": config["reference_roster"],
                "training_slides": len(cohort.slides),
                "training_inventory_sha256": inventory_sha,
                "staged_training_bytes": staged_bytes,
                "training_tissue_uri": archive.uri,
                "scored_scan_files_sha256": scan.checksums if scan else {},
                "warm_start_policies": len(history.observations),
                "new_policies": len(ranking),
                "cv_candidate_fits": len(folds),
                "cm5_fold_aurocs": history.cm5_fold_aurocs.tolist(),
                "fit_workers": FIT_WORKERS,
                "blas_threads": BLAS_THREADS,
                "artifacts": {
                    file.name: file_digest(file) for file in sorted(result.iterdir())
                },
            },
        )
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--level", required=True, type=int, choices=(1, 2))
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.level, args.output, args.scratch)


if __name__ == "__main__":
    main()
