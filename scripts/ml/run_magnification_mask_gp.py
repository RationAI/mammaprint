"""Run two adaptive mask-search batches on a single locked training level."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    digest,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    write_rows,
)
from scripts.ml.magnification_mask_gp import propose_batch
from scripts.ml.magnification_mask_policies import load_reference_roster, policies
from scripts.ml.pool_magnification_masks import (
    SCORE_COLUMNS,
    Archive,
    ScoreTable,
    coordinates,
    load_scores,
    mask_groups,
    pool_masks,
)


POLICY_ID = re.compile(r"(and|or)_e(\d\.\d{2})_c(\d\.\d{2})_r(\d+\.\d{2})um")
HISTORY_COLUMNS = {"level", "policy", "fold", "alpha", "auroc", "index_mae"}


def parse_policy(policy_id: str) -> dict:
    match = POLICY_ID.fullmatch(policy_id)
    if match is None:
        raise ValueError(f"Invalid mask policy ID: {policy_id}")
    gate, epithelium, cancer, radius = match.groups()
    result = policies(
        [
            {
                "gate": gate,
                "threshold_pairs": [[float(epithelium), float(cancer)]],
                "radii_um": [float(radius)],
            }
        ]
    )[-1]
    if result["id"] != policy_id:
        raise ValueError(f"Noncanonical mask policy ID: {policy_id}")
    return result


def best_alpha(aurocs: np.ndarray, alphas: tuple[float, ...]) -> int:
    scores = aurocs.mean(axis=0)
    return max(range(len(alphas)), key=lambda column: (scores[column], alphas[column]))


@dataclass(frozen=True)
class History:
    observations: list[dict]
    cm5_fold_aurocs: np.ndarray
    cm5_alpha: float


def load_history(
    sources: list[dict],
    roster: dict,
    level: int,
    alphas: tuple[float, ...],
    folds_count: int,
    domain: dict,
) -> History:
    expected_cells = {
        (fold, alpha) for fold in range(1, folds_count + 1) for alpha in alphas
    }
    trials = {}
    for source in sources:
        prior_roster = load_reference_roster(
            {
                "reference_roster": {
                    "path": source["roster_path"],
                    "sha256": source["roster_sha256"],
                }
            }
        )
        if prior_roster != roster:
            raise ValueError(
                "Warm-start folds or roster differ from the locked reference"
            )
        payload = Path(source["cv_path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != source["cv_sha256"]:
            raise ValueError("Warm-start training CV checksum mismatch")
        rows = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
        if not rows.fieldnames or set(rows.fieldnames) != HISTORY_COLUMNS:
            raise ValueError("Warm-start history has unexpected columns")
        grouped = defaultdict(dict)
        for row in rows:
            if row["level"] != str(level):
                continue
            cell = (int(row["fold"]), float(row["alpha"]))
            score = (float(row["auroc"]), float(row["index_mae"]))
            entries = grouped[row["policy"]]
            if (
                cell not in expected_cells
                or cell in entries
                or not 0 <= score[0] <= 1
                or not math.isfinite(score[1])
                or score[1] < 0
            ):
                raise ValueError(f"Invalid warm-start metric for {row['policy']}")
            entries[cell] = score
        if "cm5" not in grouped:
            raise ValueError(f"Warm-start history lacks the L{level} CM5 baseline")
        for policy_id, cells in grouped.items():
            if cells.keys() != expected_cells:
                raise ValueError(
                    f"Warm-start policy {policy_id} lacks a complete fold and alpha matrix"
                )
            trial = np.array(
                [
                    [cells[fold, alpha] for alpha in alphas]
                    for fold in range(1, folds_count + 1)
                ]
            )
            if policy_id in trials and not np.allclose(
                trials[policy_id], trial, rtol=0, atol=1e-12
            ):
                raise ValueError(
                    f"Repeated warm-start policy {policy_id} has inconsistent scores"
                )
            trials.setdefault(policy_id, trial)
    if "cm5" not in trials:
        raise ValueError("At least one archived CM5 matrix is required")
    cm5 = trials["cm5"][:, :, 0]
    cm5_column = best_alpha(cm5, alphas)
    cm5_folds = cm5[:, cm5_column]
    observations = []
    for policy_id, trial in sorted(trials.items()):
        if policy_id in ("cm5", "tissue"):
            continue
        policy = parse_policy(policy_id)
        if (
            policy["gate"] not in domain["gates"]
            or policy["radius_um"] not in domain["radii_um"]
        ):
            continue
        column = best_alpha(trial[:, :, 0], alphas)
        fold_aurocs = trial[:, column, 0]
        observations.append(
            policy
            | {
                "alpha": alphas[column],
                "objective": float((fold_aurocs - cm5_folds).mean()),
                "train_cv_auroc": float(fold_aurocs.mean()),
                "train_cv_index_mae": float(trial[:, column, 1].mean()),
            }
        )
    if not observations:
        raise ValueError("No warm-start mask trials match the enabled gates and radii")
    return History(observations, cm5_folds, alphas[cm5_column])


@dataclass(frozen=True)
class TrainingCohort:
    slides: tuple[str, ...]
    target: np.ndarray
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    records: int


def load_cohort(config: dict, roster: dict, folds_count: int) -> TrainingCohort:
    mapping = Path(config["mapping_path"])
    if file_digest(mapping) != config["mapping_sha256"]:
        raise ValueError("Canonical mapping checksum mismatch")
    membership = load_membership(mapping, labels="dev")
    slides = tuple(
        sorted(slide for slide, row in roster.items() if row["split"] == "train")
    )
    for slide, row in roster.items():
        entry = membership.get(slide)
        if entry is None or (entry.split, entry.record_num) != (
            row["split"],
            row["record_num"],
        ):
            raise ValueError(
                "Locked roster membership differs from the canonical mapping"
            )
    target = np.array([membership[slide].target for slide in slides], dtype=np.float64)
    if not np.isfinite(target).all():
        raise ValueError("Every locked training slide needs a finite MammaPrint index")
    fold_ids = np.array([roster[slide]["fold"] for slide in slides])
    return TrainingCohort(
        slides,
        target,
        reference_training_folds(target, fold_ids, folds_count),
        len({roster[slide]["record_num"] for slide in slides}),
    )


def stage_training(
    archive: Archive, slides: tuple[str, ...], scratch: Path, cache: Path, workers: int
) -> int:
    cache.mkdir(mode=0o700)
    missing = set(slides) - archive.files.keys()
    if missing:
        raise ValueError(f"Training archive omits {len(missing)} locked slides")
    entries = [archive.files[slide] for slide in slides]
    if any(
        not entry["bytes"] or Path(entry["name"]).name != entry["name"]
        for entry in entries
    ):
        raise ValueError("Training archive bag names or reported sizes are invalid")
    total = sum(entry["bytes"] for entry in entries)
    if shutil.disk_usage(scratch).free < total + (1 << 30):
        raise OSError(
            f"Training staging needs {total} bytes plus 1 GiB of scratch headroom"
        )

    def stage(entry: dict) -> int:
        path = cache / entry["name"]
        with _staged_file(
            archive.uri, archive.directory, entry["name"], entry["bytes"], scratch
        ) as source:
            if archive.directory is None:
                source.replace(path)
            else:
                shutil.copyfile(source, path)
        if path.stat().st_size != entry["bytes"]:
            raise OSError(
                f"Cached embedding bag differs from the training inventory: {entry['name']}"
            )
        return path.stat().st_size

    with ThreadPoolExecutor(max_workers=workers) as pool:
        staged = 0
        for number, size in enumerate(pool.map(stage, entries), start=1):
            staged += size
            if number % 100 == 0 or number == len(entries):
                print(
                    f"Staged {number}/{len(entries)} training bags ({staged} bytes)",
                    flush=True,
                )
    return staged


def pool_batch(
    archive: Archive,
    cache: Path,
    cohort: TrainingCohort,
    proposals: list[dict],
    scan: ScoreTable | None,
    width: int,
    mpp: float,
    stride: int,
    workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups = mask_groups([{"id": "tissue"}, {"id": "cm5"}, *proposals], mpp)
    columns = (
        ["x", "y", "embedding", *SCORE_COLUMNS]
        if scan is None
        else ["x", "y", "embedding"]
    )

    def pool_slide(slide: str):
        source = cache / archive.files[slide]["name"]
        table = pq.ParquetFile(source).read(columns=columns, use_threads=False)
        if not len(table):
            raise ValueError(f"Empty training bag: {slide}")
        xy = coordinates(table, stride, slide)
        if scan is None:
            scores = np.column_stack(
                [table[column].combine_chunks().to_numpy() for column in SCORE_COLUMNS]
            )
        else:
            scores, issue = scan.align(slide, xy)
            if issue or scores is None:
                raise ValueError(
                    f"Missing mask scores for locked training slide {slide}: {issue}"
                )
        if (
            not np.isfinite(scores).all()
            or ((scores < -1e-8) | (scores > 1 + 1e-8)).any()
        ):
            raise ValueError(f"Invalid mask scores for {slide}")
        vectors = _matrix(table["embedding"].combine_chunks(), width)
        mean = vectors.mean(axis=0, dtype=np.float64)
        pooled, counts = pool_masks(xy, vectors, scores, mpp, mean, groups)
        return pooled.astype(np.float32), counts, len(vectors)

    shape = (len(proposals), len(cohort.slides))
    pooled = np.empty((*shape, width), dtype=np.float32)
    counts = np.empty(shape, dtype=np.int64)
    tile_counts = np.empty(len(cohort.slides), dtype=np.int64)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, (vectors, selected, total) in enumerate(
            pool.map(pool_slide, cohort.slides)
        ):
            pooled[:, row] = vectors
            counts[:, row] = selected
            tile_counts[row] = total
            number = row + 1
            if number % 100 == 0 or number == len(cohort.slides):
                print(
                    f"Pooled {number}/{len(cohort.slides)} locked training slides",
                    flush=True,
                )
    return pooled, counts, tile_counts


def evaluate_batch(
    proposals: list[dict],
    matrix: np.ndarray,
    counts: np.ndarray,
    tile_counts: np.ndarray,
    cohort: TrainingCohort,
    level: int,
    batch: int,
    alphas: tuple[float, ...],
    history: History,
    workers: int,
) -> tuple[list[dict], list[dict]]:
    labels = cohort.target >= 0
    ranking = []
    fold_metrics = []
    with threadpool_limits(limits=workers, user_api="blas"):
        for proposal, vectors, selected in zip(proposals, matrix, counts, strict=True):
            x = vectors.astype(np.float64)
            auc = np.empty((len(cohort.folds), len(alphas)))
            mae = np.empty_like(auc)
            for fold, (fit, assess) in enumerate(cohort.folds):
                coefficients, intercept = ridge_path(x[fit], cohort.target[fit], alphas)
                predicted = x[assess] @ coefficients + intercept
                for column, scores in enumerate(predicted.T):
                    auc[fold, column] = roc_auc_score(labels[assess], scores)
                    mae[fold, column] = np.abs(scores - cohort.target[assess]).mean()
                    fold_metrics.append(
                        {
                            "level": level,
                            "batch": batch,
                            "policy": proposal["id"],
                            "fold": fold + 1,
                            "alpha": alphas[column],
                            "auroc": auc[fold, column],
                            "index_mae": mae[fold, column],
                        }
                    )
            column = best_alpha(auc, alphas)
            delta = auc[:, column] - history.cm5_fold_aurocs
            ranking.append(
                proposal
                | {
                    "batch": batch,
                    "alpha": alphas[column],
                    "objective": float(delta.mean()),
                    "train_cv_auroc": float(auc[:, column].mean()),
                    "train_cv_index_mae": float(mae[:, column].mean()),
                    "cm5_folds_won": int(np.count_nonzero(delta > 0)),
                    "empty_training_slides": int(np.count_nonzero(selected == 0)),
                    "median_training_retention": float(
                        np.median(selected / tile_counts)
                    ),
                }
            )
            print(
                f"Batch {batch}: {proposal['id']} training CV ΔAUROC {delta.mean():+.5f}",
                flush=True,
            )
    return ranking, fold_metrics


def run(
    config_path: Path, level: int, output: Path, scratch: Path, workers: int
) -> None:
    config = json.loads(config_path.read_text())
    settings = config["levels"][str(level)]
    gp = config["gp"]
    domain = gp["level_domains"][str(level)]
    batch_count = gp["batches"]
    folds_count = config["fit"]["cv_folds"]
    alphas = tuple(float(alpha) for alpha in config["fit"]["alphas"])
    width, mpp, stride = (
        int(config["embedding_width"]),
        float(settings["mpp"]),
        int(settings["stride"]),
    )
    if (
        not alphas
        or any(not math.isfinite(alpha) or alpha <= 0 for alpha in alphas)
        or tuple(sorted(set(alphas))) != alphas
        or not math.isfinite(mpp)
        or min(width, mpp, stride, workers) <= 0
        or batch_count != 2
        or folds_count < 2
    ):
        raise ValueError("Invalid dimensions, batch count, folds or ridge penalties")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError(
            "A pinned reference roster is required for warm-start comparison"
        )
    cohort = load_cohort(config, roster, folds_count)
    history = load_history(
        gp["training_history"], roster, level, alphas, folds_count, domain
    )
    archive = Archive.open(settings["tissue"]["train"])
    inventory_sha = digest(archive.files)
    inventory_bytes = sum(entry["bytes"] or 0 for entry in archive.files.values())
    if (
        inventory_sha != settings["training_inventory_sha256"]
        or inventory_bytes != settings["training_inventory_bytes"]
    ):
        raise ValueError(
            "Training tissue inventory differs from the archived inventory lock"
        )
    if set(archive.files) & {
        slide for slide, row in roster.items() if row["split"] == "val"
    }:
        raise ValueError("Validation slides appear in the training tissue inventory")
    scores, mode = settings["scores"], settings["scores"]["mode"]
    if mode not in ("embedded", "scan"):
        raise ValueError("Unknown mask score mode")

    ranking, folds = [], []
    batch_plans = []
    print(
        f"L{level}: loaded {len(history.observations)} unique warm-start policies; staging training only",
        flush=True,
    )
    with TemporaryDirectory(prefix="gp-training-", dir=scratch) as staged:
        cache = Path(staged) / "bags"
        staged_bytes = stage_training(archive, cohort.slides, scratch, cache, workers)
        scan = (
            load_scores(scores, set(cohort.slides), level, stride, scratch)
            if mode == "scan"
            else None
        )
        for batch in range(1, batch_count + 1):
            proposals = propose_batch(
                history.observations + ranking, domain, seed=gp["seed"], batch=batch
            )
            seen = {row["id"] for row in history.observations + ranking}
            if (
                len(proposals) != domain["gp_per_batch"] + domain["sobol_per_batch"]
                or len({row["id"] for row in proposals}) != len(proposals)
                or any(row["id"] in seen for row in proposals)
                or sum(row["proposal"] == "gp" for row in proposals)
                != domain["gp_per_batch"]
                or sum(row["proposal"] == "sobol" for row in proposals)
                != domain["sobol_per_batch"]
            ):
                raise ValueError(
                    "Proposal batch violates its required mix or repeats a measured policy"
                )
            batch_plans.append({"batch": batch, "proposals": proposals})
            print(
                f"L{level}: batch {batch} proposals {json.dumps(proposals)}", flush=True
            )
            matrix, counts, total = pool_batch(
                archive, cache, cohort, proposals, scan, width, mpp, stride, workers
            )
            rows, fold_metrics = evaluate_batch(
                proposals,
                matrix,
                counts,
                total,
                cohort,
                level,
                batch,
                alphas,
                history,
                workers,
            )
            ranking.extend(rows)
            folds.extend(fold_metrics)

    ranking.sort(key=lambda row: (-row["objective"], row["id"]))
    best_old = max(history.observations, key=lambda row: (row["objective"], row["id"]))
    best_new = ranking[0]
    with TemporaryDirectory(prefix=".gp-results-", dir=output.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir(mode=0o700)
        write_rows(result / "ranking.csv", ranking)
        write_rows(result / "training_cv.csv", folds)
        write_rows(result / "warm_start.csv", history.observations)
        write_json(result / "batches.json", batch_plans)
        (result / "report.md").write_text(
            f"# L{level} GP mask search\n\n"
            f"Evaluated {len(ranking)} new policies on {len(cohort.slides):,} locked training slides.\n\n"
            f"Archived CM5 mean CV AUROC is {history.cm5_fold_aurocs.mean():.5f}.\n\n"
            f"Best warm-start policy `{best_old['id']}` has mean CV AUROC {best_old['train_cv_auroc']:.5f}.\n\n"
            f"Best new policy `{best_new['id']}` has mean CV AUROC {best_new['train_cv_auroc']:.5f} "
            f"and paired ΔAUROC {best_new['objective']:+.5f} versus CM5.\n\n"
            "The archived validation and test cohorts are outside this run.\n",
            encoding="utf-8",
        )
        artifacts = {file.name: file_digest(file) for file in sorted(result.iterdir())}
        write_json(
            result / "manifest.json",
            {
                "schema_version": 1,
                "level": level,
                "config_sha256": file_digest(config_path),
                "reference_roster": config["reference_roster"],
                "mapping_sha256": config["mapping_sha256"],
                "training_tissue_uri": archive.uri,
                "training_inventory_sha256": inventory_sha,
                "training_inventory_bytes": inventory_bytes,
                "staged_training_bytes": staged_bytes,
                "training_slides": len(cohort.slides),
                "training_records": cohort.records,
                "scored_scan_files_sha256": scan.checksums if scan else {},
                "history": gp["training_history"],
                "warm_start_policies": len(history.observations),
                "cm5_alpha": history.cm5_alpha,
                "cm5_fold_aurocs": history.cm5_fold_aurocs.tolist(),
                "batches": batch_count,
                "new_policies": len(ranking),
                "cv_candidate_fits": len(folds),
                "artifacts": artifacts,
            },
        )
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--level", required=True, type=int, choices=(1, 2))
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int)
    args = parser.parse_args()
    run(args.config, args.level, args.output, args.scratch, args.workers)


if __name__ == "__main__":
    main()
