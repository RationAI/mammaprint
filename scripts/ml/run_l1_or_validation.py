"""Validate the single locked L1 OR policy after reproducing its training CV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import file_digest, load_membership
from scripts.ml.fit_magnification_mask_screen import (
    reference_training_folds,
    stratified_record_draws,
    validation_metrics,
    write_rows,
)
from scripts.ml.fit_magnification_mask_screen import (
    validation_bootstrap as validation_bootstrap,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_l1_or_validation import PooledSplit, pool_split


POLICY = {
    "id": "or_e0.75_c0.88_r0.00um",
    "gate": "or",
    "epithelium_threshold": 0.75,
    "cancer_threshold": 0.88,
    "radius_um": 0.0,
}
FIT = {
    "alpha": 100.0,
    "cv_folds": 5,
    "bootstrap_replicates": 5000,
    "bootstrap_seed": 42,
}
BASELINES = {"l1_cm5": "1", "l2_cm5": "2"}
ALPHA = FIT["alpha"]
TOL = 1e-10
METRICS = ("auroc", "index_mae", "balanced_accuracy", "recall_a", "recall_b")


@dataclass(frozen=True)
class Cohort:
    slides: tuple[str, ...]
    records: np.ndarray
    target: np.ndarray


def load_cohorts(config: dict, roster: dict) -> dict[str, Cohort]:
    mapping = Path(config["mapping_path"])
    if file_digest(mapping) != config["mapping_sha256"]:
        raise ValueError("Canonical mapping checksum mismatch")
    membership = load_membership(mapping, labels="dev")
    for slide, row in roster.items():
        entry = membership.get(slide)
        if entry is None or (entry.split, entry.record_num) != (
            row["split"],
            row["record_num"],
        ):
            raise ValueError(
                "Locked roster membership differs from the canonical mapping"
            )
    result = {}
    for split in ("train", "val"):
        slides = tuple(
            sorted(slide for slide, row in roster.items() if row["split"] == split)
        )
        target = np.array(
            [membership[slide].target for slide in slides], dtype=np.float64
        )
        if not np.isfinite(target).all() or len(set(target >= 0)) != 2:
            raise ValueError(
                f"Locked {split} cohort requires finite indices from both classes"
            )
        result[split] = Cohort(
            slides, np.array([roster[slide]["record_num"] for slide in slides]), target
        )
    return result


def locked_rows(spec: dict, required: set[str]) -> list[dict[str, str]]:
    path = Path(spec["path"])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"Checksum mismatch for {path.name}")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    if len(set(fields)) != len(fields) or not required <= set(fields):
        raise ValueError(f"Missing or duplicate CSV columns in {path.name}")
    return list(reader)


def archive_cv(spec: dict) -> dict[int, tuple[float, float]]:
    rows = locked_rows(spec, {"level", "policy", "fold", "alpha", "auroc", "index_mae"})
    values = {}
    for row in rows:
        if (
            row["level"] != "1"
            or row["policy"] != POLICY["id"]
            or float(row["alpha"]) != ALPHA
        ):
            continue
        fold = int(row["fold"])
        auc, mae = float(row["auroc"]), float(row["index_mae"])
        if fold in values or not 0 <= auc <= 1 or not np.isfinite(mae) or mae < 0:
            raise ValueError("Invalid or duplicated archived GP fold score")
        values[fold] = (auc, mae)
    if set(values) != set(range(1, FIT["cv_folds"] + 1)):
        raise ValueError(
            "GP archive does not contain all five locked policy folds at alpha 100"
        )
    return values


def verify_pool(pool: PooledSplit, cohort: Cohort, width: int) -> None:
    n = len(cohort.slides)
    if (
        pool.slides != cohort.slides
        or pool.features.shape != (n, width)
        or pool.features.dtype != np.float32
        or not np.isfinite(pool.features).all()
        or pool.selected_counts.shape != (n,)
        or pool.tissue_counts.shape != (n,)
        or not np.issubdtype(pool.selected_counts.dtype, np.integer)
        or not np.issubdtype(pool.tissue_counts.dtype, np.integer)
        or (pool.selected_counts < 0).any()
        or (pool.tissue_counts <= 0).any()
        or (pool.selected_counts > pool.tissue_counts).any()
    ):
        raise ValueError("Pooled features or tile counts differ from the locked cohort")


def reproduce_cv(
    cohort: Cohort,
    x: np.ndarray,
    fold_ids: np.ndarray,
    archive: dict[int, tuple[float, float]],
) -> list[dict]:
    folds = reference_training_folds(cohort.target, fold_ids, FIT["cv_folds"])
    rows = []
    for fold, (fit, assess) in enumerate(folds, start=1):
        coefficients, intercept = ridge_path(x[fit], cohort.target[fit], (ALPHA,))
        prediction = x[assess] @ coefficients[:, 0] + intercept[0]
        target = cohort.target[assess]
        auc = float(roc_auc_score(target >= 0, prediction))
        mae = float(np.abs(prediction - target).mean())
        archived_auc, archived_mae = archive[fold]
        auc_error, mae_error = abs(auc - archived_auc), abs(mae - archived_mae)
        if max(auc_error, mae_error) > TOL:
            raise ValueError(
                f"GP CV parity failed at fold {fold}: AUROC error {auc_error:.3g}, MAE error {mae_error:.3g}"
            )
        rows.append(
            {
                "fold": fold,
                "alpha": ALPHA,
                "fit_slides": len(fit),
                "assess_slides": len(assess),
                "auroc": auc,
                "index_mae": mae,
                "archived_auroc": archived_auc,
                "archived_index_mae": archived_mae,
                "auroc_abs_error": auc_error,
                "index_mae_abs_error": mae_error,
            }
        )
    return rows


def archived_baselines(specs: dict, cohort: Cohort) -> dict[str, np.ndarray]:
    pred = locked_rows(
        specs["predictions"],
        {"level", "policy", "slide_id", "record_num", "target", "predicted_index"},
    )
    ranked = locked_rows(
        specs["ranking"], {"level", "policy", "alpha", *(f"val_{m}" for m in METRICS)}
    )
    expected_slides = set(cohort.slides)
    baselines = {}
    for name, level in BASELINES.items():
        rank = [
            row for row in ranked if (row["level"], row["policy"]) == (level, "cm5")
        ]
        if len(rank) != 1 or float(rank[0]["alpha"]) != ALPHA:
            raise ValueError(f"Archived {name} has no unique alpha-100 ridge ranking")
        rows = [row for row in pred if (row["level"], row["policy"]) == (level, "cm5")]
        by_slide = {row["slide_id"]: row for row in rows}
        if len(rows) != len(by_slide) or set(by_slide) != expected_slides:
            raise ValueError(
                f"Archived {name} does not cover the exact validation roster once"
            )
        ordered = [by_slide[slide] for slide in cohort.slides]
        records = [row["record_num"] for row in ordered]
        target = [float(row["target"]) for row in ordered]
        scores = np.array(
            [float(row["predicted_index"]) for row in ordered], dtype=np.float64
        )
        if (
            not np.array_equal(cohort.records, records)
            or not np.array_equal(cohort.target, target)
            or not np.isfinite(scores).all()
        ):
            raise ValueError(
                f"Archived {name} has mismatched records, indices, or predictions"
            )
        for metric, actual in validation_metrics(cohort.target, scores).items():
            if not np.isclose(float(rank[0][metric]), actual, rtol=0, atol=TOL):
                raise ValueError(
                    f"Archived {name} disagrees with its ranking for {metric}"
                )
        baselines[name] = scores
    return baselines


def compare_validation(
    cohort: Cohort, candidate: np.ndarray, baselines: dict[str, np.ndarray]
) -> tuple[list[dict], list[dict]]:
    labels = cohort.target >= 0
    draws = stratified_record_draws(
        labels, cohort.records, FIT["bootstrap_replicates"], FIT["bootstrap_seed"]
    )
    weights = np.array([np.bincount(draw, minlength=len(labels)) for draw in draws])
    correct = (candidate >= 0) == labels
    candidate_metrics = validation_metrics(cohort.target, candidate)
    candidate_bootstrap = validation_bootstrap(cohort.target, candidate, weights, draws)
    scores = [{"model": POLICY["id"], **candidate_metrics}]
    comparisons = []
    for name, baseline in baselines.items():
        base_metrics = validation_metrics(cohort.target, baseline)
        base_bootstrap = validation_bootstrap(cohort.target, baseline, weights, draws)
        scores.append({"model": name, **base_metrics})
        base_correct = (baseline >= 0) == labels
        row = {
            "baseline": name,
            "errors_fixed": int(np.count_nonzero(correct & ~base_correct)),
            "errors_added": int(np.count_nonzero(~correct & base_correct)),
        }
        for metric in METRICS:
            diff = candidate_bootstrap[metric] - base_bootstrap[metric]
            low, high = map(float, np.quantile(diff, [0.025, 0.975]))
            row[f"delta_{metric}"] = (
                candidate_metrics[f"val_{metric}"] - base_metrics[f"val_{metric}"]
            )
            row[f"delta_{metric}_low"] = low
            row[f"delta_{metric}_high"] = high
        comparisons.append(row)
    return scores, comparisons


def coverage_rows(
    cohorts: dict[str, Cohort], pools: dict[str, PooledSplit]
) -> list[dict]:
    rows = []
    for split, pool in pools.items():
        labels = cohorts[split].target >= 0
        for label in ("all", "A", "B"):
            include = (
                np.ones_like(labels) if label == "all" else labels == (label == "A")
            )
            selected = pool.selected_counts[include]
            tissue = pool.tissue_counts[include]
            rows.append(
                {
                    "split": split,
                    "class": label,
                    "slides": len(selected),
                    "fallback_slides": int(np.count_nonzero(selected == 0)),
                    "selected_tiles_total": int(selected.sum()),
                    "tissue_tiles_total": int(tissue.sum()),
                    "median_selected_tiles": float(np.median(selected)),
                    "median_tissue_retention": float(np.median(selected / tissue)),
                }
            )
    return rows


def write_report(
    path: Path,
    cv: list[dict],
    metrics: list[dict],
    comparisons: list[dict],
    coverage: list[dict],
) -> None:
    lines = [
        "# Locked L1 OR retrospective validation",
        "",
        "The fixed policy retains tiles with epithelial overlap >0.75 or cancer overlap >0.88 at zero radius. "
        "The alpha-100 ridge fit reproduces the selected policy's five archived training folds before refitting on all locked training slides.",
        "",
        f"Mean training CV AUROC {np.mean([row['auroc'] for row in cv]):.6f}. "
        f"Maximum absolute GP fold error {max(max(row['auroc_abs_error'], row['index_mae_abs_error']) for row in cv):.3g}.",
        "",
        "This reuses the archived validation cohort and supports a retrospective comparison. No test split was accessed.",
        "",
        "| Model | AUROC | Index MAE | Balanced accuracy | Recall A | Recall B |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in metrics:
        lines.append(
            f"| `{row['model']}` | {row['val_auroc']:.5f} | {row['val_index_mae']:.5f} | "
            f"{row['val_balanced_accuracy']:.2%} | {row['val_recall_a']:.2%} | {row['val_recall_b']:.2%} |"
        )
    lines.extend(
        (
            "",
            "| Baseline | Paired ΔAUROC (95% interval) | Errors fixed | Errors added |",
            "|---|---:|---:|---:|",
        )
    )
    for row in comparisons:
        lines.append(
            f"| `{row['baseline']}` | {row['delta_auroc']:+.5f} "
            f"[{row['delta_auroc_low']:+.5f}, {row['delta_auroc_high']:+.5f}] | "
            f"{row['errors_fixed']} | {row['errors_added']} |"
        )
    lines.extend(
        (
            "",
            "Intervals resample records and are descriptive for these fixed comparisons.",
            "",
        )
    )
    for row in coverage:
        if row["class"] == "all":
            lines.append(
                f"- {row['split']} has {row['slides']} slides, {row['fallback_slides']} full-tissue fallbacks, and "
                f"{row['median_tissue_retention']:.2%} median tissue retention."
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path, scratch: Path, output: Path, workers: int) -> None:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    config = json.loads(config_path.read_text())
    if config["policy"] != POLICY or config["fit"] != FIT or workers < 1:
        raise ValueError(
            "This worker only accepts the fixed L1 OR validation policy and fit"
        )
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("A pinned development roster is required")
    cohorts = load_cohorts(config, roster)
    train, val = cohorts["train"], cohorts["val"]
    width = int(config["embedding_width"])
    gp_cv = archive_cv(config["gp_cv"])
    train_pool = pool_split(config, roster, "train", scratch, workers)
    verify_pool(train_pool, train, width)
    x = train_pool.features.astype(np.float64)
    fold_ids = np.array([roster[slide]["fold"] for slide in train.slides])
    with threadpool_limits(limits=workers, user_api="blas"):
        cv = reproduce_cv(train, x, fold_ids, gp_cv)
        coefficients, intercept = ridge_path(x, train.target, (ALPHA,))
    weights, bias = coefficients[:, 0], intercept[0]
    if not np.isfinite(weights).all() or not np.isfinite(bias):
        raise ValueError("Nonfinite final ridge fit")
    print(
        "Five archived training folds reproduced. Fixed alpha-100 refit complete.",
        flush=True,
    )

    val_pool = pool_split(config, roster, "val", scratch, workers)
    verify_pool(val_pool, val, width)
    predicted = val_pool.features.astype(np.float64) @ weights + bias
    if not np.isfinite(predicted).all():
        raise ValueError("Nonfinite validation predictions")
    baselines = archived_baselines(config["cm5"], val)
    metrics, comparisons = compare_validation(val, predicted, baselines)
    pools = {"train": train_pool, "val": val_pool}
    coverage = coverage_rows(cohorts, pools)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".l1-or-validation-") as stage:
        result = Path(stage) / "result"
        result.mkdir(mode=0o700)
        write_rows(result / "training_cv.csv", cv)
        write_rows(result / "metrics.csv", metrics)
        write_rows(result / "comparisons.csv", comparisons)
        write_rows(result / "coverage.csv", coverage)
        write_rows(
            result / "validation_predictions.csv",
            [
                {
                    "slide_id": slide,
                    "record_num": val.records[i],
                    "target": val.target[i],
                    "predicted_index": predicted[i],
                    "selected_tiles": val_pool.selected_counts[i],
                    "tissue_tiles": val_pool.tissue_counts[i],
                    **{
                        f"{name}_predicted_index": scores[i]
                        for name, scores in baselines.items()
                    },
                }
                for i, slide in enumerate(val.slides)
            ],
        )
        np.savez(
            result / "model.npz",
            coefficients=weights,
            intercept=bias,
            alpha=ALPHA,
            policy_id=POLICY["id"],
        )
        write_report(result / "report.md", cv, metrics, comparisons, coverage)
        manifest = {
            "config_sha256": file_digest(config_path),
            "inputs": {
                "mapping_sha256": config["mapping_sha256"],
                "reference_roster_sha256": config["reference_roster"]["sha256"],
                "gp_cv_sha256": config["gp_cv"]["sha256"],
                "cm5_predictions_sha256": config["cm5"]["predictions"]["sha256"],
                "cm5_ranking_sha256": config["cm5"]["ranking"]["sha256"],
            },
            "policy": POLICY,
            "fit": FIT,
            "scope": "retrospective_validation",
            "train_cv_max_abs_error": max(
                max(row["auroc_abs_error"], row["index_mae_abs_error"]) for row in cv
            ),
            "splits": {
                split: {
                    "slides": len(cohorts[split].slides),
                    "records": len(set(cohorts[split].records)),
                    "archive_bytes": pool.archive_bytes,
                    "fallback_slides": int(np.count_nonzero(pool.selected_counts == 0)),
                }
                for split, pool in pools.items()
            },
            "artifacts": {
                path.name: file_digest(path) for path in sorted(result.iterdir())
            },
        }
        (result / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "scratch", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.config, args.scratch, args.output, args.workers)


if __name__ == "__main__":
    main()
