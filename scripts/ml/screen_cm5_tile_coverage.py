"""Check whether CM5 tissue-tile coverage adds to the pooled L2 embedding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_magnification_mask_screen import (
    common_roster,
    load_level,
    reference_training_folds,
    validation_metrics,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_or_validation import (
    Cohort,
    archived_baselines,
    compare_validation,
)


ALPHA = 100.0


def fitted_predictions(embedding, ratio, target, train, assess):
    center, scale = ratio[train].mean(), ratio[train].std()
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Training CM5 fraction has no variance")
    fraction = ((ratio - center) / scale)[:, None]
    designs = {
        "l2_cm5": embedding,
        "coverage_only": fraction,
        "cm5_plus_coverage": np.column_stack((embedding, fraction)),
    }
    predictions = {}
    coefficients = {}
    for name, design in designs.items():
        weights, bias = ridge_path(design[train], target[train], (ALPHA,))
        predictions[name] = design[assess] @ weights[:, 0] + bias[0]
        coefficients[name] = float(weights[-1, 0]) if name != "l2_cm5" else None
    return predictions, coefficients


def run(config_path: Path, output: Path, workers: int) -> None:
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(config_path.read_bytes())
    source = config["source"]
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("An exact development roster is required")
    prior = source["levels"]["2"]
    level = load_level("2", Path(source["root"]), source["config_sha256"], prior)
    if level.sha256 != prior["pooled_sha256"]:
        raise ValueError("L2 cached means differ from the lock")
    slides, records, target, train, val = common_roster([level], roster)
    if (len(train), len(val)) != tuple(config["cohort_sizes"]):
        raise ValueError("Unexpected cohort size")
    source_rows = [level.rows[slide] for slide in slides]
    cm5_index, tissue_index = (
        level.policies.index(policy) for policy in ("cm5", "tissue")
    )
    features = level.means[cm5_index, source_rows].astype(np.float64)
    ratio = (
        level.counts[cm5_index, source_rows] / level.counts[tissue_index, source_rows]
    )
    if (ratio > 1).any() or (ratio <= 0).any():
        raise ValueError(
            "Archived CM5 counts cannot form a tissue-tile coverage fraction"
        )
    folds = reference_training_folds(
        target[train], np.array([roster[s]["fold"] for s in slides[train]]), 5
    )
    rows = []
    with threadpool_limits(limits=workers, user_api="blas"):
        for fold, (fit, assess) in enumerate(folds, start=1):
            hold = train[assess]
            pred, coef = fitted_predictions(features, ratio, target, train[fit], hold)
            rows.extend(
                {
                    "fold": fold,
                    "model": name,
                    "auroc": float(roc_auc_score(target[hold] >= 0, values)),
                    "index_mae": float(np.abs(target[hold] - values).mean()),
                    "coverage_coefficient": coef[name],
                }
                for name, values in pred.items()
            )
        prediction, _ = fitted_predictions(features, ratio, target, train, val)
    validation = Cohort(tuple(slides[val]), records[val], target[val])
    locked = archived_baselines(config["cm5"], validation)["l2_cm5"]
    if not np.allclose(prediction["l2_cm5"], locked, rtol=0, atol=1e-10):
        raise ValueError("Replayed L2 baseline disagrees with the archive")
    prediction["l2_cm5"] = locked
    estimates = []
    comparisons = []
    for name, values in prediction.items():
        cv = [row for row in rows if row["model"] == name]
        estimates.append(
            {
                "model": name,
                "train_cv_auroc": float(np.mean([row["auroc"] for row in cv])),
                "train_cv_index_mae": float(np.mean([row["index_mae"] for row in cv])),
                **validation_metrics(validation.target, values),
            }
        )
        if name != "l2_cm5":
            _, differences = compare_validation(validation, values, {"l2_cm5": locked})
            comparisons.extend({"candidate": name, **row} for row in differences)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir(mode=0o700)
        write_rows(result / "training_cv.csv", rows)
        write_rows(result / "metrics.csv", estimates)
        write_rows(result / "comparisons.csv", comparisons)
        manifest = {
            "config_sha256": file_digest(config_path),
            "alpha": ALPHA,
            "train_slides": len(train),
            "validation_slides": len(val),
            "scope": "retrospective_validation",
            "artifacts": {p.name: file_digest(p) for p in sorted(result.iterdir())},
        }
        (result / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.config, args.output, args.workers)


if __name__ == "__main__":
    main()
