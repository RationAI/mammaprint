"""Compare fixed two-scale CM5 fusion with archived single-scale ridge controls."""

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


def fit_predict(features, target, train, assess):
    weights, bias = ridge_path(features[train], target[train], (ALPHA,))
    return features[assess] @ weights[:, 0] + bias[0]


def run(config_path: Path, output: Path, workers: int) -> None:
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(config_path.read_bytes())
    source = config["source"]
    root = Path(source["root"])
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("An exact development roster is required")
    levels = [
        load_level(level, root, source["config_sha256"], source["levels"][level])
        for level in ("1", "2")
    ]
    if any(
        level.sha256 != source["levels"][level.level]["pooled_sha256"]
        for level in levels
    ):
        raise ValueError("The pooled input bytes differ from the lock")
    slides, records, target, train, val = common_roster(levels, roster)
    if (len(train), len(val)) != tuple(config["cohort_sizes"]):
        raise ValueError("The pooled inputs do not cover the locked cohort")
    features = {}
    for level in levels:
        cm5_index = level.policies.index("cm5")
        rows = [level.rows[slide] for slide in slides]
        features[f"l{level.level}_cm5"] = level.means[cm5_index, rows].astype(
            np.float64
        )
    features["concat"] = np.concatenate(tuple(features.values()), axis=1) / np.sqrt(2)
    folds = reference_training_folds(
        target[train], np.array([roster[s]["fold"] for s in slides[train]]), 5
    )
    cv = []
    with threadpool_limits(limits=workers, user_api="blas"):
        for fold, (fit, assess) in enumerate(folds, start=1):
            hold = train[assess]
            pred = {
                name: fit_predict(x, target, train[fit], hold)
                for name, x in features.items()
            }
            pred["equal_average"] = (pred["l1_cm5"] + pred["l2_cm5"]) / 2
            for name, values in pred.items():
                cv.append(
                    {
                        "fold": fold,
                        "model": name,
                        "auroc": float(roc_auc_score(target[hold] >= 0, values)),
                        "index_mae": float(np.abs(values - target[hold]).mean()),
                    }
                )
        predictions = {
            name: fit_predict(x, target, train, val) for name, x in features.items()
        }
    validation = Cohort(tuple(slides[val]), records[val], target[val])
    archive = archived_baselines(config["cm5"], validation)
    if any(
        not np.allclose(predictions[name], values, rtol=0, atol=1e-10)
        for name, values in archive.items()
    ):
        raise ValueError("Replayed CM5 predictions disagree with the archived controls")
    predictions.update(archive)
    predictions["equal_average"] = (archive["l1_cm5"] + archive["l2_cm5"]) / 2
    estimates = []
    comparisons = []
    for name, values in predictions.items():
        cv_values = [row for row in cv if row["model"] == name]
        estimates.append(
            {
                "model": name,
                "train_cv_auroc": float(np.mean([row["auroc"] for row in cv_values])),
                "train_cv_index_mae": float(
                    np.mean([row["index_mae"] for row in cv_values])
                ),
                **validation_metrics(validation.target, values),
            }
        )
        if name in ("equal_average", "concat"):
            _, differences = compare_validation(validation, values, archive)
            comparisons.extend({"candidate": name, **row} for row in differences)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir(mode=0o700)
        write_rows(result / "training_cv.csv", cv)
        write_rows(result / "metrics.csv", estimates)
        write_rows(result / "comparisons.csv", comparisons)
        write_rows(
            result / "validation_predictions.csv",
            [
                {
                    "slide_id": slide,
                    "record_num": validation.records[i],
                    "target": validation.target[i],
                    **{name: values[i] for name, values in predictions.items()},
                }
                for i, slide in enumerate(validation.slides)
            ],
        )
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
