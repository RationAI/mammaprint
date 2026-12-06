"""Compare a fixed L1 mask-score ramp with hard OR and the CM5 controls."""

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
    reference_training_folds,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_l1_or_validation import pool_split
from scripts.ml.run_l1_or_validation import (
    ALPHA,
    POLICY,
    archived_baselines,
    compare_validation,
    coverage_rows,
    load_cohorts,
    locked_rows,
    verify_pool,
)


HALF_WIDTH = 0.1


def run(config_path: Path, scratch: Path, output: Path, workers: int) -> None:
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(config_path.read_bytes())
    if config["policy"] != POLICY or config["ramp_half_width"] != HALF_WIDTH:
        raise ValueError("The score ramp and its two center scores must be fixed")
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("An exact development roster is required")
    cohorts = load_cohorts(config, roster)
    train, val = cohorts["train"], cohorts["val"]
    pools = {}
    folds = reference_training_folds(
        train.target, np.array([roster[s]["fold"] for s in train.slides]), 5
    )
    training = pool_split(
        config, roster, "train", scratch, workers, ramp_half_width=HALF_WIDTH
    )
    verify_pool(training, train, int(config["embedding_width"]))
    pools["train"] = training
    x = training.features.astype(np.float64)
    cv = []
    with threadpool_limits(limits=workers, user_api="blas"):
        for i, (fit, assess) in enumerate(folds, start=1):
            weight, bias = ridge_path(x[fit], train.target[fit], (ALPHA,))
            pred = x[assess] @ weight[:, 0] + bias[0]
            target = train.target[assess]
            cv.append(
                {
                    "fold": i,
                    "auroc": float(roc_auc_score(target >= 0, pred)),
                    "index_mae": float(np.abs(target - pred).mean()),
                }
            )
        weight, bias = ridge_path(x, train.target, (ALPHA,))
    validation = pool_split(
        config, roster, "val", scratch, workers, ramp_half_width=HALF_WIDTH
    )
    verify_pool(validation, val, int(config["embedding_width"]))
    pools["val"] = validation
    predictions = validation.features.astype(np.float64) @ weight[:, 0] + bias[0]
    archived = archived_baselines(config["cm5"], val)
    hard = locked_rows(
        config["hard_predictions"],
        {"slide_id", "record_num", "target", "predicted_index"},
    )
    hard_by_slide = {row["slide_id"]: row for row in hard}
    if len(hard_by_slide) != len(hard) or hard_by_slide.keys() != set(val.slides):
        raise ValueError("Hard OR predictions differ from the locked validation roster")
    hard = [hard_by_slide[s] for s in val.slides]
    if not np.array_equal(
        val.records, [r["record_num"] for r in hard]
    ) or not np.array_equal(val.target, [float(r["target"]) for r in hard]):
        raise ValueError(
            "Hard OR predictions differ from the locked records and labels"
        )
    archived["l1_hard_or"] = np.array([float(r["predicted_index"]) for r in hard])
    metrics, comparisons = compare_validation(val, predictions, archived)
    metrics[0]["model"] = "l1_soft_or"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir(mode=0o700)
        write_rows(result / "training_cv.csv", cv)
        write_rows(result / "metrics.csv", metrics)
        write_rows(result / "comparisons.csv", comparisons)
        write_rows(result / "coverage.csv", coverage_rows(cohorts, pools))
        manifest = {
            "config_sha256": file_digest(config_path),
            "alpha": ALPHA,
            "ramp_half_width": HALF_WIDTH,
            "training_slides": len(train.slides),
            "validation_slides": len(val.slides),
            "train_cv_auroc": float(np.mean([row["auroc"] for row in cv])),
            "scope": "retrospective_validation",
            "artifacts": {p.name: file_digest(p) for p in sorted(result.iterdir())},
        }
        (result / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "scratch", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.config, args.scratch, args.output, args.workers)


if __name__ == "__main__":
    main()
