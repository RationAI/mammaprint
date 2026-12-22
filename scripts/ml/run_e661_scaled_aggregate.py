"""Join the five E661 folds and scale the predicted change by a cross-fitted factor.

The fold-1 pilot showed a change that correlates with the E563 residual but is much
smaller than that residual, so adding it unscaled understates it. Each fold is
therefore scored as

    prediction = E563 score + s * change

where the least-squares factor ``s >= 0`` comes from the other four folds, without
accession families of the assessed fold. The archived validation slides use one
factor from all training slides. The unscaled result of the original plan is kept
next to it. The test split is never listed or read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from preprocessing.slide_statistics import write_json
from scripts.ml import e595_ridge_core as core
from scripts.ml.e563_residual_core import compare, load_development
from scripts.ml.run_e661_encoder_delta import EXPERIMENT, FOLDS, aggregate


PILOT_FOLD = 1  # its result motivated the scaling


def scale_factor(change: np.ndarray, residual: np.ndarray) -> float:
    """Nonnegative ``s`` that minimizes the squared error of ``s * change``."""
    power = float(change @ change)
    return max(0.0, float(change @ residual) / power) if power else 0.0


def run(config: dict, output: Path) -> dict:
    unscaled = aggregate(config, output)
    dev = load_development(config)
    oof, val = (dev.scores[cohort] for cohort in core.COHORTS)
    with np.load(output / "predictions.private.npz", allow_pickle=False) as data:
        change = data["change"]
    refits = []
    for fold in FOLDS:
        with np.load(
            output / f"lora-fold{fold}.private.npz", allow_pickle=False
        ) as data:
            refits.append(data["val"])
    residual = dev.target[dev.train] - oof
    scaled, factors = np.full(len(dev.train), np.nan), {}
    for fold, fit, held in core.cross_validation(
        dev.train, dev.folds, dev.families, dev.target
    ):
        fit, held = (np.searchsorted(dev.train, rows) for rows in (fit, held))
        factors[str(fold)] = scale_factor(change[fit], residual[fit])
        scaled[held] = factors[str(fold)] * change[held]
    if not np.isfinite(scaled).all():
        raise ValueError("The five folds do not cover the training roster")
    purged = np.searchsorted(
        dev.train, core.purged_indices(dev.families, dev.train, dev.val)
    )
    factors["validation"] = scale_factor(change[purged], residual[purged])
    later = dev.folds[dev.train] != PILOT_FOLD
    result = {
        "experiment": EXPERIMENT,
        "primary": "scaled",
        "scale_factors": factors,
        "scaled": {
            core.COHORTS[0]: compare(
                dev.target[dev.train], oof + scaled, oof, dev.families[dev.train]
            ),
            core.COHORTS[1]: compare(
                dev.target[dev.val],
                val + factors["validation"] * np.mean(refits, axis=0),
                val,
                dev.families[dev.val],
            ),
        },
        "scaled_without_pilot_fold": compare(
            dev.target[dev.train][later],
            (oof + scaled)[later],
            oof[later],
            dev.families[dev.train][later],
        ),
        "unscaled": unscaled,
        "test_inputs": [],
    }
    write_json(output / "scaled-aggregate.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(json.loads(args.config.read_bytes()), args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
