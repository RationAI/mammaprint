"""Render the E661 encoder-adaptation Jobs for submission review. Never submits them.

Three stages, submitted in order and each approved separately: the fold-1 pilot,
the remaining folds plus the shuffled-residual control, and the CPU aggregate.
"""

from __future__ import annotations

from scripts.ml.residual_jobs import (
    EVIDENCE,
    OUTPUT,
    OUTPUT_ROOT,
    cpu_job,
    development_config,
    gpu_job,
    write_stages,
)
from scripts.ml.run_e661_encoder_delta import FOLDS, MODEL_ID, REVISION


ENTRY = "scripts.ml.run_e661_encoder_delta"
AGGREGATE = "scripts.ml.run_e661_scaled_aggregate"
STUDY = "mammaprint-e661-encoder-delta-20261222"
SOURCES = ("scripts/ml/e563_residual_core.py", ENTRY.replace(".", "/") + ".py")


def fold_job(fold: int, arm: str) -> dict:
    return gpu_job(
        f"mammaprint-e661-{arm}-fold{fold}-20261222",
        SOURCES,
        [
            *(ENTRY, "fit", "--fold", str(fold), "--arm", arm),
            *("--output", f"{OUTPUT}/{STUDY}", "--scratch", "/scratch/e661"),
        ],
        development_config(),
        {
            "stage": f"e661-encoder-delta-{arm}-fold{fold}",
            "scope": "l1-cm5-residual90-train-val-labels-no-test",
            "encoder": f"{MODEL_ID}@{REVISION}",
            "output-root": f"{OUTPUT_ROOT}/{STUDY}",
        },
    )


def aggregate_job() -> dict:
    return cpu_job(
        "mammaprint-e661-aggregate-20261222",
        [AGGREGATE, "--output", f"{OUTPUT}/{STUDY}"],
        development_config(),
        {
            "stage": "e661-encoder-delta-aggregate",
            "scope": "saved-fold-scores-train-val-no-test",
            "prerequisite-jobs": "E661 lora folds 1-5",
            "output-root": f"{OUTPUT_ROOT}/{STUDY}",
        },
        {"cpu": "4", "memory": "8Gi"},
    )


STAGES = {
    f"{EVIDENCE}/e661-1-pilot.jobs.json": lambda: [fold_job(1, "lora")],
    f"{EVIDENCE}/e661-2-remaining-folds.jobs.json": lambda: [
        *(fold_job(fold, "lora") for fold in FOLDS[1:]),
        fold_job(1, "shuffled"),
    ],
    f"{EVIDENCE}/e661-3-aggregate.jobs.json": lambda: [aggregate_job()],
}


if __name__ == "__main__":
    write_stages(__doc__, STAGES)
