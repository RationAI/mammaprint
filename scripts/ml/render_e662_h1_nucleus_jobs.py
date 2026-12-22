"""Render the E662 nucleus embedding and fit Jobs for submission review. Never submits them.

Two stages: two A40 embedding shards, then one CPU fit that reads their fixed
output directory and refuses incomplete or changed shards.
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
from scripts.ml.run_e661_encoder_delta import MODEL_ID, REVISION
from scripts.ml.run_e662_h1_nucleus_embed import SHARDS


EMBED = "scripts.ml.run_e662_h1_nucleus_embed"
FIT = "scripts.ml.run_e662_h1_nucleus_fit"
DATASET = "mammaprint-e662-h1-l0-nuclei-20261222"
STUDY = "mammaprint-e662-nucleus-fit-20261222"
CARD = "configs/data/derived/e662_h1_l0_nuclei.yaml"


def embed_job(shard: int) -> dict:
    return gpu_job(
        f"mammaprint-e662-nuclei-s{shard}-20261222-r2",
        (EMBED.replace(".", "/") + ".py",),
        [
            *(EMBED, "--shard", str(shard), "--output", f"{OUTPUT}/{DATASET}"),
            *("--scratch", "/scratch/e662"),
        ],
        development_config(),
        {
            "stage": f"e662-nucleus-embedding-{shard + 1}-of-{SHARDS}",
            "scope": "level-0-fields-train-val-no-labels-no-test",
            "encoder": f"{MODEL_ID}@{REVISION}",
            "dataset-card": CARD,
            "output-root": f"{OUTPUT_ROOT}/{DATASET}",
        },
    )


def fit_job() -> dict:
    return cpu_job(
        STUDY,
        [FIT, "--output", f"{OUTPUT}/{STUDY}"],
        {
            **development_config(),
            "nuclei": {"card": CARD, "directory": f"{OUTPUT}/{DATASET}"},
        },
        {
            "stage": "e662-nucleus-fit",
            "scope": "saved-nucleus-features-train-val-no-test",
            "prerequisite-jobs": "both E662 embedding shards",
            "output-root": f"{OUTPUT_ROOT}/{STUDY}",
        },
        {"cpu": "8", "memory": "16Gi"},
    )


STAGES = {
    f"{EVIDENCE}/e662-1-nucleus-embedding.jobs.json": lambda: [
        embed_job(shard) for shard in range(SHARDS)
    ],
    f"{EVIDENCE}/e662-2-nucleus-fit.jobs.json": lambda: [fit_job()],
}


if __name__ == "__main__":
    write_stages(__doc__, STAGES)
