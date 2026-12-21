"""Render the E663 within-slide disagreement CPU Job for review. Never submits it."""

from __future__ import annotations

from scripts.ml.render_e563_h1_residual90_ridge_job import CARDS, card_uris
from scripts.ml.residual_jobs import (
    EVIDENCE,
    OUTPUT,
    OUTPUT_ROOT,
    cpu_job,
    development_config,
    write_stages,
)


ENTRY = "scripts.ml.run_e663_spatial_disagreement"
JOB = "mammaprint-e663-spatial-disagreement-20261222"
ARM = "h1_residual90"


def job() -> dict:
    uris, card_sha = card_uris(ARM)
    if card_sha is None:
        raise ValueError("The E563 embedding card is not published")
    return cpu_job(
        JOB,
        [ENTRY, "--output", f"{OUTPUT}/{JOB}", "--scratch", "/scratch/artifacts"],
        {**development_config(), "archive": {"uris": uris}},
        {
            "stage": "e663-spatial-disagreement",
            "scope": "l1-cm5-residual90-h1-bags-train-val-no-test",
            "input-card": CARDS[ARM][0],
            "input-card-sha256": card_sha,
            "output-root": f"{OUTPUT_ROOT}/{JOB}",
        },
        {"cpu": "4", "memory": "8Gi"},
    )


STAGES = {f"{EVIDENCE}/e663-spatial-disagreement.jobs.json": lambda: [job()]}


if __name__ == "__main__":
    write_stages(__doc__, STAGES)
