"""Render the E565-1 epithelial weighting CPU Jobs locally. Never submits them.

Both reruns keep the archived E565 worker, inputs, folds, seeds and E563 replay.
Only the tile score changes. The primary Job uses ``epithelium_area_p50``, and later
reruns replay its result. ``--sensitivity`` uses ``epithelium_mean_probability``.
Its result carries another label, so ``parent_result`` refuses it as a parent.
"""

import argparse
import json

from scripts.ml import render_e565_h1_epithelial_weighting_job as original
from scripts.ml.render_corrected_epithelium_job import (
    PREFIX,
    PRIMARY_SCORE,
    corrected_job,
    replace_once,
)


SENSITIVITY_SCORE = "epithelium_mean_probability"
LABELS = {
    PRIMARY_SCORE: "E565-1",
    SENSITIVITY_SCORE: "E565-1 sensitivity: epithelium_mean_probability",
}
JOBS = {
    PRIMARY_SCORE: "mammaprint-e565-1-h1-epithelial-weighting",
    SENSITIVITY_SCORE: "mammaprint-e565-1-h1-epithelial-weighting-mean-prob",
}


def render(score=PRIMARY_SCORE, card=None):
    role = "primary" if score == PRIMARY_SCORE else "sensitivity"
    job = corrected_job(
        original.render(),
        LABELS[score],
        original.ENTRY,
        JOBS[score],
        score=score,
        card=card,
        annotations={
            PREFIX + "scope": "e565-1-h1-l1-cm5-residual90-weighting-development-only",
            PREFIX + "role": role,
        },
    )
    container = job["spec"]["template"]["spec"]["containers"][0]
    container["args"] = [
        replace_once(container["args"][0], "E565 epithelial", "E565-1 epithelial")
    ]
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity", action="store_true")
    chosen = SENSITIVITY_SCORE if parser.parse_args().sensitivity else PRIMARY_SCORE
    print(json.dumps(render(chosen), indent=2))
