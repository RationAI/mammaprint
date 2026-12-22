"""Render the E645-1 corrected-epithelium rerun of E645 locally. Never submits it.

The worker replays E565-1 and E636-1, so rendering needs their saved results and
the published corrected epithelium scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from preprocessing.slide_statistics import file_digest
from scripts.ml import render_e645_h1_e636_directional_loss_job as e645_job
from scripts.ml.render_corrected_epithelium_job import (
    E565_1,
    E636_1,
    PREFIX,
    corrected_job,
    e565_witness,
    parent_result,
    pin_to_replay_node,
    replace_once,
)


EXPERIMENT = "E645-1"
JOB = "mammaprint-e645-1-directional-tradeoff"
WORKER = "scripts.ml.run_e645_1_directional_tradeoff"


def e636_witness(archived: dict, aggregate: dict) -> dict:
    """Take the arms and metrics that E645 replays from the corrected parent."""
    return {
        cohort: {
            "arm_metrics": {
                arm: {
                    metric: aggregate["cohorts"][cohort]["arm_metrics"][arm][metric]
                    for metric in metrics
                }
                for arm, metrics in witness["arm_metrics"].items()
            }
        }
        for cohort, witness in archived.items()
    }


def render(card: dict | None = None) -> dict:
    e565 = parent_result(E565_1, "E565-1")
    e636 = parent_result(E636_1, "E636-1")

    def revise(config: dict) -> dict:
        witness = config["witness"]
        witness["e565"] = e565_witness(e565)
        witness["e636"] = e636_witness(witness["e636"], e636)
        return config

    # The E645 renderer packages the import closure of its entry point, which here
    # is the trade-off module that wraps the unchanged E645 worker.
    with patch.object(e645_job, "ENTRY", WORKER):
        original = e645_job.render()
    job = corrected_job(
        original,
        EXPERIMENT,
        WORKER,
        JOB,
        revise=revise,
        annotations={
            PREFIX + "e565-aggregate-sha256": file_digest(E565_1),
            PREFIX + "e636-aggregate-sha256": file_digest(E636_1),
        },
        card=card,
    )
    container = job["spec"]["template"]["spec"]["containers"][0]
    container["args"] = [
        replace_once(container["args"][0], "E645 directional", "E645-1 directional")
    ]
    return pin_to_replay_node(job)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="Write the manifest to this path")
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
