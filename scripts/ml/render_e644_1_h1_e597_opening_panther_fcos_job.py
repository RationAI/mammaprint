"""Render the E644-1 CPU Job (E644 on corrected epithelium scores). Never submits it.

It refuses to render until the score card is published and the verified E565-1 and
E636-1 aggregates are saved, because the worker replays both.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from preprocessing.slide_statistics import file_digest
from scripts.ml import render_e644_h1_e597_opening_panther_fcos_job as e644
from scripts.ml.render_corrected_epithelium_job import (
    COHORTS,
    E565_1,
    E636_1,
    PREFIX,
    corrected_job,
    e565_witness,
    parent_result,
    pin_to_replay_node,
    replace_once,
)


JOB = "mammaprint-e644-1-h1-e597-opening-panther-fcos"
WORKER = "scripts.ml.run_e644_1_h1_e597_opening_panther_fcos"
E636_ARMS = (
    "panther_c24_epi_plus_fcos_inter",
    "panther_ms_c16_24_32_epi_plus_fcos_inter",
)


def e636_witness(result):
    """Corrected E636-1 metrics in the shape that the E644 worker replays."""
    return {
        cohort: {
            "arm_metrics": {
                arm: {
                    metric: result["cohorts"][cohort]["arm_metrics"][arm][metric]
                    for metric in ("auroc", "index_mae")
                }
                for arm in E636_ARMS
            }
        }
        for cohort in COHORTS
    }


def render(card=None):
    e565 = parent_result(E565_1, "E565-1")
    e636 = parent_result(E636_1, "E636-1")

    def revise(config):
        # E563 and E597 pool uniformly, so their archived replays stay.
        config["witness"] |= {"e565": e565_witness(e565), "e636": e636_witness(e636)}
        return config

    # Package and start the E644-1 module in place of the E644 one.
    with patch.object(e644, "ENTRY", WORKER):
        original = e644.render()
    job = corrected_job(
        original,
        "E644-1",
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
        replace_once(container["args"][0], "E644 opening", "E644-1 opening")
    ]
    return pin_to_replay_node(job)


def main():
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
