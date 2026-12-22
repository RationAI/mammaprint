"""Render the E657-1 corrected-epithelium C16 stack Job locally. Never submits it.

E657-1 repeats E657 with corrected tile weights for both encoders and replays the
corrected E636-1 C16 arm. The slide counts, bootstrap draws and TIFF transfer
references do not depend on the epithelial weights and stay as archived.
"""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml import render_corrected_epithelium_job as corrected
from scripts.ml import render_e657_c16_encoder_stacking_job as original
from scripts.ml.run_e657_c16_encoder_stacking import OOF, VALIDATION


EXPERIMENT = "E657-1"
BASE = "e657-1-c16-encoder-stacking"
JOB = f"mammaprint-{BASE}"


def replay_witness(parent):
    """Return the E636-1 C16 metrics and FCOS coefficients that the worker replays."""
    betas = parent["fcos_betas"]
    partitions = {
        OOF: {str(row["fold"]): row["betas"] for row in betas[OOF]},
        VALIDATION: {"validation": betas[VALIDATION]},
    }
    return {
        name: {
            "h1_metrics": parent["cohorts"][name]["arm_metrics"][
                original.H1_BASELINE_ARM
            ],
            "h1_betas": {
                label: row["panther_c16_epi"]["interaction"]
                for label, row in partitions[name].items()
            },
        }
        for name in (OOF, VALIDATION)
    }


def replay_corrected_parent(config, parent):
    """Point the replay at E636-1 and leave every other reference as archived."""
    if (
        parent["test_inputs"]
        or parent["archive_inputs"] != config["archives"]["h1"]["inventory"]
    ):
        raise ValueError("E636-1 did not use the pinned development archive")
    for name, replay in replay_witness(parent).items():
        witness, cohort = config["witnesses"][name], parent["cohorts"][name]
        # The worker would notice missing folds or metrics only after all fits.
        if any(
            cohort[key] != witness[key] for key in ("slides", "bootstrap_draw_sha256")
        ) or any(replay[key].keys() != witness[key].keys() for key in replay):
            raise ValueError(f"E636-1 {name} does not match the E657 references")
        witness.update(replay)
    return config


def render() -> dict:
    parent = corrected.parent_result(corrected.E636_1, "E636-1")
    job = corrected.corrected_job(
        original.render(),
        EXPERIMENT,
        original.ENTRY,
        JOB,
        revise=lambda config: replay_corrected_parent(config, parent),
        annotations={
            corrected.PREFIX + "e636-aggregate-sha256": hashlib.sha256(
                corrected.E636_1.read_bytes()
            ).hexdigest(),
        },
    )
    container = job["spec"]["template"]["spec"]["containers"][0]
    container["name"] = BASE
    for old, new in (
        (original.BASE, BASE),
        ("E657 failed", f"{EXPERIMENT} failed"),
    ):
        container["args"][0] = corrected.replace_once(container["args"][0], old, new)
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", required=True, type=Path)
    args = parser.parse_args()
    args.write.write_text(json.dumps(render(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
