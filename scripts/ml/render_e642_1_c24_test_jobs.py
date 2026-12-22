"""Render the corrected E642-1 and E643-1 test Jobs locally. Never submits them.

Both Jobs use the 308-slide test split again, after E642, E643, E646 and E650. Render
them only after the user approves that use. They need the published epithelium scores
for train, validation and test, and the saved E636-1 result.
"""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import yaml

from preprocessing.slide_statistics import digest
from scripts.ml import render_corrected_epithelium_job as corrected
from scripts.ml import render_e636_test_followup_jobs as original
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    _package_payload,
)


EXPERIMENTS = {"inference": "E642-1", "abstention": "E643-1"}
BASES = {
    "inference": "e642-1-c24-test-inference",
    "abstention": "e643-1-c24-abstention",
}
JOBS = {stage: f"mammaprint-{base}" for stage, base in BASES.items()}
WORKERS = {
    "inference": "scripts.ml.run_e642_1_c24_test_inference",
    "abstention": "scripts.ml.run_e643_1_c24_abstention",
}
SPLITS = ("train", "val", "test")
# E642 and E636-1 are pinned to one node, but prototype fits still drift there. These
# are the E649 bounds, plus AUROC. One swapped validation pair moves AUROC by 4.4e-5.
REPLAY_TOLERANCES = {"beta": 1e-4, "auroc": 1e-4, "index_mae": 1e-6}
PREFIX = corrected.PREFIX


def unpack(job):
    """Return the payload setting, its SHA-256, the packaged sources and the config."""
    container = job["spec"]["template"]["spec"]["containers"][0]
    setting = next(item for item in container["env"] if item["name"] == PAYLOAD_ENV)
    payload = base64.b64decode(setting["value"], validate=True)
    sources = json.loads(gzip.decompress(payload))
    config = json.loads(sources.pop(CONFIG_NAME))
    return setting, hashlib.sha256(payload).hexdigest(), sources, config


def rerun_template(stage, revise=lambda config: config):
    """Give the archived Job its rerun worker, config and output directory."""
    job = original.render(stage)
    setting, archived_sha, sources, config = unpack(job)
    config = revise(config)
    setting["value"], payload_sha = _package_payload(
        (WORKERS[stage].replace(".", "/") + ".py",),
        json.dumps(config, sort_keys=True),
        extra_files=sources,
    )
    container = job["spec"]["template"]["spec"]["containers"][0]
    command = container["args"][0]
    for old, new in (
        (archived_sha, payload_sha),
        (f"-m {original.ENTRIES[stage]} ", f"-m {WORKERS[stage]} "),
        ("E636 follow-up failed", f"{EXPERIMENTS[stage]} failed"),
    ):
        command = corrected.replace_once(command, old, new)
    old_base = original.BASENAMES[stage]
    container["args"] = [command.replace(old_base, BASES[stage])]
    container["name"] = BASES[stage]
    annotations = job["metadata"]["annotations"]
    annotations[PREFIX + "output-root"] = corrected.replace_once(
        annotations[PREFIX + "output-root"], old_base, BASES[stage]
    )
    annotations[PREFIX + "source-payload-sha256"] = payload_sha
    annotations[PREFIX + "input-config-sha256"] = digest(config)
    return job


def replay_corrected_parent(config, parent):
    """Replace the E636 C24 replay targets with those of E636-1."""
    if (
        parent["test_inputs"]
        or parent["archive_inputs"] != config["archive"]["inventory"]
    ):
        raise ValueError("E636-1 did not use only the pinned development archives")
    betas, cohorts = parent["fcos_betas"], parent["cohorts"]
    witness = {
        "oof_beta": {
            str(row["fold"]): row["betas"]["panther_c24_epi"]["interaction"]
            for row in betas["grouped_oof_1428"]
        },
        "validation_beta": betas["validation_304"]["panther_c24_epi"]["interaction"],
        "oof_metrics": cohorts["grouped_oof_1428"]["arm_metrics"][original.ARM],
        "validation_metrics": cohorts["validation_304"]["arm_metrics"][original.ARM],
    }
    # The worker would notice a missing fold or metric only after its fits.
    if any(
        witness[key].keys() != config["witness"][key].keys()
        for key in ("oof_beta", "oof_metrics", "validation_metrics")
    ):
        raise ValueError("E636-1 lacks folds or metrics that E642 replays")
    return config | {"witness": witness, "replay_tolerances": REPLAY_TOLERANCES}


def inference_job():
    parent = corrected.parent_result(corrected.E636_1, "E636-1")
    card = yaml.safe_load((corrected.ROOT / corrected.CARD).read_text(encoding="utf-8"))
    if "test" not in card["artifacts"]:
        raise ValueError("Publish the held-back test epithelium scores first")
    job = corrected.corrected_job(
        rerun_template("inference"),
        EXPERIMENTS["inference"],
        WORKERS["inference"],
        JOBS["inference"],
        splits=SPLITS,
        revise=lambda config: replay_corrected_parent(config, parent),
        annotations={
            PREFIX + "e636-aggregate-sha256": hashlib.sha256(
                corrected.E636_1.read_bytes()
            ).hexdigest()
        },
        card=card,
    )
    # E642 writes this digest into the receipt that the abstention Job checks.
    job["metadata"]["annotations"][PREFIX + "input-config-sha256"] = digest(
        unpack(job)[-1]
    )
    return job


def abstention_job(inference):
    job = rerun_template(
        "abstention",
        lambda config: (
            config
            | {
                "inference_directory": str(original.OUTPUT_MOUNT / BASES["inference"]),
                "inference_config_sha256": digest(unpack(inference)[-1]),
            }
        ),
    )
    job["metadata"]["annotations"] |= {
        PREFIX + "scope": "e643-1-corrected-epithelium",
        PREFIX + "rerun-of": job["metadata"]["name"],
        PREFIX + "depends-on": JOBS["inference"],
    }
    job["metadata"]["name"] = JOBS["abstention"]
    job["spec"]["template"]["metadata"]["labels"]["app"] = JOBS["abstention"]
    return job


def render(stage, *, open_test_split=False):
    if not open_test_split:
        raise ValueError(
            "This Job uses the test split again. Pass --open-test-split only after "
            "the user approves it"
        )
    job = inference_job()
    return abstention_job(job) if stage == "abstention" else job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(BASES))
    parser.add_argument(
        "--open-test-split",
        action="store_true",
        help="Confirm that the user approved another use of the test split",
    )
    parser.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    job = render(args.stage, open_test_split=args.open_test_split)
    args.write.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
