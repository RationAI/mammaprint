"""Render the E657 development-only C16 stack Job locally."""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import CARD, E563_WITNESS
from scripts.ml.render_e636_test_followup_jobs import (
    C16_REPLAY_TOLERANCES,
    E636_REPLAY_NODE,
    E636_RESULTS,
    EVIDENCE,
    PREFIX,
)
from scripts.ml.render_e653_c16_validation_refinement_ci_job import render_job
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)
from scripts.ml.run_e657_c16_encoder_stacking import OOF, TIFF, VALIDATION


BASE = "e657-c16-encoder-stacking"
JOB = f"mammaprint-{BASE}-20261214-r1"
ENTRY = "scripts.ml.run_e657_c16_encoder_stacking"
V2_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90/l1.yaml"
E656_RESULTS = EVIDENCE / "e656-pca-encoder-controls-aggregate-20261214.json"
E636_JOB = EVIDENCE / "e636-h1-panther-multiscale-epi-fcos.job.json"
H1_BASELINE_ARM = "panther_c16_epi_plus_fcos_inter"


def decode_e636(job):
    env = job["spec"]["template"]["spec"]["containers"][0]["env"]
    (encoded,) = [item["value"] for item in env if item["name"] == PAYLOAD_ENV]
    archive = base64.b64decode(encoded, validate=True)
    annotations = job["metadata"]["annotations"]
    if (
        hashlib.sha256(archive).hexdigest()
        != annotations[PREFIX + "source-payload-sha256"]
    ):
        raise ValueError("Archived E636 payload digest differs")
    config_text = json.loads(gzip.decompress(archive))[CONFIG_NAME]
    if (
        hashlib.sha256(config_text.encode()).hexdigest()
        != annotations[PREFIX + "input-config-sha256"]
    ):
        raise ValueError("Archived E636 config digest differs")
    return json.loads(config_text)


def render() -> dict:
    template = json.loads(E636_JOB.read_bytes())
    baseline = decode_e636(template)
    original_bytes = E636_RESULTS.read_bytes()
    original = json.loads(original_bytes)
    e563 = json.loads((ROOT / E563_WITNESS).read_bytes())
    e656 = json.loads(E656_RESULTS.read_bytes())
    for experiment, evidence in (("E636", original), ("E563", e563), ("E656", e656)):
        if evidence["experiment"] != experiment or evidence["test_inputs"]:
            raise ValueError(f"Expected development-only {experiment} evidence")

    h1_spec = baseline["archive"]
    v2_inventory = e563["archive_inputs"]["virchow2_residual90"]
    v2_spec = {
        "uris": {split: v2_inventory[split]["uri"] for split in ("train", "val")},
        "inventory": v2_inventory,
    }
    if h1_spec["inventory"] != original["archive_inputs"]:
        raise ValueError("E636 archive config differs from the verified result")
    for card, spec in ((CARD, h1_spec), (V2_CARD, v2_spec)):
        uris = yaml.safe_load((ROOT / card).read_bytes())["uris"]
        if spec["uris"] != {split: uris[split] for split in ("train", "val")}:
            raise ValueError(f"Development split URIs changed for {card}")

    witnesses = {
        name: {
            "slides": original["cohorts"][name]["slides"],
            "bootstrap_draw_sha256": original["cohorts"][name]["bootstrap_draw_sha256"],
            "h1_metrics": original["cohorts"][name]["arm_metrics"][H1_BASELINE_ARM],
        }
        for name in (OOF, VALIDATION)
    }
    witnesses[OOF]["h1_betas"] = {
        str(row["fold"]): row["betas"]["panther_c16_epi"]["interaction"]
        for row in original["fcos_betas"][OOF]
    }
    witnesses[VALIDATION]["h1_betas"] = {
        "validation": original["fcos_betas"][VALIDATION]["panther_c16_epi"][
            "interaction"
        ]
    }
    witnesses[TIFF] = {
        key: e656["cohorts"][TIFF][key] for key in ("slides", "bootstrap_draw_sha256")
    }
    config = {
        **{key: baseline[key] for key in ("reference_roster", "data_mapping", "fcos")},
        "archives": {"h1": h1_spec, "v2": v2_spec},
        "witnesses": witnesses,
        "replay_tolerances": C16_REPLAY_TOLERANCES,
    }
    job = render_job(
        template,
        config,
        name=JOB,
        base=BASE,
        entry=ENTRY,
        scope="e657-h1-virchow2-c16-epithelial-panther-fcos-development-only",
    )
    job["metadata"]["annotations"].update(
        {
            PREFIX + "e636-aggregate-sha256": hashlib.sha256(
                original_bytes
            ).hexdigest(),
            PREFIX + "card-sha256-h1-cm5-parent": hashlib.sha256(
                (ROOT / CARD).read_bytes()
            ).hexdigest(),
            PREFIX + "card-sha256-v2-residual90": hashlib.sha256(
                (ROOT / V2_CARD).read_bytes()
            ).hexdigest(),
        }
    )
    job["spec"]["template"]["spec"]["affinity"] = {
        "nodeAffinity": {
            "requiredDuringSchedulingIgnoredDuringExecution": {
                "nodeSelectorTerms": [
                    {
                        "matchFields": [
                            {
                                "key": "metadata.name",
                                "operator": "In",
                                "values": [E636_REPLAY_NODE],
                            }
                        ],
                    }
                ],
            },
        },
    }
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", required=True, type=Path)
    args = parser.parse_args()
    args.write.write_text(json.dumps(render(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
