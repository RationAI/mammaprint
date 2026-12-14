"""Render the six semi-NMF and mean-pooled ridge review Jobs locally."""

import argparse
import json
from pathlib import Path

from scripts.ml.render_e636_test_followup_jobs import INPUTS
from scripts.ml.render_e647_h1_concept_naming_job import (
    PROTOCOL_SHA,
    pinned_file,
    protocol_source,
)
from scripts.ml.render_e655_encoder_prototype_review_jobs import (
    ENCODERS as PREVIOUS_ENCODERS,
)
from scripts.ml.render_e655_encoder_prototype_review_jobs import (
    EVIDENCE,
    archive_config,
    render_review_job,
)
from scripts.ml.render_magnification_mask_screen_jobs import ROOT
from scripts.ml.run_e658_encoder_concept_review import REPLAY_TOLERANCE


ENTRY = "scripts.ml.run_e658_encoder_concept_review"
ENCODERS = {
    "h-optimus-1": ("F", "cancer_mask_5_qc_residual90_h_optimus_1", 1536, False),
    **PREVIOUS_ENCODERS,
}
E638 = "e638-published-encoder-stacking-aggregate-20261212.json"
E551 = "e551-midnight-residual90-aggregate-20261213.json"
SCORES = {
    "h-optimus-1": (
        "e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json",
        "h1_residual90",
    ),
    "h-optimus-0": (E638, "h0_residual90"),
    "virchow2": (E638, "virchow2_residual90"),
    "prov-gigapath": (
        "e573-prov-gigapath-ridge-aggregate-20261212.json",
        "prov_gigapath_mean",
    ),
    "midnight-12k": (E551, "midnight_12k"),
    "midnight-12k-spectra": (E551, "midnight_12k_spectra"),
}


def render(encoder):
    code, directory, width, filter_parent = ENCODERS[encoder]
    card = ROOT / "configs/data/embedded" / directory / "l1.yaml"
    file, arm = SCORES[encoder]
    witness = json.loads((EVIDENCE / file).read_bytes())["cohorts"]
    config = {
        key: {"path": f"/fit-input/{name}", "sha256": sha}
        for key, (name, _, sha) in INPUTS.items()
    }
    config.update(
        encoder=encoder,
        packet_code=code,
        protocol_sha=PROTOCOL_SHA,
        archive=archive_config(encoder, card)
        | {"width": width, "filter_parent": filter_parent},
        benchmark={
            split: {
                metric: witness[split]["arm_metrics"][arm][metric]
                for metric in REPLAY_TOLERANCE
            }
            for split in ("grouped_oof_1428", "validation_304")
        },
    )
    notice = "third_party/ibd-explainability-NOTICE.txt"
    job = render_review_job(
        f"e658-k16-review-{encoder}",
        ENTRY,
        config,
        card,
        "family-purged-semi-nmf-k16-validation-concept-naming-and-ridge-replay",
        extra_files={
            "e647_concept_protocol.py": protocol_source(),
            notice: pinned_file(notice),
        },
    )
    name, source, _ = INPUTS["data_mapping"]
    job["spec"]["template"]["spec"]["containers"][0]["volumeMounts"].append(
        {
            "name": "results",
            "mountPath": f"/fit-input/{name}",
            "subPath": source,
            "readOnly": True,
        }
    )
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-dir", type=Path, required=True)
    args = parser.parse_args()
    for encoder in ENCODERS:
        target = args.write_dir / f"e658-k16-review-{encoder}.job.json"
        target.write_text(
            json.dumps(render(encoder), indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
