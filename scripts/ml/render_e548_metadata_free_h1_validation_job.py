"""Render the fixed E548 validation-only CPU Job offline."""

import json

from scripts.ml.render_e547_metadata_free_h1_compiler_job import render_job
from scripts.ml.run_e548_metadata_free_h1_validation import FCOS_SHA256, PACKET_SHA256


def render():
    job = render_job(
        "mammaprint-e548-metadata-free-h1-validation-20261208",
        "scripts.ml.run_e548_metadata_free_h1_validation",
        "original-reused-validation-only",
        "e548-metadata-free-h1-validation",
    )
    job["metadata"]["annotations"].update(
        {
            "mammaprint.rationai.org/validation-density-sha256": FCOS_SHA256,
            "mammaprint.rationai.org/frozen-head-packet-sha256": PACKET_SHA256,
        }
    )
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
