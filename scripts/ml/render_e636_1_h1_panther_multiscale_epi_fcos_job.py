"""Render the corrected E636-1 CPU Job locally. Never submits it.

It needs the published epithelium scores and the saved E565-1 aggregate. The Job
is pinned to the node that E649-1 and E657-1 use, because prototype fits replay
within 1e-10 only on the node that produced them.
"""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

from scripts.ml import render_corrected_epithelium_job as corrected
from scripts.ml import render_e636_h1_panther_multiscale_epi_fcos_job as r636
from scripts.ml.render_e636_test_followup_jobs import E636_REPLAY_NODE
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    _package_payload,
)


JOB = "mammaprint-e636-1-h1-panther-multiscale-epi-fcos"
WORKER = "scripts.ml.run_e636_1_h1_panther_multiscale_epi_fcos"


def original_with_controls():
    """Return the E636 Job with the worker that adds the missing controls."""
    job = r636.render()
    container = job["spec"]["template"]["spec"]["containers"][0]
    setting = next(item for item in container["env"] if item["name"] == PAYLOAD_ENV)
    archived = base64.b64decode(setting["value"], validate=True)
    sources = json.loads(gzip.decompress(archived))
    setting["value"], payload_sha = _package_payload(
        (WORKER.replace(".", "/") + ".py",),
        sources.pop(CONFIG_NAME),
        extra_files=sources,
    )
    command = container["args"][0]
    for old, new in (
        (hashlib.sha256(archived).hexdigest(), payload_sha),
        (f"-m {r636.ENTRY} ", f"-m {WORKER} "),
        ("E636 multi-scale", "E636-1 multi-scale"),
    ):
        command = corrected.replace_once(command, old, new)
    container["args"] = [command]
    return job


def render(card=None):
    parent = corrected.parent_result(corrected.E565_1, "E565-1")

    def revise(config):
        config["witness"]["e565"] = corrected.e565_witness(parent)
        return config

    job = corrected.corrected_job(
        original_with_controls(),
        "E636-1",
        WORKER,
        JOB,
        revise=revise,
        annotations={
            corrected.PREFIX + "e565-aggregate-sha256": hashlib.sha256(
                corrected.E565_1.read_bytes()
            ).hexdigest()
        },
        card=card,
    )
    node = {"key": "metadata.name", "operator": "In", "values": [E636_REPLAY_NODE]}
    job["spec"]["template"]["spec"]["affinity"] = {
        "nodeAffinity": {
            "requiredDuringSchedulingIgnoredDuringExecution": {
                "nodeSelectorTerms": [{"matchFields": [node]}]
            }
        }
    }
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    args.write.write_text(json.dumps(render(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
