"""Render the E628-1 corrected-epithelium CPU Job locally. Never submits it.

It needs the published epithelium scores and the saved E565-1 aggregate.
"""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

from scripts.ml import render_e628_h1_panther_epithelial_fcos_job as e628
from scripts.ml.render_corrected_epithelium_job import (
    COHORTS,
    E565_1,
    EVIDENCE,
    PREFIX,
    corrected_job,
    e565_witness,
    parent_result,
    replace_once,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    _package_payload,
)


JOB = "mammaprint-e628-1-h1-panther-epithelial-fcos-r2"
WORKER = "scripts.ml.run_e628_1_h1_panther_epithelial_fcos"
E619 = EVIDENCE / "e619-h1-panther-pooling-aggregate-20261211.json"


def e628_job_with_worker():
    """Return the archived E628 Job with the E628-1 worker added and started."""
    job = e628.render()
    container = job["spec"]["template"]["spec"]["containers"][0]
    setting = next(item for item in container["env"] if item["name"] == PAYLOAD_ENV)
    archived = base64.b64decode(setting["value"], validate=True)
    sources = json.loads(gzip.decompress(archived))
    config = sources.pop(CONFIG_NAME)
    added = tuple(p for p in e628._minimal_package(WORKER) if p not in sources)
    setting["value"], payload_sha = _package_payload(added, config, extra_files=sources)
    command = container["args"][0]
    for old, new in (
        (hashlib.sha256(archived).hexdigest(), payload_sha),
        (f"-m {e628.ENTRY} ", f"-m {WORKER} "),
        ("E628 orthogonal-combo worker failed", "E628-1 worker failed"),
    ):
        command = replace_once(command, old, new)
    container["args"] = [command]
    return job


def render():
    parent = parent_result(E565_1, "E565-1")
    e619_bytes = E619.read_bytes()
    e619 = json.loads(e619_bytes)
    inventory = e619["archive_inputs"]

    def revise(config):
        config["witness"]["e565"] = e565_witness(parent)
        config["e619"] = {
            "archive": {
                "uris": {split: row["uri"] for split, row in inventory.items()},
                "inventory": inventory,
            },
            "witness": {
                cohort: {
                    metric: e619["cohorts"][cohort]["arm_metrics"][
                        "panther_c16_concat_mean"
                    ][metric]
                    for metric in ("auroc", "index_mae")
                }
                for cohort in COHORTS
            },
        }
        return config

    return corrected_job(
        e628_job_with_worker(),
        "E628-1",
        WORKER,
        JOB,
        revise=revise,
        annotations={
            PREFIX + "e565-aggregate-sha256": hashlib.sha256(
                E565_1.read_bytes()
            ).hexdigest(),
            PREFIX + "e619-aggregate-sha256": hashlib.sha256(e619_bytes).hexdigest(),
        },
    )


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
