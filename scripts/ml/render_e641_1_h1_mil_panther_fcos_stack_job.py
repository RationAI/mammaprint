"""Render the E641-1 stacking CPU Job locally. Never submits it.

E641-1 is the archived E641 Job with corrected bootstrap draws, corrected
epithelium scores and the E636-1 metrics to replay. The prototype fits replay
within 1e-10 only on the node that produced them, so the Job is pinned to the
node that completed E636-1.
"""

import argparse
import base64
import gzip
import hashlib
import json
import re
from pathlib import Path

from scripts.ml import render_e641_h1_mil_panther_fcos_stack_job as e641
from scripts.ml.render_corrected_epithelium_job import (
    E636_1,
    PREFIX,
    corrected_job,
    parent_result,
    replace_once,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    _package_payload,
)


JOB = "mammaprint-e641-1-h1-mil-panther-fcos-stack"
WORKER = "scripts.ml.run_e641_1_h1_mil_panther_fcos_stack"
REPLAYED = ("panther_c24_epi", "panther_c24_epi_plus_fcos_inter")


def fixed_job():
    """Return the archived E641 Job with the corrected worker as its entry point."""
    job = e641.render()
    container = job["spec"]["template"]["spec"]["containers"][0]
    setting = next(item for item in container["env"] if item["name"] == PAYLOAD_ENV)
    archived = base64.b64decode(setting["value"], validate=True)
    sources = json.loads(gzip.decompress(archived))
    config_text = sources.pop(CONFIG_NAME)
    setting["value"], payload_sha = _package_payload(
        (WORKER.replace(".", "/") + ".py",), config_text, extra_files=sources
    )
    command = container["args"][0]
    for old, new in (
        (hashlib.sha256(archived).hexdigest(), payload_sha),
        (f"-m {e641.ENTRY} ", f"-m {WORKER} "),
        ("E641 Attention MIL", "E641-1 Attention MIL"),
    ):
        command = replace_once(command, old, new)
    container["args"] = [command]
    return job


def render(node):
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", node):
        raise ValueError("Name the node that completed E636-1")
    parent = parent_result(E636_1, "E636-1")

    def revise(config):
        for cohort, witness in config["witness"].items():
            for arm in REPLAYED:
                metrics = parent["cohorts"][cohort]["arm_metrics"][arm]
                witness["arms"][arm] = {
                    metric: float(metrics[metric]) for metric in ("auroc", "index_mae")
                }
        return config

    job = corrected_job(
        fixed_job(),
        "E641-1",
        WORKER,
        JOB,
        revise=revise,
        annotations={
            PREFIX + "e636-aggregate-sha256": hashlib.sha256(
                E636_1.read_bytes()
            ).hexdigest()
        },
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
                                "values": [node],
                            }
                        ]
                    }
                ]
            }
        }
    }
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", required=True, help="Node that completed E636-1")
    parser.add_argument("--write", type=Path, help="Write the manifest to this path")
    args = parser.parse_args()
    text = json.dumps(render(args.node), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
