"""Render the E559-1 edge-tie CPU Job from the archived E559 Job. Never submits it.

The payload keeps every file of the completed E559 Job byte for byte and adds the
E559-1 worker and the E559 summary that it must replay.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

from scripts.ml import render_e559_edge_ridge_job as e559
from scripts.ml.render_e492_nested_optimus_mitosis_job import PART_CHARS
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)


STAGE = "e559-1-edge-ties"
JOB = f"mammaprint-{STAGE}"
ENTRY = "scripts.ml.run_e559_1_edge_ties"
WORKER = ENTRY.replace(".", "/") + ".py"
OUTPUT_ROOT = f"/results/{STAGE}"
E559_JOB = "outputs/experiment-overview/evidence/e559-edge-ridge.job.json"
E559_SUMMARY = "outputs/experiment-overview/evidence/e559-edge-ridge-summary.json"
PREFIX = "mammaprint.rationai.org/"


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected {old!r} exactly once in the E559 command")
    return text.replace(old, new)


def render(root: Path = ROOT) -> dict:
    root = Path(root)
    job = json.loads((root / E559_JOB).read_bytes())
    container = job["spec"]["template"]["spec"]["containers"][0]
    annotations = job["metadata"]["annotations"]
    parts = [i for i in container["env"] if i["name"].startswith(PAYLOAD_ENV + "_")]
    archived = base64.b64decode("".join(i["value"] for i in parts), validate=True)
    archived_sha = hashlib.sha256(archived).hexdigest()
    if archived_sha != annotations[PREFIX + "source-payload-sha256"]:
        raise ValueError("The archived E559 payload differs from its checksum")

    members = json.loads(gzip.decompress(archived))
    for name in (WORKER, E559_SUMMARY):
        members[name] = (root / name).read_text(encoding="utf-8")
    if json.loads(members[E559_SUMMARY])["experiment"] != "E559":
        raise ValueError("Expected the archived E559 summary")
    config = json.loads(members[CONFIG_NAME]) | {
        "experiment": "E559-1",
        "output_root": OUTPUT_ROOT,
        "e559_summary": E559_SUMMARY,
    }
    members[CONFIG_NAME] = json.dumps(config, indent=2, sort_keys=True)
    packed = gzip.compress(json.dumps(members, sort_keys=True).encode(), mtime=0)
    payload_sha = hashlib.sha256(packed).hexdigest()
    encoded = base64.b64encode(packed).decode()
    chunks = [encoded[i : i + PART_CHARS] for i in range(0, len(encoded), PART_CHARS)]
    for item, chunk in zip(parts, chunks, strict=True):
        item["value"] = chunk

    command = container["args"][0]
    command = replace_once(command, archived_sha, payload_sha)
    command = replace_once(command, f"-m {e559.ENTRY} ", f"-m {ENTRY} ")
    container["args"] = [replace_once(command, e559.SCRATCH, f"/scratch/{STAGE}")]
    container["name"] = STAGE
    job["metadata"]["name"] = JOB
    job["spec"]["template"]["metadata"]["labels"]["app"] = JOB
    source_commit = annotations.pop(PREFIX + "source-commit")
    annotations |= {
        PREFIX + "experiment": "E559-1",
        PREFIX + "stage": STAGE,
        PREFIX + "rerun-of": e559.JOB,
        PREFIX + "e559-source-commit": source_commit,
        PREFIX + "e559-summary-sha256": hashlib.sha256(
            members[E559_SUMMARY].encode()
        ).hexdigest(),
        PREFIX + "worker-sha256": hashlib.sha256(members[WORKER].encode()).hexdigest(),
        PREFIX + "source-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            members[CONFIG_NAME].encode()
        ).hexdigest(),
        PREFIX + "output-root": OUTPUT_ROOT,
    }
    return job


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
