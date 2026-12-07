"""Render split-specific feature-only FCOS Jobs from the original A40 topology."""

import argparse
import base64
import gzip
import hashlib
import json
import shlex
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TOPOLOGY = ROOT / "outputs/experiment-overview/evidence/mitosis-fcos-a40-topology.json"
TOPOLOGY_SHA = "c8927b5f093f7a6958a990ffdc0c9e6bfbb5144e25caf47d4bfe728fbaeb105b"
WORKER = ROOT / "preprocessing/mitosis_fcos.py"
BASE = "e7b1827ce5c8b2e52173baacdd161ba0c72ad6ba"
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
SELECTION_RUN = "6d2c5bc4b2de4f2b9ef5987a163f2518"
SELECTION_SHA = "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
COUNTS = {"val": 304, "test": 308}
SHARDS = 8
PARALLELISM = 2
CONTEXT = "kubas-cluster"
NAMESPACE = "rationai-jobs-ns"


def render(split: str) -> dict:
    combined = split == "val-test"
    splits = tuple(COUNTS) if combined else (split,)
    shards = 1 if combined else SHARDS
    topology = TOPOLOGY.read_bytes()
    if hashlib.sha256(topology).hexdigest() != TOPOLOGY_SHA:
        raise ValueError("Original A40 topology does not match the reviewed pin")
    pod = json.loads(topology)["pod"]
    pod["automountServiceAccountToken"] = False
    (container,) = pod["containers"]
    if combined:
        for resource in container["resources"].values():
            resource.pop("ephemeral-storage", None)
        scratch = next(
            volume for volume in pod["volumes"] if volume["name"] == "scratch"
        )
        scratch["emptyDir"].pop("sizeLimit", None)
    worker = WORKER.read_bytes()
    worker_sha = hashlib.sha256(worker).hexdigest()
    payload = base64.b64encode(gzip.compress(worker, mtime=0)).decode()
    name = f"mp-fcos-x101-cm5-{split}-20261207"
    commands = [
        shlex.join([
            ".venv/bin/python", "-m", "preprocessing.mitosis_fcos",
            "--selection-run-id", SELECTION_RUN, "--selection-digest", SELECTION_SHA,
            "--split", part, "--expected-slides", str(COUNTS[part]),
            "--work-dir", f"/scratch/mitosis-{part}" if combined else "/scratch/mitosis",
            "--runtime-id", f"{IMAGE}@git:{BASE}+worker:{worker_sha}",
            "--num-shards", str(shards), "--shard", "0" if combined else "-1",
            "--workers", "6", "--batch-size", "8", "--overlays", "0",
        ])
        for part in splits
    ]  # fmt: skip
    if combined:
        run_lines = [
            "status=0",
            *(f"{cmd} || status=1" for cmd in commands),
            'exit "$status"',
        ]
        schedule = {"completions": 1, "parallelism": 1, "backoffLimit": 0}
    else:
        run_lines = ["exec " + commands[0]]
        schedule = {
            "completionMode": "Indexed",
            "completions": SHARDS,
            "parallelism": PARALLELISM,
            "backoffLimitPerIndex": 1,
            "maxFailedIndexes": 0,
        }
    script = "\n".join(
        [
            "set -euo pipefail",
            "set +x",
            "export GIT_TERMINAL_PROMPT=0",
            "export GIT_CONFIG_COUNT=1",
            "export GIT_CONFIG_KEY_0=credential.https://gitlab.ics.muni.cz.helper",
            """export GIT_CONFIG_VALUE_0='!f() { if [ "$1" = get ]; then printf "%s\\n" "username=$VCS_USER" "password=$VCS_PASSWORD"; fi; }; f'""",
            "git clone --no-checkout https://github.com/RationAI/mammaprint.git /scratch/mammaprint",
            "cd /scratch/mammaprint",
            f"git checkout --detach {BASE}",
            f"printf '%s' {shlex.quote(payload)} | base64 --decode | gzip -dc > preprocessing/mitosis_fcos.py",
            f"printf '%s  %s\\n' {worker_sha} preprocessing/mitosis_fcos.py | sha256sum -c -",
            "uv sync --frozen",
            "unset VCS_USER VCS_PASSWORD GIT_CONFIG_COUNT GIT_CONFIG_KEY_0 GIT_CONFIG_VALUE_0",
            *run_lines,
        ]
    )
    container.update(name="mitosis-fcos", image=IMAGE, command=["/bin/bash", "-c"])
    container["args"] = [script.replace("$", "$$")]
    if not combined:
        container["env"].append(
            {
                "name": "JOB_COMPLETION_INDEX",
                "valueFrom": {
                    "fieldRef": {
                        "fieldPath": "metadata.annotations['batch.kubernetes.io/job-completion-index']"
                    }
                },
            }
        )
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": name,
            "namespace": NAMESPACE,
            "annotations": {
                "mammaprint/cluster-context": CONTEXT,
                "mammaprint/source-commit": BASE,
                "mammaprint/worker-sha256": worker_sha,
                "mammaprint/detector-split": split,
            },
        },
        "spec": {
            **schedule,
            "ttlSecondsAfterFinished": 604800,
            "template": {"spec": pod},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=(*COUNTS, "val-test"), required=True)
    print(json.dumps(render(parser.parse_args().split), indent=2))
