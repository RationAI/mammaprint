"""Render the CPU Kubas Job that recomputes Midnight tiles and publishes E549/E550 splits.

The Job reuses the submitted E549 manifest's image, source checkout (base e86923d plus
the b5d0fd1 overlay), secrets and read-only data mounts, drops the GPU, and runs
scripts/ml/verify_publish_midnight_l1.py, which is shipped as an extra base64 file.
"""

from __future__ import annotations

import argparse
import base64
import copy
import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "outputs" / "experiment-overview" / "evidence"
SOURCE = EVIDENCE / "e549-midnight12k-l1-cm5-a40.job.json"
SOURCE_SHA256 = "624e40797e6668c47c2f4366da2ae1851b2165d9bb09faad2b47bfd683b419f7"
WORKER = "scripts/ml/verify_publish_midnight_l1.py"
NAME = "mammaprint-midnight-l1-verify-publish-20261213"
OUTPUT = EVIDENCE / "midnight-l1-verify-publish.job.json"
THREADS = "8"
RESOURCES = {"cpu": THREADS, "memory": "32Gi"}
GPU_LINES = ("nvidia-smi", "torch.cuda.is_available()")


def render() -> dict:
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("The E549 manifest differs from the submitted one")
    job = copy.deepcopy(json.loads(raw))
    worker = (ROOT / WORKER).read_bytes()
    packed = base64.b64encode(gzip.compress(worker, mtime=0)).decode()

    job["metadata"]["name"] = NAME
    job["metadata"]["annotations"] = {
        "mammaprint/source-commit": "b5d0fd18e45bba87475ae92980f47e8aa3e329ea",
        "mammaprint/cluster-context": "kubas-cluster",
        "mammaprint/experiments": "E549,E550",
        "mammaprint/worker-sha256": hashlib.sha256(worker).hexdigest(),
    }
    spec = job["spec"]["template"]["spec"]
    spec.pop("nodeSelector")
    spec["volumes"] = [v for v in spec["volumes"] if v["name"] != "shm"]
    container = spec["containers"][0]
    container["name"] = NAME
    container["resources"] = {"requests": dict(RESOURCES), "limits": dict(RESOURCES)}
    container["volumeMounts"] = [m for m in container["volumeMounts"] if m["name"] != "shm"]
    container["env"] += [
        {"name": name, "value": THREADS}
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    ] + [{"name": "CUDA_VISIBLE_DEVICES", "value": ""}]

    lines = container["command"][-1].split("\n")
    if not lines[-1].startswith("uv run --frozen --with transformers==4.57.6 python -m preprocessing.reembed_l1_dataset"):
        raise ValueError("Unexpected E549 worker command")
    kept = [line for line in lines[:-1] if not any(part in line for part in GPU_LINES)]
    if len(lines) - 1 - len(kept) != 2:
        raise ValueError("Expected to drop exactly the two GPU checks")
    kept += [
        f"printf '%s' {packed} | base64 --decode | gzip -dc > {WORKER}",
        f"echo '{hashlib.sha256(worker).hexdigest()}  {WORKER}' | sha256sum -c -",
        f"uv run --frozen --with transformers==4.57.6 python -m {WORKER[:-3].replace('/', '.')}",
    ]
    container["command"][-1] = "\n".join(kept)
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help=f"Write {OUTPUT.name}")
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        OUTPUT.write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
