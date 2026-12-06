"""Render the exact CPU-only E268 fallback without changing the original E151 Job."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from scripts.ml.render_e151_training_stage_pool_job import PACKAGE as E151_PACKAGE
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


NAME = "mammaprint-e272-l2-cm5-cluster-features-20261206"
STAGE = "e272-l2-cm5-streamed-cluster-features"
PROJECT = "mammaprint/magnification-mask-screen"
OUT_SUBPATH = f"{PROJECT}/20261206-e272-l2-cm5-cluster-features"
OUT_MOUNT = "/e272-output"
CACHE_SUBPATH = f"{OUT_SUBPATH}/cache"
CACHE_MOUNT = f"{OUT_MOUNT}/cache"
SCRATCH = "/scratch/e272"
SOURCE_MOUNTS = (
    ("/e272-roster.csv", f"{PROJECT}/20261204/report/roster.csv"),
    ("/e272-reference-pool.npz", f"{PROJECT}/20261204/l2/pooled.npz"),
)
SOURCE_LOCK = (
    "outputs/mask-error-driven-loop-20261205/e105-conditional-evidence/source-lock.json"
)
PARTITION_LOCK = "outputs/mask-error-driven-loop-20261205/e151-training-stage-pool/partition-lock.json"
WORKER_PATH = "scripts/ml/stream_e268_training_cluster_features.py"
WORKER_MODULE = "scripts.ml.stream_e268_training_cluster_features"
REVIEWED_PINS = {
    SOURCE_LOCK: "bcf0584a74e755b92889b667441c2664e9c99eeae106f1b20fda5bdfbc2be11f",
    PARTITION_LOCK: "dc2926442903a611d3b6a7830bd6dc6276222964a0f2efb95fadafc4990612e3",
    WORKER_PATH: "d82da0b67adc4e5703f7518fc6ab0924b9cba3835a5ea86485035f4dd0e71e13",
    "scripts/ml/pool_e145_cluster_conditional.py": "1a7dc491d84e438d397ddbb47043da57259adf74245da648e06a64014997121f",
    "scripts/ml/pool_e150_cluster_feature_cache.py": "35a9fa4032c18d6e4cc930ff04ed538a3d4cd4d74ab4abc9abb738ad08651646",
    "scripts/ml/e147_cluster_feature_contract.py": "ce29cf66e14006505c0f6958d9cc855d91ebfc314bbf7ac9fc44d3a960643310",
}
PACKAGE = (
    *(
        path
        for path in E151_PACKAGE
        if path != "scripts/ml/run_e151_training_stage_pool.py"
    ),
    WORKER_PATH,
    PARTITION_LOCK,
)
RUNTIME = (*REQUIREMENTS, *POOL_REQUIREMENTS, "threadpoolctl==3.6.0")
LIMITS = {"cpu": "4", "memory": "16Gi"}
REQUESTS = LIMITS | {"ephemeral-storage": "6Gi"}
ACCEPTED_BODY_BYTES = 236_045_472_392

PROTECTED = r"""set -euo pipefail
umask 077
if [[ ! -d /e272-output || -L /e272-output || ! -O /e272-output ||
      $(stat -c '%a' /e272-output) != 700 ]]; then
    printf '%s\n' 'E272 protected project root is unavailable' >&2
    exit 1
fi
if ! (set -o noclobber; "$@" </dev/null >/e272-output/worker.private.log 2>&1); then
    printf '%s\n' 'E272 training feature stream failed; see the protected worker log' >&2
    exit 1
fi
receipt=/e272-output/cache/manifest.json
if [[ ! -f "$receipt" || -L "$receipt" ]]; then
    printf '%s\n' 'E272 did not publish the protected training cache receipt' >&2
    exit 1
fi
read -r digest _ < <(sha256sum "$receipt")
printf '{"status":"training_cluster_features_ready","manifest_sha256":"%s"}\n' "$digest"
"""


def verify_inputs():
    for path, digest in REVIEWED_PINS.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} differs from the E268-reviewed source")
    plan = json.loads((ROOT / PARTITION_LOCK).read_bytes())
    if (
        plan.get("scope") != "train_only"
        or plan.get("n_train") != 1428
        or plan.get("tiles") != 11_436_024
        or len(plan.get("dictionary_names", ())) != 15
    ):
        raise ValueError("The fixed original train-only partition lock is required")
    return plan


def render():
    plan = verify_inputs()
    content = (ROOT / SOURCE_LOCK).read_text(encoding="utf-8")
    payload, source_sha = _package_payload(PACKAGE, content)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in RUNTIME:
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            WORKER_MODULE,
            "--source-lock",
            CONFIG_NAME,
            "--partition-lock",
            PARTITION_LOCK,
            "--roster",
            SOURCE_MOUNTS[0][0],
            "--reference-pool",
            SOURCE_MOUNTS[1][0],
            "--scratch",
            SCRATCH,
            "--output",
            CACHE_MOUNT,
            "--threads",
            "4",
            "--batch-rows",
            "1024",
        )
    )
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        OMP_NUM_THREADS="1",
        PYTHONHASHSEED="20261205",
        PYTHONDONTWRITEBYTECODE="1",
        MPLCONFIGDIR="/scratch/matplotlib",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    prefix = "mammaprint.rationai.org/"
    job = _cpu_manifest(
        NAME,
        {
            prefix + "target-context": CONTEXT,
            prefix + "stage": STAGE,
            prefix + "source-payload-sha256": source_sha,
            prefix + "input-config-sha256": REVIEWED_PINS[SOURCE_LOCK],
            prefix + "partition-lock-sha256": REVIEWED_PINS[PARTITION_LOCK],
            prefix + "reference-roster-sha256": plan["roster_sha256"],
            prefix + "reference-pool-sha256": plan["reference_pool_sha256"],
            prefix + "accepted-artifact-bytes": str(ACCEPTED_BODY_BYTES),
            prefix + "output-root": f"/mnt/projects/{CACHE_SUBPATH}",
        },
        REQUESTS,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", PROTECTED, "e272-protected-stream", *command],
            source_sha,
            SCRATCH,
        ),
        None,
        STAGE,
        resource_limits=LIMITS,
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {"name": "results", "mountPath": mount, "subPath": src, "readOnly": True}
        for mount, src in SOURCE_MOUNTS
    ] + [
        {"name": "results", "mountPath": OUT_MOUNT, "subPath": OUT_SUBPATH},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-output", type=Path, required=True)
    args = parser.parse_args()
    job = render()
    os.umask(0o077)
    with args.job_output.open("x", encoding="utf-8") as output:
        json.dump(job, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
