"""Render the reviewed validation-only CPU staging Job for E244."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from scripts.ml.render_e244_l2_validation_job import (
    PROJECT_DIR,
    REQUIREMENTS,
    WORKER,
    WORKER_FILES,
    WORKER_SHA,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONTEXT,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


NAME = "mammaprint-e257-l2-validation-stage-20261206"
STAGE = "e257-l2-validation-stage"
WORKER_PATH = "scripts/ml/stage_e257_l2_validation.py"
PROJECT = "mammaprint/magnification-mask-screen"
ROOT_MOUNT = "/e257-root"
SOURCE_MOUNTS = (
    ("/e257-roster.csv", f"{PROJECT}/20261204/report/roster.csv"),
    ("/e257-first-ledger.csv", f"{PROJECT}/20261204/report/validation_predictions.csv"),
    (
        "/e257-followup-ledger.csv",
        f"{PROJECT}/20261204-followup/report/validation_predictions.csv",
    ),
)
PROOF_PATH = "outputs/2x2-neighborhood-report-20261205/e243-validation-membership-verification.json"
PROOF_SHA = "7443fec1c8c550d3ca89cc636fe5580b1621e41bd44a6d6f5d38e6a52cdf3d4d"
PACKAGE = (
    *WORKER_FILES,
    "scripts/ml/assemble_e253_l2_validation_bundle.py",
    "scripts/ml/build_e256_validation_metadata.py",
    "scripts/ml/record_families.py",
    WORKER_PATH,
)
LIMITS = {"cpu": "4", "memory": "12Gi"}
REQUESTS = LIMITS | {"ephemeral-storage": "6Gi"}

PROTECTED = r"""set -euo pipefail
umask 077
if [[ ! -d /e257-root || -L /e257-root || ! -O /e257-root ||
      $(stat -c '%a' /e257-root) != 700 ]]; then
    printf '%s\n' 'E257 protected project root is unavailable' >&2
    exit 1
fi
if ! (set -o noclobber; "$@" </dev/null >/e257-root/e257-stage.private.log 2>&1); then
    printf '%s\n' 'E257 staging failed; see the protected worker log' >&2
    exit 1
fi
receipt=/e257-root/input/e241-preflight/receipt.json
if [[ ! -f "$receipt" || -L "$receipt" ]]; then
    printf '%s\n' 'E257 did not publish the protected dry-run receipt' >&2
    exit 1
fi
cat "$receipt"
"""


def read_proof(path):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != PROOF_SHA:
        raise ValueError("The E243 membership proof differs from its reviewed digest")
    return content.decode("utf-8")


def render(proof_path=None):
    if hashlib.sha256((ROOT / WORKER).read_bytes()).hexdigest() != WORKER_SHA:
        raise ValueError(f"{WORKER} differs from its reviewed digest")
    proof = read_proof(proof_path or ROOT / PROOF_PATH)
    config = json.dumps(
        {
            "scope": "archived_val_304",
            "validation_rows": 304,
            "admitted_private_artifact_bytes": 24_257_345_185,
            "dry_run_slide_forwards": 0,
            "publisher": WORKER_PATH,
        },
        sort_keys=True,
    )
    payload, source_sha = _package_payload(
        PACKAGE, config, extra_files={PROOF_PATH: proof}
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(("python", "-m", "scripts.ml.stage_e257_l2_validation"))
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        MPLCONFIGDIR="/scratch/matplotlib",
        PYTHONDONTWRITEBYTECODE="1",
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
            prefix + "input-config-sha256": hashlib.sha256(config.encode()).hexdigest(),
            prefix + "output-root": f"/mnt/projects/{PROJECT_DIR}/input",
        },
        REQUESTS,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", PROTECTED, "e257-protected-stage", *command],
            source_sha,
            "/scratch/e257",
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
        {"name": "results", "mountPath": mount, "subPath": source, "readOnly": True}
        for mount, source in SOURCE_MOUNTS
    ] + [
        {"name": "results", "mountPath": ROOT_MOUNT, "subPath": PROJECT_DIR},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-output", type=Path, required=True)
    parser.add_argument("--membership-proof", type=Path)
    args = parser.parse_args()
    job = render(args.membership_proof)
    os.umask(0o077)
    with args.job_output.open("x", encoding="utf-8") as output:
        json.dump(job, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
