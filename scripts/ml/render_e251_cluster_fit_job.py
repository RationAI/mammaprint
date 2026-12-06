"""Render the conditional CPU Job for E147's grouped training-only comparison."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    IMAGE,
    NAMESPACE,
    REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e251_cluster_fit import (
    E153_ATTESTATION_SHA,
    PARTITION_SHA,
    TARGET_SHA,
    checked_receipt,
    digest_file,
)


NAME = "mammaprint-e251-l2-cm5-cluster-ridge-20261206"
STAGE = "e251-l2-cm5-nested-cluster-ridge"
PROJECT = "mammaprint/magnification-mask-screen"
BASELINE = f"{PROJECT}/20261204"
CACHE_SUBPATH = f"{PROJECT}/20261205-e151-l2-cm5-cluster-features"
FIT_SUBPATH = f"{PROJECT}/20261206-e251-l2-cm5-cluster-ridge"
PARTITION_LOCK = "outputs/mask-error-driven-loop-20261205/e151-training-stage-pool/partition-lock.json"
ATTESTATION = (
    "outputs/mask-error-driven-loop-20261205/e153-e130-training-attestation.json"
)
LAUNCHER = "scripts.ml.run_e251_cluster_fit"
LIMITS = {"cpu": "4", "memory": "6Gi"}
REQUESTS = LIMITS | {"ephemeral-storage": "4Gi"}
RUNTIME = (*REQUIREMENTS, "threadpoolctl==3.6.0")
PACKAGE = (
    "ml/__init__.py",
    "ml/ridge_screening.py",
    "preprocessing/__init__.py",
    "preprocessing/slide_statistics.py",
    "scripts/ml/e147_cluster_feature_contract.py",
    "scripts/ml/e153_training_attestation.py",
    "scripts/ml/fit_e147_cluster_conditional_ridge.py",
    "scripts/ml/fit_magnification_mask_screen.py",
    "scripts/ml/magnification_mask_policies.py",
    "scripts/ml/record_families.py",
    "scripts/ml/run_e251_cluster_fit.py",
    PARTITION_LOCK,
    ATTESTATION,
)
MOUNTS = (
    ("/e251-roster.csv", f"{BASELINE}/report/roster.csv", True),
    ("/e251-original-pool.npz", f"{BASELINE}/l2/pooled.npz", True),
    ("/e251-e151-cache", CACHE_SUBPATH, True),
    ("/e251-targets", f"{FIT_SUBPATH}/targets", True),
    ("/e251-output", f"{FIT_SUBPATH}/output", False),
)

PROTECTED = r"""umask 077
if [[ ! -d /e251-output || -L /e251-output || ! -O /e251-output ||
      $(stat -c '%a' /e251-output) != 700 ]]; then
    printf '%s\n' 'E251 protected output mount is unavailable' >&2
    exit 1
fi
if ! (set -o noclobber; "$@" </dev/null >/e251-output/worker.private.log 2>&1); then
    printf '%s\n' 'E251 grouped training fit failed; see protected log' >&2
    exit 1
fi
if [[ ! -f /e251-output/fit.json || -L /e251-output/fit.json ]]; then
    printf '%s\n' 'E251 protected fit receipt is unavailable' >&2
    exit 1
fi
read -r digest _ < <(sha256sum /e251-output/fit.json)
printf '{"status":"training_grouped_oof_complete","fit_sha256":"%s"}\n' "$digest"
"""


def proposal():
    return {
        "kind": "local_proposal_not_a_kubernetes_resource",
        "job_name": NAME,
        "context": CONTEXT,
        "namespace": NAMESPACE,
        "image": IMAGE,
        "pvc": "projects-rw",
        "mounts": [
            {
                "container": mount,
                "project_source": f"/mnt/projects/{src}",
                "read_only": ro,
            }
            for mount, src, ro in MOUNTS
        ],
        "requests": REQUESTS,
        "limits": LIMITS,
        "runtime_deadline": None,
        "storage_limit": None,
        "scope": "training_grouped_oof_only",
        "training_rows": 1428,
        "feature_dictionaries": 15,
        "partition_lock_sha256": PARTITION_SHA,
        "e153_attestation_sha256": E153_ATTESTATION_SHA,
        "training_target_sha256": TARGET_SHA,
        "cluster_stage_verified": False,
        "real_e151_completion_digest_available": False,
    }


def render(preflight):
    receipt = checked_receipt(preflight)
    digest_file(ROOT / PARTITION_LOCK, PARTITION_SHA)
    digest_file(ROOT / ATTESTATION, E153_ATTESTATION_SHA)
    content = json.dumps(receipt, sort_keys=True)
    payload, source_sha = _package_payload(PACKAGE, content)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for package in RUNTIME:
        command.extend(("--with", package))
    command.extend(
        (
            "python",
            "-m",
            LAUNCHER,
            "fit",
            "--roster",
            MOUNTS[0][0],
            "--pool",
            MOUNTS[1][0],
            "--cache",
            MOUNTS[2][0],
            "--labels-dir",
            MOUNTS[3][0],
            "--output",
            MOUNTS[4][0],
            "--attestation",
            ATTESTATION,
            "--partition-lock",
            PARTITION_LOCK,
            "--preflight",
            CONFIG_NAME,
        )
    )
    settings = _cpu_settings("4", payload, mlflow=False)
    settings.update(
        PYTHONHASHSEED="20261205",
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
            prefix + "input-config-sha256": hashlib.sha256(
                content.encode()
            ).hexdigest(),
            prefix + "e151-completion-sha256": receipt["e151_completion_sha256"],
            prefix + "feature-manifest-sha256": receipt["feature_manifest_sha256"],
            prefix + "output-root": f"/mnt/projects/{FIT_SUBPATH}/output",
        },
        REQUESTS,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", PROTECTED, "e251-protected-fit", *command],
            source_sha,
            "/scratch/e251",
        ),
        None,
        "e251-nested-cluster-ridge",
        resource_limits=LIMITS,
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {"name": "results", "mountPath": mount, "subPath": src, "readOnly": read_only}
        for mount, src, read_only in MOUNTS
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--proposal", action="store_true")
    mode.add_argument("--preflight-receipt", type=Path)
    args = parser.parse_args()
    value = proposal() if args.proposal else render(args.preflight_receipt)
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
