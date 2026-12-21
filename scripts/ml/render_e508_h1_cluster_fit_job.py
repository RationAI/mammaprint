"""Render the protected E508 nested fit from verified input digests."""

import argparse
import json
import os
import re
from pathlib import Path

from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_e508_h1_cluster_ridge import TARGET_SHA256
from scripts.ml.render_e508_h1_cluster_features_job import OUTPUT_NAME as CACHE_NAME
from scripts.ml.render_e508_h1_cluster_features_job import WORKER_SOURCES
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES, PROJECT
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    REQUIREMENTS,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


JOB_NAME = "mammaprint-e508-h1-cm5-cluster-fit-20261207"
FIT_ROOT = f"{PROJECT}/20261207-e508-h1-cm5-cluster-fit"
MODULE = "scripts.ml.fit_e508_h1_cluster_ridge"
FEATURE_FILES = ("reference_roster", "pool", "pool_manifest")
PROTECTED = r"""umask 077
if [[ ! -d /fit-output || -L /fit-output || ! -O /fit-output ||
      $(stat -c '%a' /fit-output) != 700 ]]; then
    printf '%s\n' 'E508 protected output mount is unavailable' >&2
    exit 1
fi
if ! (set -o noclobber; "$@" </dev/null >/fit-output/worker.private.log 2>&1); then
    printf '%s\n' 'E508 grouped training fit failed. See the protected log.' >&2
    exit 1
fi
read -r digest _ < <(sha256sum /fit-output/result/aggregate.json)
printf '{"status":"e508_training_oof_complete","aggregate_sha256":"%s"}\n' "$digest"
"""


def render(cache_sha, e503_sha, witness_sha):
    if not all(re.fullmatch(r"[0-9a-f]{64}", value) for value in (cache_sha, e503_sha, witness_sha)):
        raise ValueError("Supply the verified cache, E503 manifest and training witness digests")
    mounts = {
        f"/fit-input/{FILES[name][0]}": (FILES[name][1], True)
        for name in FEATURE_FILES
    } | {
        "/cache": (f"{PROJECT}/{CACHE_NAME}", True),
        "/fit-input/targets.npy": (f"{FIT_ROOT}/inputs/training-targets.private.npy", True),
        "/fit-input/e503-oof.npz": (f"{FIT_ROOT}/inputs/e503-training-oof.private.npz", True),
        "/fit-output": (f"{FIT_ROOT}/output", False),
    }
    pins = {
        name: {"path": f"/fit-input/{FILES[name][0]}", "sha256": FILES[name][2]}
        for name in FEATURE_FILES
    } | {
        "cache_manifest": {"path": "/cache/manifest.json", "sha256": cache_sha},
        "e503_manifest_sha256": e503_sha,
        "targets": {"path": "/fit-input/targets.npy", "sha256": TARGET_SHA256},
        "reference_witness": {"path": "/fit-input/e503-oof.npz", "sha256": witness_sha},
    }
    package = tuple(dict.fromkeys((
        *WORKER_SOURCES,
        "ml/__init__.py",
        "ml/ridge_screening.py",
        "scripts/ml/e153_training_attestation.py",
        "scripts/ml/fit_e147_cluster_conditional_ridge.py",
        "scripts/ml/fit_magnification_mask_screen.py",
        MODULE.replace(".", "/") + ".py",
    )))
    payload, source_sha = _package_payload(package, json.dumps(pins, sort_keys=True))
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in (*REQUIREMENTS, "threadpoolctl==3.6.0"):
        worker.extend(("--with", requirement))
    worker.extend(("python", "-m", MODULE, "fit", "--config", CONFIG_NAME, "--output", "/fit-output/result"))
    settings = _cpu_settings("4", payload, mlflow=False)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="20261205",
    )
    prefix = "mammaprint.rationai.org/"
    resources = {"cpu": "4", "memory": "6Gi"}
    job = _cpu_manifest(
        JOB_NAME,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": "original-training-grouped-oof-only",
            prefix + "source-payload-sha256": source_sha,
            prefix + "feature-manifest-sha256": cache_sha,
            prefix + "e503-reference-manifest-sha256": e503_sha,
            prefix + "e503-training-witness-sha256": witness_sha,
            prefix + "output-root": f"/mnt/projects/{FIT_ROOT}/output",
        },
        resources | {"ephemeral-storage": "4Gi"},
        settings,
        _worker_bootstrap(["/bin/bash", "-c", PROTECTED, "e508-protected-fit", *worker], source_sha, "/scratch/fit"),
        None,
        "e508-h1-cm5-cluster-fit",
        resource_limits=resources,
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {"name": "results", "mountPath": path, "subPath": source, "readOnly": read_only}
        for path, (source, read_only) in mounts.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-manifest-sha256", required=True)
    parser.add_argument("--e503-manifest-sha256", required=True)
    parser.add_argument("--reference-witness", type=Path, required=True)
    parser.add_argument("--job-output", type=Path, required=True)
    args = parser.parse_args()
    job = render(args.cache_manifest_sha256, args.e503_manifest_sha256, file_digest(args.reference_witness))
    with args.job_output.open("x", encoding="utf-8") as stream:
        json.dump(job, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
