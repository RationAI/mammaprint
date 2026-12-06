"""Render exact CPU Jobs for the four reviewed Optimus split publications."""

from __future__ import annotations

import argparse
import hashlib
import json

from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


ARMS = ("h0_cm5", "h1_cm5", "h0_tissue", "h1_tissue")
LOCK = "outputs/mask-error-driven-loop-20261205/optimus-benchmark/split-publication-input-lock.json"
LOCK_SHA = "869840d367c4b1cfd5ba6740ccc1d337e34d17e8d90f0a1493911fae7ccea996"
WORKER = "scripts.preprocessing.publish_optimus_splits"
WORKER_FILES = (
    "preprocessing/__init__.py",
    "preprocessing/slide_statistics.py",
    "scripts/ml/magnification_mask_policies.py",
    "scripts/preprocessing/publish_optimus_splits.py",
)
REQUIREMENTS = (
    "mlflow==3.10.1",
    "numpy==2.4.4",
    "pyarrow==23.0.1",
    "pyyaml==6.0.3",
)
MAPPING = "/study/data_mapping.csv"
ROSTER = "/study/magnification-mask-screen/20261204/report/roster.csv"
PROJECT_ROOT = "/mnt/projects/mammaprint/magnification-mask-screen"


def render(arm, *, http_timeout_retry=False):
    source = (ROOT / LOCK).read_bytes()
    lock_sha = hashlib.sha256(source).hexdigest()
    if lock_sha != LOCK_SHA:
        raise ValueError("Reviewed publication input lock changed")
    lock = json.loads(source)
    if arm not in ARMS or set(lock["cards"]) != set(ARMS):
        raise ValueError("Split job requires a reviewed Optimus archive")
    if http_timeout_retry and arm != "h1_tissue":
        raise ValueError(
            "The bootstrap timeout retry is restricted to H-optimus-1 tissue"
        )
    card = lock["cards"][arm]
    payload, payload_hash = _package_payload(WORKER_FILES, source.decode("utf-8"))
    scope = arm.replace("_", "-")
    output = f"20261205-optimus-split-{scope}"
    scratch = f"/scratch/optimus-split-{scope}"
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in REQUIREMENTS:
        worker.extend(("--with", requirement))
    worker.extend(
        (
            "python",
            "-m",
            WORKER,
            "--arm",
            arm,
            "--lock",
            CONFIG_NAME,
            "--lock-sha256",
            lock_sha,
            "--mapping",
            MAPPING,
            "--roster",
            ROSTER,
            "--scratch",
            scratch,
            "--output",
            f"/split-output/{output}",
        )
    )
    settings = _cpu_settings("1", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    prefix = "mammaprint.rationai.org/"
    limits = {"cpu": "2", "memory": "4Gi"}
    job_name = f"mammaprint-optimus-split-{scope}-20261205"
    if http_timeout_retry:
        job_name += "-r1"
    manifest = _cpu_manifest(
        job_name,
        {
            prefix + "target-context": CONTEXT,
            prefix + "stage": "optimus-split-publication",
            prefix + "source-uri": card["source_uri"],
            prefix + "card-git-commit": lock["card_commit"],
            prefix + "split-input-lock-sha256": lock_sha,
            prefix + "source-payload-sha256": payload_hash,
            prefix + "output-root": f"{PROJECT_ROOT}/{output}",
        },
        limits | {"ephemeral-storage": "4Gi"},
        settings,
        _worker_bootstrap(
            worker, payload_hash, scratch, (MAPPING, lock["mapping_sha256"])
        ),
        None,
        "optimus-split-publication",
        resource_limits=limits,
    )
    container = manifest["spec"]["template"]["spec"]["containers"][0]
    if http_timeout_retry:
        container["env"].append({"name": "UV_HTTP_TIMEOUT", "value": "120"})
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": "/study",
            "subPath": "mammaprint",
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": "/split-output",
            "subPath": "mammaprint/magnification-mask-screen",
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument(
        "--http-timeout-retry",
        action="store_true",
        help="Render the exact H-optimus-1 tissue bootstrap retry",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            render(args.arm, http_timeout_retry=args.http_timeout_retry), indent=2
        )
    )


if __name__ == "__main__":
    main()
