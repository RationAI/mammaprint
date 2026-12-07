"""Render the CPU-only E512 replay Job."""

import json

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, PROJECT, RUNTIME
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONTEXT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


JOB_NAME = "mammaprint-e512-h1-mitosis-risk-cap-20261207"
MODULE = "scripts.ml.run_e512_protected_density"
OUTPUT = "20261207-e512-h1-mitosis-risk-cap.json"
SOURCES = (
    *PACKAGE,
    "scripts/ml/e147_cluster_feature_contract.py",
    "scripts/ml/e153_training_attestation.py",
    "scripts/ml/evaluate_e511_three_arm_endpoints.py",
    "scripts/ml/fit_optimus_l1_benchmark.py",
    "scripts/ml/run_e492_nested_optimus_mitosis.py",
    MODULE.replace(".", "/") + ".py",
)


def render():
    payload, source_sha = _package_payload(SOURCES, "{}")
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in RUNTIME:
        worker.extend(("--with", requirement))
    worker.extend(
        (
            "python",
            "-m",
            MODULE,
            "--e492-fit",
            "/e492-fit",
            "--e508-inputs",
            "/e508-inputs",
            "--output",
            f"/fit-output/{OUTPUT}",
        )
    )
    settings = _cpu_settings("1", payload, mlflow=False)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    prefix = "mammaprint.rationai.org/"
    resources = {"cpu": "1", "memory": "2Gi", "ephemeral-storage": "4Gi"}
    job = _cpu_manifest(
        JOB_NAME,
        {
            prefix + "target-context": CONTEXT,
            prefix + "scope": "original-training-grouped-oof-only",
            prefix + "source-payload-sha256": source_sha,
            prefix + "output-file": f"/mnt/projects/{PROJECT}/{OUTPUT}",
        },
        resources,
        settings,
        _worker_bootstrap(worker, source_sha, "/scratch/e512"),
        "4Gi",
        "e512-density-replay",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    inputs = {
        "/e492-fit": f"{PROJECT}/20261206-e492-nested-optimus-mitosis",
        "/e508-inputs": f"{PROJECT}/20261206-next-research/e508-fit/inputs",
    }
    container["volumeMounts"] = [
        {"name": "results", "subPath": src, "mountPath": dst, "readOnly": True}
        for dst, src in inputs.items()
    ] + [
        {"name": "results", "subPath": PROJECT, "mountPath": "/fit-output"},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
