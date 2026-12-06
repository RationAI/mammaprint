"""Render the four-arm L1 CM5 encoder fusion job from the frozen E90 inputs."""

import json

from scripts.ml.render_e85_e86_storage_local_fit import (
    LIMITS,
    MAPPING_SHA256,
    PACKAGE,
    PROJECT,
    REQUESTS,
    RUNTIME,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


JOB_NAME = "mammaprint-l1-cm5-encoder-fusion-20261206"
OUTPUT_NAME = "20261206-l1-cm5-encoder-fusion"
POOL = f"{PROJECT}/20261205-e90-l1-optimus-cm5-split-pool"
FILES = {
    "reference_roster": (
        "roster.csv",
        f"{PROJECT}/20261204/report/roster.csv",
        "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54",
    ),
    "data_mapping": ("data_mapping.csv", "mammaprint/data_mapping.csv", MAPPING_SHA256),
    "pool": (
        "pooled.npz",
        f"{POOL}/pooled.npz",
        "d7590898e865635d6031d0f670cb04cc354d9373b8e46edc51bff7159b80cfb2",
    ),
    "pool_manifest": (
        "manifest.json",
        f"{POOL}/manifest.json",
        "69eb995e91a028ed125b11e2e3b73c094da67d1fa73b0b41b2ca0d2ebeffbc0d",
    ),
}
MODULE = "scripts.ml.fit_l1_cm5_encoder_fusion"


def render():
    pins = {
        name: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for name, (filename, _, checksum) in FILES.items()
    }
    config = {name: pins[name] for name in ("reference_roster", "data_mapping")}
    config["cm5_pool"] = {name: pins[name] for name in ("pool", "pool_manifest")}
    sources = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        MODULE.replace(".", "/") + ".py",
    )
    payload, archive_sha = _package_payload(sources, json.dumps(config, sort_keys=True))
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in RUNTIME:
        worker.extend(("--with", requirement))
    worker.extend(
        (
            "python",
            "-m",
            MODULE,
            "--config",
            CONFIG_NAME,
            "--output",
            f"/fit-output/{OUTPUT_NAME}",
        )
    )
    settings = _cpu_settings("4", payload, mlflow=False)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
    )
    job = _cpu_manifest(
        JOB_NAME,
        {
            "mammaprint.rationai.org/target-context": CONTEXT,
            "mammaprint.rationai.org/source-payload-sha256": archive_sha,
            "mammaprint.rationai.org/output-root": f"/mnt/projects/{PROJECT}/{OUTPUT_NAME}",
            "mammaprint.rationai.org/scope": "original-training-oof-only",
        },
        REQUESTS,
        settings,
        _worker_bootstrap(worker, archive_sha, "/scratch/fit"),
        None,
        "encoder-fusion",
        resource_limits=LIMITS,
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": path,
            "readOnly": True,
        }
        for filename, path, _ in FILES.values()
    ] + [
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
