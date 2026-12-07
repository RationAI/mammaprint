"""Render the CPU-only paired L2 cached-mean timing Job."""

import json

from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


JOB = "mammaprint-e517-l2-cached-mean-20261207"
ENTRY = "scripts.ml.benchmark_l2_cached_means"
INPUTS = {
    "roster": (
        "mammaprint/magnification-mask-screen/20261204/report/roster.csv",
        "/inputs/roster.csv",
        "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54",
    ),
    "mapping": (
        "mammaprint/data_mapping.csv",
        "/inputs/data_mapping.csv",
        "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286",
    ),
}
AUGMENTED = "mammaprint/l2-augmentation-v1/outputs/stain-rotation/production/embeddings"
CPU_TORCH_WHEEL = (
    "https://download-r2.pytorch.org/whl/cpu/"
    "torch-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
    "#sha256=f82e2ae20c1545bb03997d1cc3143d94e14b800038669ee1aca45808a9acc338"
)


def render():
    config = {
        name: {"path": mount, "sha256": sha} for name, (_, mount, sha) in INPUTS.items()
    }
    config["augmented"] = "/inputs/augmented"
    payload, digest = _package_payload(
        (ENTRY.replace(".", "/") + ".py",), json.dumps(config, sort_keys=True)
    )
    worker = [
        "uv",
        "run",
        "--no-project",
        "--python",
        "3.12",
        "--with",
        "numpy==2.4.4",
        "--with",
        "pandas==2.3.3",
        "--with",
        "pyarrow==23.0.1",
        "--with",
        f"torch @ {CPU_TORCH_WHEEL}",
        "python",
        "-m",
        ENTRY,
        "--config",
        CONFIG_NAME,
        "--scratch",
        "/scratch/data",
    ]
    settings = _cpu_settings("2", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    prefix = "mammaprint.rationai.org/"
    limits = {"cpu": "4", "memory": "12Gi", "ephemeral-storage": "36Gi"}
    job = _cpu_manifest(
        JOB,
        {
            prefix + "target-context": CONTEXT,
            prefix
            + "scope": "paired-training-loop-pilot-train-and-archived-validation",
            prefix + "source-payload-sha256": digest,
            prefix + "output-file": "/scratch/data/aggregate.json",
        },
        limits,
        settings,
        _worker_bootstrap(worker, digest, "/scratch/data"),
        "32Gi",
        "benchmark",
    )
    job["spec"]["activeDeadlineSeconds"] = 7200
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {"name": "results", "mountPath": mount, "subPath": source, "readOnly": True}
        for source, mount, _ in INPUTS.values()
    ] + [
        {
            "name": "results",
            "mountPath": config["augmented"],
            "subPath": AUGMENTED,
            "readOnly": True,
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
