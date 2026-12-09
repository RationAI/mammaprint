"""Render the L2 mask threshold Job locally."""

import hashlib
import json

from scripts.ml.render_magnification_mask_screen_jobs import (
    COMMON,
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


JOB_NAME = "mammaprint-l2-mask-threshold-cartesian-20261209"
OUTPUT = "/results/l2-threshold-cartesian-20261209"
CONFIG = "configs/sweeps/l2_mask_thresholds.json"
ENTRY = "scripts.ml.run_l2_mask_threshold_grid"
PROJECT = "mammaprint/magnification-mask-screen"


def render():
    return render_threshold_job(
        (ROOT / CONFIG).read_text(encoding="utf-8"), JOB_NAME, OUTPUT, 8, "32Gi"
    )


def render_threshold_job(
    raw: str,
    name: str,
    output: str,
    cpus: int,
    memory: str,
    *,
    entry: str = ENTRY,
    extra_paths: tuple[str, ...] = (),
):
    config = json.loads(raw)
    level = config.get("level", 2)
    paths = (
        *COMMON,
        "scripts/ml/pool_magnification_masks.py",
        "scripts/ml/record_families.py",
        ENTRY.replace(".", "/") + ".py",
        *extra_paths,
    )
    payload, archive_sha = _package_payload(paths, raw)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in (*REQUIREMENTS, *POOL_REQUIREMENTS, "matplotlib==3.10.8"):
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            entry,
            "--config",
            CONFIG_NAME,
            "--output",
            output,
            "--scratch",
            "/scratch/artifacts",
            "--workers",
            str(cpus),
        )
    )
    settings = _cpu_settings(str(cpus), payload, mlflow=True)
    settings.update(
        XDG_CACHE_HOME="/scratch/.cache",
        MPLCONFIGDIR="/scratch/matplotlib",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    prefix = "mammaprint.rationai.org/"
    job = _cpu_manifest(
        name,
        {
            prefix + "target-context": CONTEXT,
            prefix + "experiment": config["experiment"],
            prefix + "scope": f"original-l{level}-train-and-archived-validation-only",
            prefix + "source-payload-sha256": archive_sha,
            prefix + "input-config-sha256": hashlib.sha256(raw.encode()).hexdigest(),
            prefix
            + "output-root": f"/mnt/projects/{PROJECT}/{output.rsplit('/', 1)[-1]}",
        },
        {"cpu": str(cpus), "memory": memory},
        settings,
        _worker_bootstrap(command, archive_sha, "/scratch/artifacts"),
        None,
        "threshold-grid",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    mounts = pod["containers"][0]["volumeMounts"]
    mounts[0]["subPath"] = PROJECT
    for mount_path, source in (
        (config["mapping_path"], "mammaprint/data_mapping.csv"),
        (config["reference_roster"]["path"], f"{PROJECT}/20261204/report/roster.csv"),
    ):
        mounts.append(
            {
                "name": "results",
                "mountPath": mount_path,
                "subPath": source,
                "readOnly": True,
            }
        )
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
