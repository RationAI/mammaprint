"""Render the E575, E576 and E583 H1 residual90 tile CPU Jobs locally. Never submits them.

Each Job verifies the E563 output root (read-only), replays E563, streams the
published H-optimus-1 L1 CM5 residual90 train and validation bags from MLflow and
writes its private outputs under its own output root on the project volume.
"""

import argparse
import hashlib
import json

from scripts.ml.h1_tile_bag_common import ARM, METRICS
from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
from scripts.ml.render_e563_h1_residual90_ridge_job import card_uris
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
EVIDENCE = "outputs/experiment-overview/evidence"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
E563_ROOT = "/e563"
COMMON = "scripts/ml/h1_tile_bag_common.py"
# experiment: (short name, worker module, resources)
JOBS = {
    "E575": (
        "h1-slide-kmeans-pooling",
        "scripts.ml.run_e575_h1_slide_kmeans_pooling",
        {"cpu": "4", "memory": "8Gi"},
    ),
    "E576": (
        "h1-tile-ridge-quantile",
        "scripts.ml.run_e576_h1_tile_ridge_quantile",
        {"cpu": "4", "memory": "8Gi"},
    ),
    "E583": (
        "h1-risk-prototypes",
        "scripts.ml.run_e583_h1_risk_prototypes",
        {"cpu": "4", "memory": "8Gi"},
    ),
}


def job_name(experiment):
    return f"mammaprint-{experiment.lower()}-{JOBS[experiment][0]}-20261211"


def manifest_path(experiment):
    return f"{EVIDENCE}/{experiment.lower()}-{JOBS[experiment][0]}.job.json"


def base_config():
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    source = (ROOT / WITNESS).read_bytes()
    recorded = json.loads(source)
    if recorded["experiment"] != "E563" or recorded["test_inputs"] != []:
        raise ValueError("The committed E563 aggregate is not the expected baseline")
    uris, _ = card_uris(ARM)
    inventory = recorded["archive_inputs"][ARM]
    if uris != {scope: item["uri"] for scope, item in inventory.items()}:
        raise ValueError("The H1 residual90 card differs from the E563 archive")
    config["archive"] = {"uris": uris, "inventory": inventory}
    config["e563"] = {
        "root": E563_ROOT,
        "manifest_sha256": recorded["manifest_sha256"],
        "head_sha256": recorded["head_sha256"],
    }
    config["expected"] = {
        cohort: {
            **{key: result["arm_metrics"][ARM][key] for key in METRICS},
            "bootstrap_draw_sha256": result["bootstrap_draw_sha256"],
        }
        for cohort, result in recorded["cohorts"].items()
    }
    return inputs, config, source, recorded


def render(experiment):
    short, entry, resources = JOBS[experiment]
    name = job_name(experiment)
    if len(name) > 63:
        raise ValueError("Job name is too long")
    inputs, config, source, recorded = base_config()
    config_text = json.dumps(config, sort_keys=True)
    paths = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/run_e563_h1_residual90_ridge.py",
        COMMON,
        entry.replace(".", "/") + ".py",
    )
    # _package_payload refuses payloads above the 120 KiB environment limit.
    payload, archive_sha = _package_payload(paths, config_text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            entry,
            "--config",
            CONFIG_NAME,
            "--output",
            f"/fit-output/{name}",
            "--scratch",
            SCRATCH,
            "--threads",
            resources["cpu"],
        )
    )
    tag = experiment.lower()
    protected = (
        f'if ! "$@" 2>/scratch/worker/{tag}.private.stderr; then '
        f"printf '%s\\n' '{experiment} worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings(resources["cpu"], payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        name,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX + "scope": f"{tag}-{short}-train-validation-only",
            PREFIX + "e563-aggregate-sha256": hashlib.sha256(source).hexdigest(),
            PREFIX + "e563-manifest-sha256": recorded["manifest_sha256"],
            PREFIX + "e563-head-sha256": recorded["head_sha256"],
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{name}",
            PREFIX + "prerequisite-jobs": "E563",
        },
        resources,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, name, *command], archive_sha, SCRATCH
        ),
        None,
        f"{tag}-{short}",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": source_path,
            "readOnly": True,
        }
        for filename, source_path, _ in inputs.values()
    ] + [
        {
            "name": "results",
            "mountPath": E563_ROOT,
            "subPath": f"{PROJECT}/{E563_JOB}",
            "readOnly": True,
        },
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write the manifests")
    parser.add_argument("--experiment", choices=sorted(JOBS))
    args = parser.parse_args()
    for experiment in [args.experiment] if args.experiment else sorted(JOBS):
        text = json.dumps(render(experiment), indent=2) + "\n"
        if args.write:
            (ROOT / manifest_path(experiment)).write_text(text, encoding="utf-8")
        else:
            print(text, end="")


if __name__ == "__main__":
    main()
