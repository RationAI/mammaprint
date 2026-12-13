"""Render the E613 tile-contribution and dictionary CPU Job locally. Never submits it."""

import argparse
import hashlib
import json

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
from scripts.ml.run_e565_h1_epithelial_weighting import (
    RESIDUAL_COORDINATES,
    RESIDUAL_TILES,
)
from scripts.ml.run_e613_h1_concept_contributions import ARM, METRICS


JOB = "mammaprint-e613-h1-concept-contributions-20261211"
ENTRY = "scripts.ml.run_e613_h1_concept_contributions"
WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
MANIFEST = "outputs/experiment-overview/evidence/e613-h1-concept-contributions.job.json"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
E563_ROOT = "/e563"
RESOURCES = {"cpu": "4", "memory": "16Gi"}


def input_config():
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    source = (ROOT / WITNESS).read_bytes()
    recorded = json.loads(source)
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
    config["residual_tiles"] = dict(RESIDUAL_TILES)
    config["residual_coordinates"] = dict(RESIDUAL_COORDINATES)
    if (
        sum(RESIDUAL_TILES.values())
        != recorded["matched_tile_sets"]["residual90_tiles"]
    ):
        raise ValueError("The residual90 tile witnesses disagree")
    return config, source


def render():
    config, source = input_config()
    recorded = json.loads(source)
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config_text = json.dumps(config, sort_keys=True)
    paths = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/run_e563_h1_residual90_ridge.py",
        ENTRY.replace(".", "/") + ".py",
    )
    payload, archive_sha = _package_payload(paths, config_text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            ENTRY,
            "--config",
            CONFIG_NAME,
            "--output",
            f"/fit-output/{JOB}",
            "--scratch",
            SCRATCH,
            "--threads",
            "4",
        )
    )
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX
            + "scope": "e613-h1-residual90-tile-contributions-train-validation-only",
            PREFIX + "e563-aggregate-sha256": hashlib.sha256(source).hexdigest(),
            PREFIX + "e563-manifest-sha256": recorded["manifest_sha256"],
            PREFIX + "e563-head-sha256": recorded["head_sha256"],
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
            PREFIX + "prerequisite-jobs": "E563",
        },
        RESOURCES,
        settings,
        _worker_bootstrap(command, archive_sha, SCRATCH),
        None,
        "e613-concept-contributions",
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
    parser.add_argument("--write", action="store_true", help=f"Write {MANIFEST}")
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        (ROOT / MANIFEST).write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
