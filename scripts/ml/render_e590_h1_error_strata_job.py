"""Render the E590 error-strata CPU Job locally. Never submits it."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e590_h1_error_strata import (
    DRAWS,
    POOL_NAME,
    PREDICTIONS_NAME,
    SEED,
)


JOB = "mammaprint-e590-h1-error-strata-20261211"
ENTRY = "scripts.ml.run_e590_h1_error_strata"
WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
E563_OUTPUT = f"{PROJECT}/{E563_JOB}"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
RESOURCES = {"cpu": "2", "memory": "4Gi"}


def render():
    source = (ROOT / WITNESS).read_bytes()
    recorded = json.loads(source)
    if (
        recorded["experiment"] != "E563"
        or recorded["paired_family_bootstrap_draws"] != DRAWS
        or recorded["paired_family_bootstrap_seed"] != SEED
        or recorded["test_inputs"] != []
    ):
        raise ValueError("The E563 aggregate does not match the E590 bootstrap scheme")
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    inputs["e563_manifest"] = (
        "e563-manifest.json",
        f"{E563_OUTPUT}/manifest.json",
        recorded["manifest_sha256"],
    )
    # The npz digests are read from the verified manifest inside the Job.
    inputs["e563_predictions"] = (
        "e563-" + PREDICTIONS_NAME,
        f"{E563_OUTPUT}/{PREDICTIONS_NAME}",
        None,
    )
    inputs["e563_pool"] = ("e563-" + POOL_NAME, f"{E563_OUTPUT}/{POOL_NAME}", None)
    pins = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    config = {
        "reference_roster": pins["reference_roster"],
        "data_mapping": pins["data_mapping"],
        "e563": {
            "manifest": pins["e563_manifest"],
            "predictions": {"path": pins["e563_predictions"]["path"]},
            "pool": {"path": pins["e563_pool"]["path"]},
        },
        "witness": {
            "manifest_sha256": recorded["manifest_sha256"],
            "head_sha256": recorded["head_sha256"],
            "residual90_tiles": recorded["matched_tile_sets"]["residual90_tiles"],
            "cohorts": recorded["cohorts"],
        },
    }
    config_text = json.dumps(config, sort_keys=True)
    paths = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/run_e563_h1_residual90_ridge.py",
        ENTRY.replace(".", "/") + ".py",
    )
    payload, archive_sha = _package_payload(paths, config_text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys(RUNTIME):
        command.extend(("--with", requirement))
    command.extend(("python", "-m", ENTRY, "--config", CONFIG_NAME))
    protected = (
        'if ! "$@" 2>/scratch/worker/e590.private.stderr; then '
        "printf '%s\\n' 'E590 error-strata worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings(RESOURCES["cpu"], payload, mlflow=False)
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
            PREFIX + "scope": "e590-h1-l1-cm5-residual90-error-strata-development-only",
            PREFIX + "e563-aggregate-sha256": hashlib.sha256(source).hexdigest(),
            PREFIX + "e563-manifest-sha256": recorded["manifest_sha256"],
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "prerequisite-jobs": "E563",
            PREFIX + "output": "aggregate-json-stdout",
        },
        RESOURCES,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH
        ),
        None,
        "e590-error-strata",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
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
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="Write the manifest to this path")
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
