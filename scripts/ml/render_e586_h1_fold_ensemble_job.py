"""Render the E586 fold-ensemble CPU Job locally for submission review. Never submits it.

The Job reads the saved E563 output directory read-only, verifies each artifact
against the E563 manifest, whose SHA-256 is pinned from the committed E563
aggregate, and prints the E586 aggregate JSON to stdout.
"""

from __future__ import annotations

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
    POOL_REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e586_h1_fold_ensemble import (
    ARM,
    ARTIFACTS,
    COHORTS,
    DRAWS,
    MANIFEST,
    SEED,
)


JOB = "mammaprint-e586-h1-fold-ensemble-20261211"
ENTRY = "scripts.ml.run_e586_h1_fold_ensemble"
WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
E563_INPUT = "/fit-input/e563"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
RESOURCES = {"cpu": "4", "memory": "4Gi"}


def witnesses(recorded):
    if (
        recorded["experiment"] != "E563"
        or recorded["paired_family_bootstrap_draws"] != DRAWS
        or recorded["paired_family_bootstrap_seed"] != SEED
        or recorded["test_inputs"] != []
    ):
        raise ValueError("The committed E563 aggregate is not the expected baseline")
    return {
        cohort: {
            "auroc": recorded["cohorts"][cohort]["arm_metrics"][ARM]["auroc"],
            "index_mae": recorded["cohorts"][cohort]["arm_metrics"][ARM]["index_mae"],
            "bootstrap_draw_sha256": recorded["cohorts"][cohort][
                "bootstrap_draw_sha256"
            ],
        }
        for cohort in COHORTS
    }


def render():
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    source = (ROOT / WITNESS).read_bytes()
    recorded = json.loads(source)
    config["e563"] = {
        "directory": E563_INPUT,
        "manifest_sha256": recorded["manifest_sha256"],
        "head_sha256": recorded["head_sha256"],
    }
    config["witnesses"] = witnesses(recorded)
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
    command.extend(("python", "-m", ENTRY, "--config", CONFIG_NAME))
    protected = (
        'if ! "$@" 2>/scratch/worker/e586.private.stderr; then '
        "printf '%s\\n' 'E586 fold-ensemble worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings(RESOURCES["cpu"], payload, mlflow=False)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    source_root = f"{PROJECT}/{E563_JOB}"
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX + "scope": "e586-h1-l1-cm5-residual90-fold-ensemble-development-only",
            PREFIX + "prerequisite-jobs": "E563",
            PREFIX + "e563-output-root": f"/mnt/projects/{source_root}",
            PREFIX + "e563-aggregate-sha256": hashlib.sha256(source).hexdigest(),
            PREFIX + "e563-manifest-sha256": recorded["manifest_sha256"],
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "output": "aggregate-json-stdout",
        },
        RESOURCES,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH
        ),
        None,
        "e586-h1-fold-ensemble",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = (
        [
            {
                "name": "results",
                "mountPath": f"/fit-input/{filename}",
                "subPath": path,
                "readOnly": True,
            }
            for filename, path, _ in inputs.values()
        ]
        + [
            {
                "name": "results",
                "mountPath": f"{E563_INPUT}/{name}",
                "subPath": f"{source_root}/{name}",
                "readOnly": True,
            }
            for name in (MANIFEST, *ARTIFACTS)
        ]
        + [{"name": "scratch", "mountPath": "/scratch"}]
    )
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
