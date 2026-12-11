"""Render the E572-E598 slide-mean variant CPU Job locally for review. Never submits it.

One Job runs six cards with one worker. It streams the published E563 H-optimus-1
residual90 train and validation bags once from MLflow (for E572) and reads the
saved E563 output directory read-only, verifying each artifact against the E563
manifest, whose SHA-256 is pinned from the committed E563 aggregate. The aggregate
JSON goes to stdout. The payload carries only the modules the worker imports,
which keeps it below the environment-variable limit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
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
from scripts.ml.run_e572_e598_h1_slide_mean_variants import (
    AGGREGATE,
    CARDS,
    COHORTS,
    DRAWS,
    H1,
    MANIFEST,
    POOLED,
    PREDICTIONS,
    SEED,
    V2,
)


JOB = "mammaprint-e572-e598-h1-slide-mean-variants-20261211"
ENTRY = "scripts.ml.run_e572_e598_h1_slide_mean_variants"
OUTPUT = (
    "outputs/experiment-overview/evidence/e572-e598-h1-slide-mean-variants.job.json"
)
WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
E563_INPUT = "/fit-input/e563"
E563_FILES = (MANIFEST, POOLED[H1], POOLED[V2], PREDICTIONS, AGGREGATE)
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
RESOURCES = {"cpu": "4", "memory": "8Gi"}
PAYLOAD_LIMIT = 120 * 1024
# The worker's repository imports (checked by the tests), not the full E85 package.
SOURCES = (
    "ml/__init__.py",
    "ml/ridge_screening.py",
    "preprocessing/__init__.py",
    "preprocessing/slide_statistics.py",
    "scripts/ml/fit_magnification_mask_screen.py",
    "scripts/ml/magnification_mask_policies.py",
    "scripts/ml/pool_magnification_masks.py",
    "scripts/ml/record_families.py",
    "scripts/ml/run_l1_mask_pool_ridge.py",
    ENTRY.replace(".", "/") + ".py",
)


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
            "bootstrap_draw_sha256": recorded["cohorts"][cohort][
                "bootstrap_draw_sha256"
            ],
            **{
                arm: {
                    key: recorded["cohorts"][cohort]["arm_metrics"][arm][key]
                    for key in ("auroc", "index_mae")
                }
                for arm in (H1, V2)
            },
        }
        for cohort in COHORTS
    }


def render():
    source = (ROOT / WITNESS).read_bytes()
    recorded = json.loads(source)
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    config["cards"] = list(CARDS)
    config["e563"] = {
        "directory": E563_INPUT,
        "manifest_sha256": recorded["manifest_sha256"],
        "head_sha256": recorded["head_sha256"],
    }
    config["witnesses"] = witnesses(recorded)
    uris, _ = card_uris(H1)
    inventory = recorded["archive_inputs"][H1]
    if uris != {scope: item["uri"] for scope, item in inventory.items()}:
        raise ValueError("The published H1 card differs from the E563 input")
    config["archive"] = {"uris": uris, "inventory": inventory}
    config_text = json.dumps(config, sort_keys=True)
    payload, archive_sha = _package_payload(SOURCES, config_text)
    if len(payload) >= PAYLOAD_LIMIT:
        raise ValueError("Worker payload is too large for one environment variable")
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        ("python", "-m", ENTRY, "--config", CONFIG_NAME, "--scratch", SCRATCH)
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/e572-e598.private.stderr; then '
        "printf '%s\\n' 'E572-E598 slide-mean variant worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings(RESOURCES["cpu"], payload, mlflow=True)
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
            PREFIX
            + "scope": "e572-e598-h1-l1-cm5-residual90-slide-mean-variants-development-only",
            PREFIX + "experiments": ",".join(CARDS),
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
        "e572-e598-slide-mean-variants",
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
            for name in E563_FILES
        ]
        + [{"name": "scratch", "mountPath": "/scratch"}]
    )
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        type=Path,
        nargs="?",
        const=ROOT / OUTPUT,
        help=f"Write the manifest (default path {OUTPUT})",
    )
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
