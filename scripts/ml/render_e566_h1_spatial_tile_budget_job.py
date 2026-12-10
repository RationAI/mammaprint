"""Render the H1 spatial tile budget CPU Job for exact submission review."""

import hashlib
import json

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, RUNTIME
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


JOB = "mammaprint-e566-h1-spatial-tile-budget-20261210"
ENTRY = "scripts.ml.run_e566_h1_spatial_tile_budget"
WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
CUSTODY = (
    "outputs/experiment-overview/evidence/h1-parse-residual90-aggregate-20261210.json"
)
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
ARM = "h1_residual90"


def render():
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    recorded = json.loads((ROOT / WITNESS).read_bytes())
    custody = json.loads((ROOT / CUSTODY).read_bytes())["custody"]
    uris, _ = card_uris(ARM)
    inventory = recorded["archive_inputs"][ARM]
    if uris != {scope: item["uri"] for scope, item in inventory.items()}:
        raise ValueError("The published H1 card differs from the E563 input")
    config["archive"] = {"uris": uris, "inventory": inventory}
    config["coordinates"] = {
        split: {
            "tiles": custody[split]["residual90_published_reference_tiles"],
            "sha256": custody[split]["shared_clean_coordinate_sets_sha256"],
        }
        for split in uris
    }
    config["baseline"] = {
        name: {
            metric: cohort["arm_metrics"][ARM][metric]
            for metric in ("auroc", "index_mae", "strong_high_risk_misses")
        }
        for name, cohort in recorded["cohorts"].items()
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
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        ("python", "-m", ENTRY, "--config", CONFIG_NAME, "--scratch", SCRATCH)
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/e566.private.stderr; then '
        "printf '%s\\n' 'E566 spatial tile budget worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    job = _cpu_manifest(
        JOB,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX
            + "scope": "e566-h1-l1-cm5-residual90-spatial-tile-budget-development-only",
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "output": "aggregate-json-stdout",
        },
        {"cpu": "4", "memory": "8Gi"},
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH
        ),
        None,
        "e566-spatial-tile-budget",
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
            "subPath": source,
            "readOnly": True,
        }
        for filename, source, _ in inputs.values()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
