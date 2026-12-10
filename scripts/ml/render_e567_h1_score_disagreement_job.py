"""Render the E567 matched-coverage audit CPU Job locally."""

import hashlib
import json

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import CARDS, card_uris
from scripts.ml.render_e564_residual90_cutoff_transfer_job import (
    WITNESS as E563_WITNESS,
)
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
from scripts.ml.run_e567_h1_score_disagreement import ARMS, BASELINE, H1


JOB = "mammaprint-e567-h1-score-disagreement-20261210"
ENTRY = "scripts.ml.run_e567_h1_score_disagreement"
WITNESS = "outputs/experiment-overview/evidence/e564-residual90-cutoff-transfer-aggregate-20261210.json"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
METRICS = (
    "auroc",
    "index_mae",
    "wrong_signs",
    "strong_high_risk_misses",
    "strong_low_risk_flags",
)


def render():
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    source = (ROOT / WITNESS).read_bytes()
    recorded = json.loads(source)
    baseline = json.loads((ROOT / E563_WITNESS).read_bytes())
    config["archives"] = {}
    for arm in CARDS:
        uris, _ = card_uris(arm)
        inventory = recorded["archive_inputs"][arm]
        if (
            uris != {scope: item["uri"] for scope, item in inventory.items()}
            or inventory != baseline["archive_inputs"][arm]
        ):
            raise ValueError(f"{arm} differs from the E563 and E564 pinned archive")
        config["archives"][arm] = {"uris": uris, "inventory": inventory}
    config["coverage"] = {
        split: {
            arm: {key: metrics[key] for key in ("tiles", "slides_with_tiles")}
            for arm, metrics in coverage.items()
            if arm in ARMS
        }
        for split, coverage in recorded["coverage"].items()
    }
    config["expected"] = {
        name: {
            arm: {key: result[H1]["metrics"][arm][key] for key in METRICS}
            for arm in ARMS
        }
        for name, result in recorded["cohorts"].items()
    }
    for cohort, expected in config["expected"].items():
        if any(
            expected[BASELINE][key]
            != baseline["cohorts"][cohort]["arm_metrics"][H1][key]
            for key in METRICS
        ):
            raise ValueError("The E564 H1 reference differs from E563")
    config_text = json.dumps(config, sort_keys=True)
    paths = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/run_e563_h1_residual90_ridge.py",
        "scripts/ml/run_e564_residual90_cutoff_transfer.py",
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
        'if ! "$@" 2>/scratch/worker/e567.private.stderr; then '
        "printf '%s\\n' 'E567 matched-coverage audit failed.' >&2; exit 1; fi"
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
            + "scope": "e567-h1-l1-cm5-residual90-matched-coverage-development-only",
            PREFIX + "e564-aggregate-sha256": hashlib.sha256(source).hexdigest(),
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
        "e567-score-disagreement",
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


if __name__ == "__main__":
    print(json.dumps(render(), indent=2))
