"""Render the E587 metric-panel CPU Job locally for submission review. Never submits it.

The Job reads the saved E563 predictions, aggregate and manifest from their PVC
output root, read-only, with the pinned roster and mapping, and writes a new
output directory beside them. The E563 witnesses it must replay come from the
evidence aggregate in this repository.
"""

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
from scripts.ml.run_e587_h1_metric_panel import (
    ARMS,
    CONTRAST,
    E563_ARTIFACTS,
    E563_MANIFEST_SHA256,
    REPLAY_CONTRAST,
    REPLAY_COUNTS,
    REPLAY_VALUES,
)


JOB = "mammaprint-e587-h1-metric-panel-20261211"
ENTRY = "scripts.ml.run_e587_h1_metric_panel"
WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
PREFIX = "mammaprint.rationai.org/"
E563_INPUT = "/fit-input/e563"
# Card witnesses (E587 record) that the evidence aggregate must carry for H1.
CARD = {
    "grouped_oof_1428": {
        "wrong_signs": 333,
        "strong_high_risk_eligible": 246,
        "strong_high_risk_misses": 25,
        "strong_low_risk_eligible": 187,
        "strong_low_risk_flags": 13,
    },
    "validation_304": {
        "wrong_signs": 65,
        "strong_high_risk_eligible": 53,
        "strong_high_risk_misses": 3,
    },
}


def expected_witnesses(recorded):
    """The E563 values the worker replays, taken from the evidence aggregate."""
    if recorded["manifest_sha256"] != E563_MANIFEST_SHA256:
        raise ValueError("The E563 evidence aggregate names another manifest")
    expected = {}
    for cohort, result in recorded["cohorts"].items():
        metrics = result["arm_metrics"]
        if any(metrics[ARMS[0]][key] != value for key, value in CARD[cohort].items()):
            raise ValueError(f"The E563 evidence differs from the E587 card ({cohort})")
        expected[cohort] = {
            "bootstrap_draw_sha256": result["bootstrap_draw_sha256"],
            "arm_metrics": {
                arm: {
                    key: metrics[arm][key] for key in (*REPLAY_VALUES, *REPLAY_COUNTS)
                }
                for arm in ARMS
            },
            "contrast": {
                key: result["contrasts"][CONTRAST][key] for key in REPLAY_CONTRAST
            },
        }
    return expected


def render():
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    source = (ROOT / WITNESS).read_bytes()
    recorded = json.loads(source)
    names = {"manifest": "manifest.json", **E563_ARTIFACTS}
    config["e563"] = {
        key: {"path": f"{E563_INPUT}/{name}"} for key, name in names.items()
    }
    config["e563"]["manifest"]["sha256"] = recorded["manifest_sha256"]
    config["expected"] = expected_witnesses(recorded)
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
    command.extend(
        (
            "python",
            "-m",
            ENTRY,
            "--config",
            CONFIG_NAME,
            "--output",
            f"/fit-output/{JOB}",
        )
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/e587.private.stderr; then '
        "printf '%s\\n' 'E587 metric panel worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings("2", payload, mlflow=False)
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
            + "scope": "e587-h1-residual90-metric-panel-frozen-e563-development-only",
            PREFIX + "e563-aggregate-sha256": hashlib.sha256(source).hexdigest(),
            PREFIX + "e563-manifest-sha256": recorded["manifest_sha256"],
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
            PREFIX + "output": "aggregate-json-stdout-and-output-root",
        },
        {"cpu": "2", "memory": "4Gi"},
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command],
            archive_sha,
            "/scratch/artifacts",
        ),
        None,
        "e587-h1-metric-panel",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = (
        [
            {
                "name": "results",
                "mountPath": f"/fit-input/{filename}",
                "subPath": source_path,
                "readOnly": True,
            }
            for filename, source_path, _ in inputs.values()
        ]
        + [
            {
                "name": "results",
                "mountPath": f"{E563_INPUT}/{name}",
                "subPath": f"{PROJECT}/{E563_JOB}/{name}",
                "readOnly": True,
            }
            for name in names.values()
        ]
        + [
            {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
            {"name": "scratch", "mountPath": "/scratch"},
        ]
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
