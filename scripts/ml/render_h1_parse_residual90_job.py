"""Render the H1 and PARSE Residual90 CPU Job offline."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    POOL_REQUIREMENTS,
    _cpu_manifest,
    _cpu_settings,
)


JOB_NAME = "mammaprint-h1-parse-residual90-20261210"
EXPERIMENT = "MP-H1-PARSE-RESIDUAL90"
ENTRY = "scripts.ml.run_h1_parse_residual90"
SCRATCH = "/scratch/e492"
PREFIX = "mammaprint.rationai.org/"


def render() -> dict:
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    pins = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    raw_config = json.dumps({**pins, "include_validation": True}, sort_keys=True)
    config_digest = hashlib.sha256(raw_config.encode()).hexdigest()
    files = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/run_e551_midnight_encoder_swap.py",
        "scripts/ml/run_e553_parse_expression_stack.py",
        ENTRY.replace(".", "/") + ".py",
        "configs/data/features/parse_gene_subset.tsv",
    )
    parts, digest = e492.package_payload(files, raw_config, preserve_newlines=True)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*e492.REQUIREMENTS, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        ("python", "-m", ENTRY, "--config", CONFIG_NAME, "--scratch", SCRATCH)
    )
    # Artifact errors can include slide filenames. Keep raw stderr on private scratch.
    protected = (
        'if ! "$@" 2>/scratch/worker/h1-parse-residual90.private.stderr; then '
        "printf '%s\\n' 'H1 PARSE Residual90 worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings("4", "", mlflow=True)
    settings.pop(PAYLOAD_ENV)
    settings.update(
        parts,
        HOME="/scratch",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="20261206",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    job = _cpu_manifest(
        JOB_NAME,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX + "scope": EXPERIMENT,
            PREFIX + "cohorts": "grouped-training-oof-and-family-purged-validation",
            PREFIX + "data-scope": "h1-and-parse-development-tile-artifacts",
            PREFIX + "tile-selection": "h1-residual-overlap-gt-0.90",
            PREFIX + "validation-family-exclusion": "assessment",
            PREFIX + "expected-validation-slides": "303",
            PREFIX + "source-payload-sha256": digest,
            PREFIX + "input-config-sha256": config_digest,
            PREFIX + "output": "aggregate-json-stdout",
        },
        {"cpu": "4", "memory": "8Gi"},
        settings,
        e492.bootstrap(
            ["/bin/bash", "-c", protected, JOB_NAME, *command], tuple(parts), digest
        ),
        None,
        "h1-parse-residual90",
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


def main() -> None:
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
