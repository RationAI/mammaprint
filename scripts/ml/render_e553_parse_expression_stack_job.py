"""Render the planned E553 CPU Job for exact submission review. Never submits it."""

import argparse
import json
from pathlib import Path

from scripts.ml import render_e492_nested_optimus_mitosis_job as e492
from scripts.ml.assemble_e492_train_inputs import LOCK_SHA
from scripts.ml.render_e85_e86_storage_local_fit import MAPPING_SHA256
from scripts.ml.render_e516_cross_scale_density_job import LOCK
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e553-parse-expression-stack-20261208"
ENTRY = "scripts.ml.run_e553_parse_expression_stack"
PARSE_CARD = "configs/data/features/parse_expression_l1_cm5.yaml"
PARSE_MOUNT = "/fit-input/parse-expression.parquet"
PARSE_PLACEHOLDER = "<E552-per-slide-parquet-path-under-projects-rw>"
SCRATCH = "/scratch/e492"
PREFIX = "mammaprint.rationai.org/"


def render(parse_subpath=PARSE_PLACEHOLDER, parse_sha256=None):
    e492.verify_pin(ROOT / LOCK, LOCK_SHA)
    pinned = {
        key: {"path": f"/fit-input/{FILES[key][0]}", "sha256": FILES[key][2]}
        for key in ("reference_roster", "data_mapping", "pool", "pool_manifest")
    }
    if pinned["data_mapping"]["sha256"] != MAPPING_SHA256:
        raise ValueError("The mapping pin differs between renderers")
    config = {
        "binder": {
            "lock": {"path": LOCK, "sha256": LOCK_SHA},
            "sources": {name: pair[0] for name, pair in e492.SOURCE_MOUNTS.items()},
        },
        # The shared source mounts expose the same files under their E492 names.
        "reference_roster": {
            "path": e492.SOURCE_MOUNTS["roster"][0],
            "sha256": pinned["reference_roster"]["sha256"],
        },
        "data_mapping": {
            "path": e492.SOURCE_MOUNTS["mapping"][0],
            "sha256": pinned["data_mapping"]["sha256"],
        },
        "e90_pool": {
            "pool": {
                "path": e492.SOURCE_MOUNTS["l1-pool"][0],
                "sha256": pinned["pool"]["sha256"],
            },
            "manifest": {
                "path": e492.SOURCE_MOUNTS["l1-manifest"][0],
                "sha256": pinned["pool_manifest"]["sha256"],
            },
        },
        "parse_table": {"path": PARSE_MOUNT, "sha256": parse_sha256},
    }
    files = (
        *(name for name in e492.BASE_FILES if name != e492.ATTESTATION),
        "scripts/ml/run_e551_midnight_encoder_swap.py",
        LOCK,
        ENTRY.replace(".", "/") + ".py",
    )
    parts, digest = e492.package_payload(
        files, json.dumps(config, sort_keys=True), preserve_newlines=True
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in e492.REQUIREMENTS:
        command.extend(("--with", requirement))
    command.extend(
        ("python", "-m", ENTRY, "--config", CONFIG_NAME, "--scratch", SCRATCH)
    )
    settings = _cpu_settings("4", "", mlflow=True)
    settings.pop(PAYLOAD_ENV)
    settings.update(
        parts,
        HOME="/scratch",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
        PYTHONHASHSEED="20261206",
        PYTHONDONTWRITEBYTECODE="1",
    )
    pending = parse_sha256 is None or parse_subpath == PARSE_PLACEHOLDER
    job = _cpu_manifest(
        JOB,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX + "scope": "original-training-grouped-oof-and-reused-validation",
            PREFIX + "source-payload-sha256": digest,
            PREFIX + "e492-training-source-lock-sha256": LOCK_SHA,
            PREFIX + "prerequisite-jobs": "E552",
            PREFIX + "parse-table-published": "false" if pending else "true",
            PREFIX + "output": "aggregate-json-stdout",
        },
        {"cpu": "4", "memory": "6Gi"},
        settings,
        e492.bootstrap(command, tuple(parts), digest),
        None,
        "e553-parse-expression-stack",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    mounts = (*e492.SOURCE_MOUNTS.values(), (PARSE_MOUNT, parse_subpath))
    container["volumeMounts"] = [
        {"name": "results", "mountPath": target, "subPath": source, "readOnly": True}
        for target, source in mounts
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="Write the manifest to this path")
    parser.add_argument("--parse-subpath", default=PARSE_PLACEHOLDER)
    parser.add_argument("--parse-sha256")
    args = parser.parse_args()
    text = json.dumps(render(args.parse_subpath, args.parse_sha256), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
