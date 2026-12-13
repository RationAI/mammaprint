"""Render the protected E647 CPU Job locally."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess

from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e492_nested_optimus_mitosis_job import bootstrap, package_payload
from scripts.ml.render_e613_h1_concept_contributions_job import E563_JOB, input_config
from scripts.ml.render_e613_h1_concept_review_packet_job import (
    REQUIREMENTS as WSI_RUNTIME,
)
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    POOL_REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)


JOB = "mammaprint-e647-h1-k16-concept-naming-20261213"
ENTRY = "scripts.ml.run_e647_h1_concept_naming"
MANIFEST = "outputs/experiment-overview/evidence/e647-h1-k16-concept-naming.job.json"
PROTOCOL_SHA = "91606c72f5e9c148479cb74c7b33512537857054"
PROTOCOL_ROOT = "ml/concept_explainability"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
RESOURCES = {"cpu": "4", "memory": "16Gi"}


def pinned_file(path):
    return subprocess.check_output(
        ["git", "show", f"{PROTOCOL_SHA}:{path}"], cwd=ROOT, text=True
    )


def protocol_source():
    """Package the pinned numerical routines, tile selection and naming form JS."""
    upstream = pinned_file(f"{PROTOCOL_ROOT}/upstream.py")
    report = pinned_file(f"{PROTOCOL_ROOT}/report.py")
    definitions = []
    for node in ast.parse(upstream).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            definitions.append(
                "\n".join(upstream.splitlines()[first - 1 : node.end_lineno])
            )
    # Preserve the numerical source and report behavior without importing Ray,
    # Torch or the historical, Virchow2-specific source/model adapters.
    report_names = {
        "FORM_SCRIPT": next(
            n
            for n in ast.parse(report).body
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "FORM_SCRIPT" for t in n.targets
            )
        ),
        "select_tiles": next(
            n
            for n in ast.parse(report).body
            if isinstance(n, ast.FunctionDef) and n.name == "select_tiles"
        ),
    }
    imports = """from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
"""
    return (
        "\n\n".join(
            [
                imports,
                *definitions,
                *(
                    ast.get_source_segment(report, node)
                    for node in report_names.values()
                ),
            ]
        )
        + "\n"
    )


def render():
    config, _ = input_config()
    config["protocol_sha"] = PROTOCOL_SHA
    config_text = json.dumps(config, sort_keys=True)
    paths = _minimal_package(ENTRY)
    notice = "third_party/ibd-explainability-NOTICE.txt"
    payload_parts, archive_sha = package_payload(
        paths,
        config_text,
        extra_files={
            "e647_concept_protocol.py": protocol_source(),
            notice: pinned_file(notice),
        },
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS, *WSI_RUNTIME)):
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
        )
    )
    settings = _cpu_settings("4", "", mlflow=True)
    del settings[PAYLOAD_ENV]
    settings.update(payload_parts)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
        GIT_TERMINAL_PROMPT="0",
    )
    job = _cpu_manifest(
        JOB,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX + "scope": "h1-residual90-train-k16-fit-validation-naming-html",
            PREFIX + "protocol-sha": PROTOCOL_SHA,
            PREFIX + "e563-manifest-sha256": config["e563"]["manifest_sha256"],
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        },
        RESOURCES,
        settings,
        bootstrap(command, tuple(payload_parts), archive_sha, scratch=SCRATCH),
        None,
        "e647-concept-naming",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"].append(
        {
            "name": "wsi-data",
            "persistentVolumeClaim": {"claimName": "data-ro", "readOnly": True},
        }
    )
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": source,
            "readOnly": True,
        }
        for filename, source, _ in (
            FILES[key] for key in ("reference_roster", "data_mapping")
        )
    ] + [
        {
            "name": "results",
            "mountPath": config["e563"]["root"],
            "subPath": f"{PROJECT}/{E563_JOB}",
            "readOnly": True,
        },
        {
            "name": "wsi-data",
            "mountPath": "/mnt/data/MOU/breast/mammaprint",
            "subPath": "MOU/breast/mammaprint",
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": "/mnt/projects/quality_control/resampled_mammaprint",
            "subPath": "quality_control/resampled_mammaprint",
            "readOnly": True,
        },
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    content = json.dumps(render(), indent=2) + "\n"
    if args.write:
        (ROOT / MANIFEST).write_text(content, encoding="utf-8")
    else:
        print(content, end="")


if __name__ == "__main__":
    main()
