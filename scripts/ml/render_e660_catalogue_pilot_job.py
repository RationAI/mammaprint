"""Render the E660 pilot Job locally once the pathologist sends a catalogue CSV."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as BASELINE_JOB
from scripts.ml.render_e613_h1_concept_contributions_job import WITNESS
from scripts.ml.render_e613_h1_concept_review_packet_job import (
    REQUIREMENTS as WSI_RUNTIME,
)
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES, PROJECT
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e660_catalogue_pilot import TEMPLATE, read_catalogue


JOB = "mammaprint-e660-xai-a22-catalogue-pilot-20261216"
ENTRY = "scripts.ml.run_e660_catalogue_pilot"
SCRATCH = "/scratch/artifacts"
PREFIX = "mammaprint.rationai.org/"


def render(draft):
    read_catalogue(draft)
    if len(draft.encode()) > 32_768:
        raise ValueError("The catalogue exceeds 32 KiB")
    filename, roster_mount, roster_sha = FILES["reference_roster"]
    witness = json.loads((ROOT / WITNESS).read_bytes())
    config = {
        "catalogue_draft": draft,
        "roster_path": f"/fit-input/{filename}",
        "roster_sha256": roster_sha,
        "baseline_root": "/e563",
        "baseline_manifest_sha256": witness["manifest_sha256"],
        "validation_archive": witness["archive_inputs"]["h1_residual90"]["val"],
    }
    payload, source_sha = _package_payload(
        _minimal_package(ENTRY),
        json.dumps(config, sort_keys=True),
        extra_files={str(TEMPLATE.relative_to(ROOT)): TEMPLATE.read_text()},
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*REQUIREMENTS, *WSI_RUNTIME)):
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
    settings = _cpu_settings("2", payload, mlflow=True)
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
            PREFIX + "scope": "xai-a22-catalogue-pilot-development-validation-only",
            PREFIX + "catalogue-sha256": hashlib.sha256(draft.encode()).hexdigest(),
            PREFIX + "source-payload-sha256": source_sha,
            PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        },
        {"cpu": "2", "memory": "8Gi"},
        settings,
        _worker_bootstrap(command, source_sha, SCRATCH),
        None,
        "catalogue-pilot",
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
            "mountPath": config["roster_path"],
            "subPath": roster_mount,
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": "/e563",
            "subPath": f"{PROJECT}/{BASELINE_JOB}",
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
    parser.add_argument("--catalogue-draft", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(render(args.catalogue_draft.read_bytes().decode("utf-8")), indent=2)
    )


if __name__ == "__main__":
    main()
