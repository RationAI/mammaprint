"""Render the E562 CPU Job that filters the H1 L1 CM5 archive to residual90 tiles.

Prints or writes a manifest only. It never contacts a cluster, and submitting it
needs explicit approval of the exact manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    NAMESPACE,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


JOB = "mammaprint-e562-h1-l1-cm5-residual90-filter-20261210"
ENTRY = "scripts.preprocessing.filter_e562_h1_l1_cm5_residual90"
PREFIX = "mammaprint.rationai.org/"
H1_CARD = "configs/data/embedded/cancer_mask_5_h_optimus_1/l1.yaml"
PARENT_CARD = "configs/data/embedded/cancer_mask_5/l1.yaml"
CARD_RESIDUAL90 = "configs/data/embedded/cancer_mask_5_qc_residual90/l1.yaml"
PUBLICATION_PREFIX = "cancer_mask_5_h_optimus_1_qc_residual90"
OUTPUT = "20261210-e562-h1-l1-cm5-residual90-filter"
MAPPING = "/study/data_mapping.csv"
PROJECT_ROOT = "/mnt/projects/mammaprint/magnification-mask-screen"
FILES_TO_PACKAGE = (
    "preprocessing/__init__.py",
    "preprocessing/filter_embeddings.py",
    "preprocessing/slide_statistics.py",
    ENTRY.replace(".", "/") + ".py",
)
REQUIREMENTS = (
    "mlflow==3.10.1",
    "numpy==2.4.4",
    "pandas==2.3.3",
    "pyarrow==23.0.1",
    "pyyaml==6.0.3",
)


def card_all_uri(path: str) -> str:
    uris = (yaml.safe_load((ROOT / path).read_text()) or {}).get("uris", {})
    if not isinstance(uris.get("all"), str):
        raise ValueError(f"{path} has no whole-archive URI")
    return uris["all"]


def render() -> dict:
    mapping_sha = FILES["data_mapping"][2]
    config = {
        "h1_archive": {"uri": card_all_uri(H1_CARD), "card": H1_CARD},
        "parent_scores": {"uri": card_all_uri(PARENT_CARD), "card": PARENT_CARD},
        "virchow_residual90": {
            "uri": card_all_uri(CARD_RESIDUAL90),
            "card": CARD_RESIDUAL90,
        },
        "mapping": {"path": MAPPING, "sha256": mapping_sha},
        "cutoff": 0.9,
        "comparison": ">",
        "score_column": "residual_overlap",
        "publication": {"prefix": PUBLICATION_PREFIX, "experiment": "3"},
        "expected": {"slides": 2040, "parent_tiles": 5_929_095},
    }
    config_text = json.dumps(config, sort_keys=True)
    payload, payload_sha = _package_payload(FILES_TO_PACKAGE, config_text)
    scratch = "/scratch/e562"
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in REQUIREMENTS:
        worker.extend(("--with", requirement))
    worker.extend(
        (
            "python",
            "-m",
            ENTRY,
            "--config",
            CONFIG_NAME,
            "--state",
            f"/split-output/{OUTPUT}",
            "--scratch",
            scratch,
            "--workers",
            "4",
        )
    )
    settings = _cpu_settings("1", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        XDG_CACHE_HOME="/scratch/.cache",
    )
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "stage": "e562-h1-l1-cm5-residual90-filter",
        PREFIX + "source-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(config_text.encode()).hexdigest(),
        PREFIX + "h1-source-uri": config["h1_archive"]["uri"],
        PREFIX + "score-source-uri": config["parent_scores"]["uri"],
        PREFIX + "virchow2-residual90-uri": config["virchow_residual90"]["uri"],
        PREFIX + "output-root": f"{PROJECT_ROOT}/{OUTPUT}",
        PREFIX + "mlflow-experiment": "3",
        PREFIX + "scope": "residual-clean-area-greater-than-0.90",
    }
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        annotations,
        {"cpu": "4", "memory": "8Gi"},
        settings,
        _worker_bootstrap(worker, payload_sha, scratch, (MAPPING, mapping_sha)),
        None,
        "e562-residual90-filter",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": "/study",
            "subPath": "mammaprint",
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": "/split-output",
            "subPath": "mammaprint/magnification-mask-screen",
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    assert job["metadata"]["namespace"] == NAMESPACE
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
