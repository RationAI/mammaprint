"""Render the E595 CPU Job that filters the H1 L1 tissue archive to residual90 tiles.

Prints or writes a manifest only. It never contacts a cluster, and submitting it
needs explicit approval of the exact manifest. Both input cards are published,
so this render is final; the output card holds ``<run_id>`` placeholders until
the publication run and its inventories are verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    NAMESPACE,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.preprocessing.render_e562_h1_residual90_filter_job import (
    MAPPING,
    PROJECT_ROOT,
    REQUIREMENTS,
    card_all_uri,
)


JOB = "mammaprint-e595-h1-l1-tissue-residual90-filter-20261211"
ENTRY = "scripts.preprocessing.filter_e595_h1_l1_tissue_residual90"
PREFIX = "mammaprint.rationai.org/"
H1_CARD = "configs/data/embedded/tissue_only_h_optimus_1/l1.yaml"
SCORE_CARD = "configs/data/embedded/tissue_only/l1.yaml"
OUTPUT_CARD = "configs/data/embedded/tissue_only_qc_residual90_h_optimus_1/l1.yaml"
PUBLICATION_PREFIX = "tissue_only_h_optimus_1_qc_residual90"
SCRATCH = "/scratch/e595"
RESOURCES = {"cpu": "4", "memory": "8Gi"}
FILES_TO_PACKAGE = (
    "preprocessing/__init__.py",
    "preprocessing/filter_embeddings.py",
    "preprocessing/slide_statistics.py",
    "scripts/preprocessing/filter_e562_h1_l1_cm5_residual90.py",
    ENTRY.replace(".", "/") + ".py",
)
PAYLOAD_LIMIT = 120 * 1024


def render() -> dict:
    mapping_sha = FILES["data_mapping"][2]
    config = {
        "h1_archive": {"uri": card_all_uri(H1_CARD), "card": H1_CARD},
        "scores": {"uri": card_all_uri(SCORE_CARD), "card": SCORE_CARD},
        "mapping": {"path": MAPPING, "sha256": mapping_sha},
        "cutoff": 0.9,
        "comparison": ">",
        "score_column": "residual_overlap",
        "publication": {"prefix": PUBLICATION_PREFIX, "experiment": "3"},
        "expected": {"slides": 2042, "parent_tiles": 6_047_856},
        "output_card": OUTPUT_CARD,
    }
    config_text = json.dumps(config, sort_keys=True)
    payload, payload_sha = _package_payload(FILES_TO_PACKAGE, config_text)
    assert len(payload) <= PAYLOAD_LIMIT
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
            f"/split-output/{JOB}",
            "--scratch",
            SCRATCH,
            "--workers",
            RESOURCES["cpu"],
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
        PREFIX + "stage": "e595-h1-l1-tissue-residual90-filter",
        PREFIX + "source-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "h1-source-uri": config["h1_archive"]["uri"],
        PREFIX + "score-source-uri": config["scores"]["uri"],
        PREFIX + "output-root": f"{PROJECT_ROOT}/{JOB}",
        PREFIX + "output-card": OUTPUT_CARD,
        PREFIX + "mlflow-experiment": "3",
        PREFIX + "scope": "residual-clean-area-greater-than-0.90",
    }
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        annotations,
        RESOURCES,
        settings,
        _worker_bootstrap(worker, payload_sha, SCRATCH, (MAPPING, mapping_sha)),
        None,
        "e595-tissue-residual90-filter",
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
