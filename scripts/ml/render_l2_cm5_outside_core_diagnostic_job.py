"""Package the frozen-head L2 CM5 tile intervention diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.ml.render_l2_cm5_epithelial_support_job import (
    CM5_URIS,
    SCORES_URI,
    WORKER_FILES,
)
from scripts.ml.render_magnification_mask_gp_jobs import _validate_input
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    OUTPUT_BASE,
    POOL_REQUIREMENTS,
    REQUIREMENTS,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)


STAGE = "l2-cm5-outside-core"
REMOVAL = "l2-cm5-core-removal"
TISSUE_VAL_URI = (
    "mlflow-artifacts:/3/8134ea19af804e8aaf51680157575cf2/artifacts/"
    "l2_tissue_only_mask_embed_val"
)
SOURCES = {"pool", "support", "shape", "robust"}


def render(config_path: Path, *, stage: str = STAGE) -> dict:
    removal = stage == REMOVAL
    output_root = f"{OUTPUT_BASE}/20261205-{stage}"
    content = config_path.read_text(encoding="utf-8")
    config = json.loads(content)
    allowed = {
        "output_root",
        "mapping_path",
        "mapping_sha256",
        "counts",
        "embedding_width",
        "reference_roster",
        "frozen_head",
        "cm5",
        "selection",
        "l2_cm5",
    }
    if not removal:
        allowed.update(("l2_tissue", "scores"))
    if set(config) != allowed or config["output_root"] != output_root:
        raise ValueError("Invalid diagnostic config or output scope")
    if config["counts"] != [1428, 304] or config["embedding_width"] != 2560:
        raise ValueError("Expected the locked development cohort and Virchow2 width")
    selection = config["selection"]
    if set(selection) != {"sha256", "sources"} or set(selection["sources"]) != SOURCES:
        raise ValueError(
            "The Job must contain only source locks and the selection digest"
        )
    mapping = config["mapping_path"], config["mapping_sha256"]
    _validate_input(*mapping, "Canonical mapping")
    for spec in (
        config["reference_roster"],
        config["frozen_head"],
        config["cm5"]["predictions"],
        config["cm5"]["ranking"],
        *selection["sources"].values(),
    ):
        if set(spec) != {"path", "sha256"}:
            raise ValueError("File locks must contain only a path and hash")
        _validate_input(spec["path"], spec["sha256"], Path(spec["path"]).name)
    archives = {"l2_cm5": CM5_URIS["val"]}
    if not removal:
        archives["l2_tissue"] = TISSUE_VAL_URI
    digests = [selection["sha256"]]
    for key, uri in archives.items():
        entry = config[key]
        if set(entry) != {"uri", "inventory_sha256"} or entry["uri"] != uri:
            raise ValueError("Only the validation embedding archives are allowed")
        digests.append(entry["inventory_sha256"])
    if not removal:
        scores = config["scores"]
        if (
            set(scores) != {"uri", "sha256"}
            or scores["uri"] != SCORES_URI
            or set(scores["sha256"]) != {"slides.parquet", "tiles.parquet"}
        ):
            raise ValueError("Expected the locked L2 score scan")
        digests.extend(scores["sha256"].values())
    if not all(re.fullmatch(r"[a-f0-9]{64}", digest) for digest in digests):
        raise ValueError("Expected pinned SHA-256 digests")

    files = (
        *WORKER_FILES,
        "scripts/ml/run_l2_cm5_epithelial_support.py",
        "scripts/ml/run_l2_cm5_outside_core_diagnostic.py",
    )
    if removal:
        files += ("scripts/ml/run_l2_cm5_core_removal_diagnostic.py",)
    payload, payload_hash = _package_payload(files, content)
    scratch = f"/scratch/{stage}"
    resources = {"cpu": "4", "memory": "8Gi" if removal else "12Gi"}
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for dependency in (*REQUIREMENTS, *POOL_REQUIREMENTS, "threadpoolctl==3.6.0"):
        command.extend(("--with", dependency))
    command.extend(
        (
            "python",
            "-m",
            "scripts.ml.run_l2_cm5_core_removal_diagnostic"
            if removal
            else "scripts.ml.run_l2_cm5_outside_core_diagnostic",
            *(("run",) if not removal else ()),
            "--config",
            CONFIG_NAME,
            "--scratch",
            scratch,
            "--workers",
            "4",
        )
    )
    prefix = "mammaprint.rationai.org/"
    annotations = {
        prefix + "target-context": CONTEXT,
        prefix + "stage": stage,
        prefix + "source-payload-sha256": payload_hash,
        prefix + "input-config-sha256": hashlib.sha256(content.encode()).hexdigest(),
        prefix + "output-root": output_root,
    }
    return _cpu_manifest(
        f"mammaprint-{stage}-20261205",
        annotations,
        resources | {"ephemeral-storage": "4Gi" if removal else "10Gi"},
        _cpu_settings("1", payload, mlflow=True),
        _worker_bootstrap(command, payload_hash, scratch, mapping),
        None,
        stage,
        resource_limits=resources,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=(STAGE, REMOVAL), default=STAGE)
    args = parser.parse_args()
    print(json.dumps(render(args.config, stage=args.stage), indent=2))


if __name__ == "__main__":
    main()
