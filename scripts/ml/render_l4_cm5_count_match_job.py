"""Render the training-only L4 CM5 count-matched pooling job."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.ml.render_magnification_mask_gp_jobs import _validate_input
from scripts.ml.render_magnification_mask_screen_jobs import (
    COMMON,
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


STAGE = "l4-cm5-count-match"
JOB_NAME = "mammaprint-l4-cm5-count-match-20261205"
OUTPUT = f"{OUTPUT_BASE}/20261205-{STAGE}"
RETRY_JOB_NAME = f"{JOB_NAME}-r1"
RETRY_OUTPUT = f"{OUTPUT}-r1"
POOL_ROOT = f"{OUTPUT_BASE}/20261204-followup/l4"
ROSTER = f"{OUTPUT_BASE}/20261204/report/roster.csv"
TISSUE_EMBEDDINGS = (
    "mlflow-artifacts:/3/1f67a719b2414301a22144c8a6ca926b/artifacts/embeddings_train"
)
RAW_TISSUE = (
    "mlflow-artifacts:/3/7b42bd32da7044eb89d88a3be3a29511/artifacts/"
    "mou_4_224_all_masks_threshold_scan"
)
RAW_CM5 = (
    "mlflow-artifacts:/3/b02182a7b72241b184970623aadc1fbd/artifacts/"
    "mou_4_224_cancer_mask"
)
WORKER = "pool_l4_cm5_count_match"


def validate(config):
    allowed = {
        "output_root",
        "reference_roster",
        "reference_pool",
        "upstream_config_sha256",
        "geometry_audit_sha256",
        "embedding_width",
        "embedding_train",
        "geometry",
        "expected",
        "random_seeds",
    }
    output = config.get("output_root")
    retry = output == RETRY_OUTPUT
    if retry:
        allowed.update(("cm5_comparison_mode", "parity_diagnosis_sha256"))
    if set(config) != allowed or output not in (OUTPUT, RETRY_OUTPUT):
        raise ValueError("Unexpected L4 count-matched output or scope")
    if retry and config["cm5_comparison_mode"] != "common_source_descriptive":
        raise ValueError(
            "The fixed retry compares both masks on the tissue embedding source"
        )
    if (
        config["embedding_width"] != 2560
        or config["expected"]
        != {
            "train_slides": 1428,
            "tissue_tiles": 1016382,
            "cm5_tiles": 741554,
        }
        or config["random_seeds"] != [20261205, 20261206, 20261207]
    ):
        raise ValueError("The L4 training coverage, width or control seeds changed")
    reference = config["reference_pool"]
    if set(reference) != {"manifest", "pooled"}:
        raise ValueError("Expected the pinned prior L4 pool receipt and NPZ")
    for spec, path in (
        (config["reference_roster"], ROSTER),
        (reference["manifest"], f"{POOL_ROOT}/manifest.json"),
        (reference["pooled"], f"{POOL_ROOT}/pooled.npz"),
    ):
        if set(spec) != {"path", "sha256"} or spec["path"] != path:
            raise ValueError("Only known development-training source locks are allowed")
        _validate_input(path, spec["sha256"], Path(path).name)
    train = config["embedding_train"]
    if not (
        set(train)
        == {"artifact_uri", "bytes", "files", "inventory_sha256", "unknown_to_mapping"}
        and train["artifact_uri"] == TISSUE_EMBEDDINGS
        and train["files"] == 1429
        and train["bytes"] == 11309017885
        and train["unknown_to_mapping"] == 0
    ):
        raise ValueError(
            "Only the established L4 tissue training embedding archive is allowed"
        )
    digests = [
        config["upstream_config_sha256"],
        config["geometry_audit_sha256"],
        train["inventory_sha256"],
    ]
    if retry:
        digests.append(config["parity_diagnosis_sha256"])
    geometry = config["geometry"]
    if set(geometry) != {"tissue", "cm5"}:
        raise ValueError("Expected source tissue and CM5 native geometry")
    for name, uri in (("tissue", RAW_TISSUE), ("cm5", RAW_CM5)):
        spec = geometry[name]
        if not (
            set(spec) == {"uri", "sha256"}
            and spec["uri"] == uri
            and set(spec["sha256"]) == {"slides.parquet", "tiles.parquet"}
        ):
            raise ValueError("Unexpected L4 native geometry source")
        digests.extend(spec["sha256"].values())
    if not all(
        isinstance(d, str) and re.fullmatch(r"[a-f0-9]{64}", d) for d in digests
    ):
        raise ValueError("Expected exact SHA-256 digests")


def render(config_path: Path):
    content = config_path.read_bytes().decode("utf-8")
    config = json.loads(content)
    validate(config)
    retry = config["output_root"] == RETRY_OUTPUT
    stage = f"{STAGE}-r1" if retry else STAGE
    payload, payload_hash = _package_payload(
        (*COMMON, "scripts/ml/pool_magnification_masks.py", f"scripts/ml/{WORKER}.py"),
        content,
    )
    scratch = f"/scratch/{stage}"
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for dep in (*REQUIREMENTS, *POOL_REQUIREMENTS):
        command.extend(("--with", dep))
    command.extend(
        (
            "python",
            "-m",
            f"scripts.ml.{WORKER}",
            "--config",
            CONFIG_NAME,
            "--scratch",
            scratch,
            "--workers",
            "4",
        )
    )
    namespace = "mammaprint.rationai.org/"
    annotations = {
        namespace + "target-context": CONTEXT,
        namespace + "source-payload-sha256": payload_hash,
        namespace + "input-config-sha256": hashlib.sha256(content.encode()).hexdigest(),
        namespace + "stage": stage,
        namespace + "level": "4",
        namespace + "output-root": config["output_root"],
    }
    compute = {"cpu": "4", "memory": "12Gi"}
    return _cpu_manifest(
        RETRY_JOB_NAME if retry else JOB_NAME,
        annotations,
        compute | {"ephemeral-storage": "10Gi"},
        _cpu_settings("1", payload, mlflow=True),
        _worker_bootstrap(command, payload_hash, scratch),
        None,
        stage,
        resource_limits=compute,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.config), indent=2))


if __name__ == "__main__":
    main()
