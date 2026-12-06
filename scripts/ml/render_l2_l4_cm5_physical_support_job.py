"""Render one training-only L2/L4 CM5 physical-support pooling job."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.ml.render_l4_cm5_count_match_job import (
    RAW_CM5,
    RAW_TISSUE,
    RETRY_OUTPUT,
    ROSTER,
    TISSUE_EMBEDDINGS,
)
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


STAGE = "l2-l4-cm5-physical-support"
JOB_NAME = f"mammaprint-{STAGE}-20261205"
OUTPUT = f"{OUTPUT_BASE}/20261205-{STAGE}"
L2_POOL = f"{OUTPUT_BASE}/20261204/l2/pooled.npz"
RAW_L2_CM5 = (
    "mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/"
    "mou_2_224_cancer_mask"
)
WORKER = "pool_l2_l4_cm5_physical_support"
FOOTPRINT = "scripts/ml/l2_l4_cm5_footprint.py"


def validate(config):
    if (
        set(config)
        != {
            "output_root",
            "reference_roster",
            "l2_reference_pool",
            "l4_reference_pool",
            "l4_upstream_config_sha256",
            "l2_coordinate_acquisition_sha256",
            "geometry_crosscheck_sha256",
            "footprint_worker_sha256",
            "embedding_width",
            "embedding_train",
            "geometry",
            "expected",
            "random_seeds",
            "support_strength",
        }
        or config["output_root"] != OUTPUT
    ):
        raise ValueError("Unexpected E44 input scope or output directory")

    if (
        config["embedding_width"] != 2560
        or config["expected"]
        != {
            "train_slides": 1428,
            "l2_cm5_tiles": 11436024,
            "l4_tissue_tiles": 1016382,
            "l4_cm5_tiles": 741554,
        }
        or config["random_seeds"] != [20261205, 20261206, 20261207]
        or config["support_strength"] != 0.75
    ):
        raise ValueError(
            "Unexpected training coverage, feature width, or weight policy"
        )

    prior_l4 = config["l4_reference_pool"]
    if set(prior_l4) != {"manifest", "pooled"}:
        raise ValueError("Expected the pinned prior same-source L4 receipt and pool")
    for spec, path in (
        (config["reference_roster"], ROSTER),
        (config["l2_reference_pool"], L2_POOL),
        (prior_l4["manifest"], f"{RETRY_OUTPUT}/manifest.json"),
        (prior_l4["pooled"], f"{RETRY_OUTPUT}/pooled.npz"),
    ):
        if set(spec) != {"path", "sha256"} or spec["path"] != path:
            raise ValueError("Only established training-reference paths are allowed")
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
        raise ValueError("Only the established L4 tissue train archive is allowed")
    digests = [
        config["l4_upstream_config_sha256"],
        config["l2_coordinate_acquisition_sha256"],
        config["geometry_crosscheck_sha256"],
        config["footprint_worker_sha256"],
        train["inventory_sha256"],
    ]

    geometry = config["geometry"]
    sources = {"l2_cm5": RAW_L2_CM5, "l4_cm5": RAW_CM5, "l4_tissue": RAW_TISSUE}
    if set(geometry) != set(sources):
        raise ValueError("Expected L2 CM5 and original L4 tissue and CM5 geometry")
    for key, uri in sources.items():
        spec = geometry[key]
        if (
            set(spec) != {"uri", "sha256"}
            or spec["uri"] != uri
            or set(spec["sha256"]) != {"slides.parquet", "tiles.parquet"}
        ):
            raise ValueError("Unexpected raw geometry source or file list")
        digests.extend(spec["sha256"].values())
    if not all(
        isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)
        for value in digests
    ):
        raise ValueError("Expected a complete set of SHA-256 digests")
    if (
        hashlib.sha256(Path(FOOTPRINT).read_bytes()).hexdigest()
        != config["footprint_worker_sha256"]
    ):
        raise ValueError("The footprint worker differs from the E43 cross-check lock")


def render(config_path: Path):
    content = config_path.read_bytes().decode("utf-8")
    config = json.loads(content)
    validate(config)
    payload, payload_hash = _package_payload(
        (
            *COMMON,
            "scripts/ml/pool_magnification_masks.py",
            "scripts/ml/pool_l4_cm5_count_match.py",
            FOOTPRINT,
            f"scripts/ml/{WORKER}.py",
        ),
        content,
    )
    scratch = f"/scratch/{STAGE}"
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for dependency in (*REQUIREMENTS, *POOL_REQUIREMENTS):
        command.extend(("--with", dependency))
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
        namespace + "stage": STAGE,
        namespace + "level": "4",
        namespace + "output-root": OUTPUT,
    }
    compute = {"cpu": "4", "memory": "12Gi"}
    return _cpu_manifest(
        JOB_NAME,
        annotations,
        compute | {"ephemeral-storage": "10Gi"},
        _cpu_settings("1", payload, mlflow=True),
        _worker_bootstrap(command, payload_hash, scratch),
        None,
        STAGE,
        resource_limits=compute,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.config), indent=2))


if __name__ == "__main__":
    main()
