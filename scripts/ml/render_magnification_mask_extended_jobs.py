"""Render the locked validation and continuous-domain mask search Jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_magnification_mask_gp16_jobs import RESOURCES
from scripts.ml.render_magnification_mask_gp_jobs import WORKER_PATHS, _validate_input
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


VALIDATION_ROOT = f"{OUTPUT_BASE}/20261204-locked-or-validation"
SEARCH_ROOT = f"{OUTPUT_BASE}/20261204-full-gp"
VALIDATION = "scripts.ml.run_magnification_mask_locked_validation"
SEARCH = "scripts.ml.run_magnification_mask_full_gp"


def validate_file(spec: dict, label: str) -> None:
    _validate_input(spec["path"], spec["sha256"], label)


def render(config_path: Path, level: int | None) -> dict:
    raw = config_path.read_bytes()
    config = json.loads(raw)
    _validate_input(config["mapping_path"], config["mapping_sha256"], "Mapping")
    validate_file(config["reference_roster"], "Reference roster")
    if level is None:
        module, root = VALIDATION, VALIDATION_ROOT
        name, phase = "mammaprint-mask-l1-or-validation-20261204", "locked-validation"
        compute = {"cpu": "4", "memory": "12Gi"}
        disk = "10Gi"
        spec = config["validation"]
        validate_file(spec["baseline_predictions"], "Archived CM5 predictions")
        validate_file(spec["winner_ranking"], "Frozen GP winner")
        if set(spec["tissue"]) != {"train", "val"} or spec["counts"] != [1428, 304]:
            raise ValueError(
                "Validation requires the original training and validation counts"
            )
        uris = [item["uri"] for item in spec["tissue"].values()]
    else:
        module, root = SEARCH, SEARCH_ROOT
        name, phase = f"mammaprint-mask-full-gp-l{level}-20261204", "full-gp"
        compute = {"cpu": "16", "memory": RESOURCES[level]["memory"]}
        disk = RESOURCES[level]["ephemeral-storage"]
        if set(config["levels"]) != {"1", "2"} or "validation" in config:
            raise ValueError("Full GP requires only the L1 and L2 training locks")
        if (
            config["search"]["training_slides"] != 1428
            or config["search"]["batches"] != 24
        ):
            raise ValueError(
                "Expected the approved training roster and configured batch budget"
            )
        uris = []
        for item in config["levels"].values():
            if set(item["tissue"]) != {"train"}:
                raise ValueError("GP can only pool training tissue embeddings")
            uris.append(item["tissue"]["train"])
            validate_file(item["cm5_pool"], "Archived CM5 feature bundle")
            for entry in item["warm_start"]:
                validate_file(entry, "Training-CV history")
    if config["output_root"] != root or any(
        not uri.startswith("mlflow-artifacts:/") for uri in uris
    ):
        raise ValueError("Unexpected artifact URI or output root")
    files = [VALIDATION.replace(".", "/") + ".py"]
    if level is not None:
        files.append(SEARCH.replace(".", "/") + ".py")
    payload, payload_hash = _package_payload((*WORKER_PATHS, *files), raw.decode())
    annotations = {
        "mammaprint.rationai.org/target-context": CONTEXT,
        "mammaprint.rationai.org/source-payload-sha256": payload_hash,
        "mammaprint.rationai.org/input-config-sha256": hashlib.sha256(raw).hexdigest(),
        "mammaprint.rationai.org/stage": phase,
        "mammaprint.rationai.org/output-root": root,
    }
    scratch = f"/scratch/{phase}"
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in (*REQUIREMENTS, *POOL_REQUIREMENTS):
        worker.extend(("--with", requirement))
    output = root if level is None else f"{root}/l{level}"
    worker.extend(
        (
            "python",
            "-m",
            module,
            "--config",
            CONFIG_NAME,
            "--scratch",
            scratch,
            "--output",
            output,
        )
    )
    if level is not None:
        worker.extend(("--level", str(level)))
    bootstrap = _worker_bootstrap(
        worker,
        payload_hash,
        scratch,
        (config["mapping_path"], config["mapping_sha256"]),
    )
    return _cpu_manifest(
        name,
        annotations,
        compute | {"ephemeral-storage": disk},
        _cpu_settings("1", payload, mlflow=True),
        bootstrap,
        None,
        phase,
        resource_limits=compute,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--level", type=int, choices=(1, 2))
    args = parser.parse_args()
    print(json.dumps(render(args.config, args.level), indent=2))


if __name__ == "__main__":
    main()
