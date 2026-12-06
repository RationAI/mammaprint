"""Render scoring and evaluation Jobs only for a complete independent cohort lock."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

from scripts.ml.render_magnification_mask_extended_jobs import VALIDATION, validate_file
from scripts.ml.render_magnification_mask_gp_jobs import WORKER_PATHS
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    OUTPUT_BASE,
    POOL_REQUIREMENTS,
    REQUIREMENTS,
    _cpu_manifest,
    _cpu_settings,
    _mounted_path,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_magnification_mask_independent import OR_POLICY


MODULE = "scripts.ml.run_magnification_mask_independent"
ROOT = f"{OUTPUT_BASE}/locked-comparison"


def render(config_path: Path, phase: str) -> dict:
    raw = config_path.read_bytes()
    config = json.loads(raw)
    cohort = config.get("cohort")
    if (
        not cohort
        or not isinstance(cohort.get("id"), str)
        or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,20}", cohort["id"])
    ):
        raise ValueError(
            "An identified, previously untouched cohort is required before rendering"
        )
    if config["phase"] != phase or config["cutoff"] != 0:
        raise ValueError("The phase or frozen cutoff differs from the lock")
    validate_file(cohort["roster"], "Independent roster")
    validate_file(cohort["provenance"], "Cohort provenance")
    if type(cohort["slides"]) is not int or cohort["slides"] <= 0:
        raise ValueError("Expected the locked cohort slide count")
    root = f"{ROOT}/{cohort['id']}"
    output = f"{root}/{phase}"
    if phase == "score":
        if (
            "outcomes" in config
            or config["or_policy"] != OR_POLICY
            or config["embedding_width"] != 2560
        ):
            raise ValueError(
                "Scoring requires the frozen comparison and no outcome inputs"
            )
        validate_file(config["previously_used_roster"], "Previously used roster")
        for name in ("cm5", "l1_or"):
            validate_file(config["heads"][name], f"Frozen {name} head")
        if set(config["archives"]) != {"l1_cm5", "l2_cm5", "l1_tissue"}:
            raise ValueError("Expected three independent-cohort embedding inventories")
        for archive in config["archives"].values():
            if not archive or not re.fullmatch(
                r"[a-f0-9]{64}", archive["inventory_sha256"]
            ):
                raise ValueError("Pin the complete archived embedding inventory")
            uri = archive["uri"]
            if not uri.startswith("mlflow-artifacts:/"):
                _mounted_path(uri, PurePosixPath("/results"), "Embedding archive")
        compute = {"cpu": "4", "memory": "12Gi"}
        disk = "10Gi"
    else:
        validate_file(config["outcomes"], "Locked independent outcomes")
        scoring = config["scoring_output"]
        if scoring["path"] != f"{root}/score" or not re.fullmatch(
            r"[a-f0-9]{64}", scoring["config_sha256"]
        ):
            raise ValueError("Evaluation must target the exact frozen scoring job")
        if config["bootstrap_replicates"] != 2000:
            raise ValueError("Expected the prespecified 2,000 patient bootstrap draws")
        compute = {"cpu": "1", "memory": "2Gi"}
        disk = "2Gi"
    modules = tuple(module.replace(".", "/") + ".py" for module in (VALIDATION, MODULE))
    payload, payload_hash = _package_payload((*WORKER_PATHS, *modules), raw.decode())
    annotations = {
        "mammaprint.rationai.org/target-context": CONTEXT,
        "mammaprint.rationai.org/source-payload-sha256": payload_hash,
        "mammaprint.rationai.org/input-config-sha256": hashlib.sha256(raw).hexdigest(),
        "mammaprint.rationai.org/stage": f"locked-cohort-{phase}",
        "mammaprint.rationai.org/output-root": output,
    }
    scratch = f"/scratch/locked-{phase}"
    worker = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in (
        *REQUIREMENTS,
        *(POOL_REQUIREMENTS if phase == "score" else ()),
    ):
        worker.extend(("--with", requirement))
    worker.extend(
        (
            "python",
            "-m",
            MODULE,
            phase,
            "--config",
            CONFIG_NAME,
            "--scratch",
            scratch,
            "--output",
            output,
        )
    )
    bootstrap = _worker_bootstrap(worker, payload_hash, scratch)
    return _cpu_manifest(
        f"mammaprint-locked-cohort-{phase}-{cohort['id']}",
        annotations,
        compute | {"ephemeral-storage": disk},
        _cpu_settings("1", payload, mlflow=phase == "score"),
        bootstrap,
        None,
        f"cohort-{phase}",
        resource_limits=compute,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("score", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.config, args.phase), indent=2))


if __name__ == "__main__":
    main()
