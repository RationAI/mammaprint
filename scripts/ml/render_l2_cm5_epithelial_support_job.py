"""Package a locked development-only L2 CM5 CPU screen."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import shlex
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


STAGE = "l2-cm5-epithelial-support"
ROBUST = "l2-cm5-robust-index"
INTERACTION = "l2-cm5-mask-score-interaction"
MUTILS_CONTEXT = "l2-cm5-mutils-context"
MUTILS_TIL_CONTEXT = "l2-cm5-mutils-til-context"
PUPIL_ENV = "MAMMAPRINT_MUTILS_PUPIL_HEADS"
TIL_PUPIL_ENV = "MAMMAPRINT_MUTILS_TIL_PUPIL_HEADS"
WORKERS = {
    STAGE: "scripts.ml.run_l2_cm5_epithelial_support",
    "l2-cm5-score-shape": "scripts.ml.run_l2_cm5_score_shape",
    ROBUST: "scripts.ml.run_l2_cm5_robust_index",
    INTERACTION: "scripts.ml.run_l2_cm5_mask_score_interaction",
    MUTILS_CONTEXT: "scripts.ml.run_l2_cm5_mutils_context",
    MUTILS_TIL_CONTEXT: "scripts.ml.run_l2_cm5_mutils_til_context",
}
WORKER_FILES = (
    *COMMON,
    "ml/__init__.py",
    "ml/ridge_screening.py",
    "scripts/ml/fit_magnification_mask_screen.py",
    "scripts/ml/pool_magnification_masks.py",
    "scripts/ml/pool_l1_or_validation.py",
    "scripts/ml/run_l1_or_validation.py",
    "scripts/ml/run_l1_mask_pool_ridge.py",
)
CM5_URIS = {
    "train": "mlflow-artifacts:/3/b88229631c214c8e8d1161ce5f2ef23b/artifacts/l2_cancer_mask_5_embed_train",
    "val": "mlflow-artifacts:/3/d47d498ad0524ad2b14a140779a66e4f/artifacts/l2_cancer_mask_5_embed_val",
}
SCORES_URI = (
    "mlflow-artifacts:/3/b1bbbdccf7d44de7814fe7a0dae95507/artifacts/"
    "mou_2_224_all_masks_threshold_scan"
)


def stage_pupil(config: dict, stage: str, bundle: Path | None, scratch: str):
    if stage not in (MUTILS_CONTEXT, MUTILS_TIL_CONTEXT):
        if bundle is not None or "pupil_heads" in config:
            raise ValueError("This stage does not use a pupil bundle")
        return {}, ""
    return _stage_pupil_bundle(
        config["pupil_heads"], bundle, f"{scratch}/pupil-heads.npz", PUPIL_ENV
    )


def _stage_pupil_bundle(spec: dict, bundle: Path | None, destination: str, env: str):
    if bundle is None:
        raise ValueError("The MuTILs context worker requires its locked parameter bundle")
    if spec["path"] != destination:
        raise ValueError(f"Expected the pupil bundle at {destination}")
    content = bundle.read_bytes()
    checksum = hashlib.sha256(content).hexdigest()
    if checksum != spec["sha256"]:
        raise ValueError("The local pupil bundle differs from its SHA-256 lock")
    encoded = base64.b64encode(content).decode("ascii")
    if len(encoded) > 120 * 1024:
        raise ValueError("Pupil bundle is too large for a single environment variable")
    bootstrap = "\n".join(
        (
            "import base64, hashlib, os",
            "from pathlib import Path",
            f"content = base64.b64decode(os.environ.pop({env!r}), validate=True)",
            f"if hashlib.sha256(content).hexdigest() != {checksum!r}:",
            '    raise ValueError("Pupil bundle checksum mismatch")',
            f"path = Path({destination!r})",
            "path.parent.mkdir(parents=True, exist_ok=True)",
            'with path.open("xb") as stream:',
            "    stream.write(content)",
        )
    )
    setup = "\n".join(
        (
            "set -euo pipefail",
            "umask 077",
            shlex.join(("python3", "-c", bootstrap)),
            f"unset {env}",
            "",
        )
    )
    return {env: encoded}, setup


def render(
    config_path: Path,
    *,
    stage: str = STAGE,
    pupil_heads: Path | None = None,
    til_pupil_heads: Path | None = None,
) -> dict:
    worker = WORKERS[stage]
    output_root = f"{OUTPUT_BASE}/20261205-{stage}"
    content = config_path.read_text(encoding="utf-8")
    config = json.loads(content)
    cached_only = stage == ROBUST
    if config["output_root"] != output_root:
        raise ValueError(f"Expected output root {output_root}")
    if config["counts"] != [1428, 304] or config["embedding_width"] != 2560:
        raise ValueError("Expected the locked development cohort and Virchow2 width")
    if not cached_only and config["random_seeds"] != [20261205, 20261206, 20261207]:
        raise ValueError("Expected three predeclared within-slide controls")
    mapping = config["mapping_path"], config["mapping_sha256"]
    _validate_input(*mapping, "Canonical mapping")
    for spec in (
        config["reference_roster"],
        config["l2_cm5_cache"],
        config["frozen_head"],
        config["cm5"]["predictions"],
        config["cm5"]["ranking"],
    ):
        _validate_input(spec["path"], spec["sha256"], Path(spec["path"]).name)
    archives = config.get("l2_cm5", {})
    expected_uris = {} if cached_only else CM5_URIS
    if {split: entry["uri"] for split, entry in archives.items()} != expected_uris:
        raise ValueError("The embedding archive list differs from the intended stage")
    digests = [entry["inventory_sha256"] for entry in archives.values()]
    if stage in (STAGE, INTERACTION, MUTILS_CONTEXT):
        checksums = config["scores"]["sha256"]
        if config["scores"]["uri"] != SCORES_URI or checksums.keys() != {
            "slides.parquet",
            "tiles.parquet",
        }:
            raise ValueError("Expected the locked L2 score scan")
        digests.extend(checksums.values())
    elif "scores" in config:
        raise ValueError("This experiment does not use the score scan")
    if not all(re.fullmatch(r"[a-f0-9]{64}", digest) for digest in digests):
        raise ValueError("Expected SHA-256 inventory and score digests")

    source = f"{worker.replace('.', '/')}.py"
    mutils_dependencies = (
        "scripts/ml/run_l2_cm5_assay_weighting.py",
        "scripts/ml/run_l2_cm5_epithelial_support.py",
        "scripts/ml/run_l2_cm5_mutils_surrogate.py",
        "scripts/ml/run_l2_cm5_outside_core_diagnostic.py",
        "scripts/ml/run_l2_cm5_score_shape.py",
    )
    extras = {
        ROBUST: (
            "scripts/ml/run_l2_cm5_epithelial_support.py",
            "scripts/ml/run_l2_cm5_assay_weighting.py",
        ),
        INTERACTION: ("scripts/ml/run_l2_cm5_score_shape.py",),
        MUTILS_CONTEXT: mutils_dependencies,
        MUTILS_TIL_CONTEXT: (
            *mutils_dependencies,
            "scripts/ml/run_l2_cm5_mutils_context.py",
        ),
    }.get(stage, ())
    payload, payload_hash = _package_payload((*WORKER_FILES, *extras, source), content)
    scratch = f"/scratch/{stage}"
    pupil_env, pupil_setup = stage_pupil(config, stage, pupil_heads, scratch)
    if stage == MUTILS_TIL_CONTEXT:
        til_env, til_setup = _stage_pupil_bundle(
            config["til_pupil_heads"],
            til_pupil_heads,
            f"{scratch}/til-pupil-heads.npz",
            TIL_PUPIL_ENV,
        )
        pupil_env.update(til_env)
        pupil_setup += til_setup
    elif til_pupil_heads is not None or "til_pupil_heads" in config:
        raise ValueError("This stage does not use a TIL pupil bundle")
    resources = {"cpu": "4", "memory": "8Gi" if cached_only else "12Gi"}
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    dependencies = REQUIREMENTS if cached_only else (*REQUIREMENTS, *POOL_REQUIREMENTS)
    if stage in (MUTILS_CONTEXT, MUTILS_TIL_CONTEXT):
        dependencies = (*dependencies, "pillow==12.1.1")
    for dependency in (*dependencies, "threadpoolctl==3.6.0"):
        command.extend(("--with", dependency))
    command.extend(
        (
            "python",
            "-m",
            worker,
            "--config",
            CONFIG_NAME,
            *(("--scratch", scratch) if not cached_only else ()),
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
        resources | {"ephemeral-storage": "2Gi" if cached_only else "10Gi"},
        _cpu_settings("1", payload, mlflow=not cached_only) | pupil_env,
        pupil_setup + _worker_bootstrap(command, payload_hash, scratch, mapping),
        None,
        stage,
        resource_limits=resources,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=WORKERS, default=STAGE)
    parser.add_argument("--pupil-heads", type=Path)
    parser.add_argument("--til-pupil-heads", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            render(
                args.config,
                stage=args.stage,
                pupil_heads=args.pupil_heads,
                til_pupil_heads=args.til_pupil_heads,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
