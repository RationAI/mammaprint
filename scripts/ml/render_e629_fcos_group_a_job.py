"""Render the E629 Group A FCOS mitosis analysis CPU Job locally. Never submits it.

All inputs are already published and verified:
- E563 pooled H1 residual90 vectors & scores on PVC
- E613 per-tile H1 ridge contributions on PVC
- E584 L1 Laplacian-variance shard runs in MLflow
- Frozen FCOS-x101 fields & detections for train (32 shards) and val (1 run)

The test split is never referenced or opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
from scripts.ml.render_e584_h1_blur_filter_job import CARD as E584_CARD
from scripts.ml.render_e584_h1_blur_filter_job import shard_uris as e584_shard_uris
from scripts.ml.render_e613_h1_concept_contributions_job import JOB as E613_JOB
from scripts.ml.render_e613_h1_concept_review_packet_job import (
    VERIFIED_CONTRIBUTIONS_MANIFEST_SHA256,
)
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e629_fcos_group_a_analysis import (
    VAL_FCOS_RUN,
    VAL_FCOS_SUMMARY_BYTES,
    VAL_FCOS_SUMMARY_SHA256,
    refuse_test_or_invalid_runs,
)


JOB = "mammaprint-e629-fcos-group-a-analysis-20261211-r2"
ENTRY = "scripts.ml.run_e629_fcos_group_a_analysis"
E563_WITNESS = (
    "outputs/experiment-overview/evidence/"
    "e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
)
E492_LOCK = (
    "outputs/experiment-overview/evidence/e492-training-source-lock-20261206.json"
)
FCOS_TRAIN_CARD = "configs/data/features/mitosis_fcos_x101.yaml"
MANIFEST = "outputs/experiment-overview/evidence/e629-fcos-group-a-analysis.job.json"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/e629"
E563_MOUNT = "/e563"
E613_MOUNT = "/e613"
RESOURCES = {"cpu": "4", "memory": "12Gi"}


def _fcos_train_pins(root: Path = ROOT) -> tuple[dict[str, str], dict[str, int], str]:
    raw_card = (root / FCOS_TRAIN_CARD).read_bytes()
    card = yaml.safe_load(raw_card) or {}
    shard_runs = {str(k): str(v) for k, v in card.get("shard_runs", {}).items()}
    if set(shard_runs) != {str(i) for i in range(32)}:
        raise ValueError(f"{FCOS_TRAIN_CARD} must list exactly 32 training shards")
    lock = json.loads((root / E492_LOCK).read_bytes())
    lock_by_shard = {str(item["shard"]): item for item in lock["detector_shards"]}
    if set(lock_by_shard) != set(shard_runs):
        raise ValueError("E492 lock shards differ from FCOS training card")
    summary_bytes = {}
    for shard, run_id in shard_runs.items():
        if lock_by_shard[shard]["run_id"] != run_id:
            raise ValueError(f"Shard {shard} run ID disagrees with E492 lock")
        summary_bytes[shard] = int(lock_by_shard[shard]["bytes"])
    return shard_runs, summary_bytes, hashlib.sha256(raw_card).hexdigest()


def render(root: Path = ROOT) -> dict:
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config: dict = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    e563_raw = (root / E563_WITNESS).read_bytes()
    e563 = json.loads(e563_raw)
    config["e563"] = {
        "root": E563_MOUNT,
        "manifest_sha256": e563["manifest_sha256"],
        "head_sha256": e563["head_sha256"],
    }
    config["expected_baseline"] = {
        cohort: {
            metric: result["arm_metrics"]["h1_residual90"][metric]
            for metric in ("auroc", "index_mae", "strong_high_risk_misses")
        }
        for cohort, result in e563["cohorts"].items()
    }
    config["e613"] = {
        "root": E613_MOUNT,
        "manifest_sha256": VERIFIED_CONTRIBUTIONS_MANIFEST_SHA256,
    }
    train_runs, train_bytes, fcos_card_sha = _fcos_train_pins(root)
    config["fcos"] = {
        "train_card": FCOS_TRAIN_CARD,
        "train_card_sha256": fcos_card_sha,
        "train_shard_runs": train_runs,
        "train_summary_bytes": train_bytes,
        "val_run_id": VAL_FCOS_RUN,
        "val_summary_bytes": VAL_FCOS_SUMMARY_BYTES,
        "val_summary_sha256": VAL_FCOS_SUMMARY_SHA256,
    }
    e584_shards, e584_card_sha, pending = e584_shard_uris(root)
    if pending:
        raise ValueError(f"{E584_CARD} still holds unpublished <run_id> placeholders")
    config["e584_scores"] = {
        "card": E584_CARD,
        "card_sha256": e584_card_sha,
        "shards": e584_shards,
    }
    refuse_test_or_invalid_runs(config)
    config_text = json.dumps(config, sort_keys=True)

    paths = (
        "ml/__init__.py",
        "ml/ridge_screening.py",
        "preprocessing/__init__.py",
        "preprocessing/slide_statistics.py",
        "scripts/ml/e563_ridge_helpers.py",
        "scripts/ml/fit_magnification_mask_screen.py",
        "scripts/ml/magnification_mask_policies.py",
        "scripts/ml/pool_magnification_masks.py",
        "scripts/ml/record_families.py",
        ENTRY.replace(".", "/") + ".py",
    )
    payload, archive_sha = _package_payload(paths, config_text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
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
            "--threads",
            "4",
        )
    )
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "scope": "e629-fcos-group-a-a3-a4-a2l1-train-val-only-no-test",
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        PREFIX + "prerequisite-jobs": f"E563 ({E563_JOB}), E613 ({E613_JOB}), E584 stage 1",
        PREFIX + "e563-manifest-sha256": e563["manifest_sha256"],
        PREFIX + "e613-manifest-sha256": VERIFIED_CONTRIBUTIONS_MANIFEST_SHA256,
        PREFIX + "card-sha256-mitosis-fcos": fcos_card_sha,
        PREFIX + "card-sha256-laplacian-variance": e584_card_sha,
    }
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        annotations,
        RESOURCES,
        settings,
        _worker_bootstrap(command, archive_sha, SCRATCH),
        None,
        "e629-fcos-group-a",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": source_path,
            "readOnly": True,
        }
        for filename, source_path, _ in inputs.values()
    ] + [
        {
            "name": "results",
            "mountPath": E563_MOUNT,
            "subPath": f"{PROJECT}/{E563_JOB}",
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": E613_MOUNT,
            "subPath": f"{PROJECT}/{E613_JOB}",
            "readOnly": True,
        },
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help=f"Write {MANIFEST}")
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        (ROOT / MANIFEST).write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
