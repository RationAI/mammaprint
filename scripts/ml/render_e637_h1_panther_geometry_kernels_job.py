"""Render the E637 spherical geometry + centered SD + non-linear PANTHER C=24 kernel Job. Never submits it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import RUNTIME
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import (
    FCOS_LOCK,
    FCOS_LOCK_SHA,
    _minimal_package,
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


JOB = "mammaprint-e637-h1-panther-geometry-kernels-20261212"
ENTRY = "scripts.ml.run_e637_h1_panther_geometry_kernels"
H1_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml"
E563_WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
E621_WITNESS = "outputs/experiment-overview/evidence/e621-h1-panther-ablation-aggregate-20261211.json"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
RESOURCES = {"cpu": "4", "memory": "16Gi"}


def render(root: Path = ROOT) -> dict:
    root = Path(root)
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config: dict = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }

    e563_bytes = (root / E563_WITNESS).read_bytes()
    e621_bytes = (root / E621_WITNESS).read_bytes()
    lock_bytes = (root / FCOS_LOCK).read_bytes()
    if hashlib.sha256(lock_bytes).hexdigest() != FCOS_LOCK_SHA:
        raise ValueError("E492 FCOS lock SHA-256 mismatch")

    e563 = json.loads(e563_bytes)
    e621 = json.loads(e621_bytes)
    lock = json.loads(lock_bytes)

    h1_card_bytes = (root / H1_CARD).read_bytes()
    h1_uris = {
        split: yaml.safe_load(h1_card_bytes)["uris"][split]
        for split in ("train", "val")
    }
    h1_inv = e563["archive_inputs"]["h1_residual90"]
    for split, uri in h1_uris.items():
        if uri != h1_inv[split]["uri"]:
            raise ValueError(f"H1 {split} URI differs from verified E563 receipt")

    config["archive"] = {"uris": h1_uris, "inventory": h1_inv}
    config["fcos"] = {
        "canonical_training_order_sha256": lock["canonical_training_order_sha256"],
        "train_numeric_witness_sha256": lock[
            "detector_training_numeric_witness_sha256"
        ],
        "train_shards": [
            {
                "shard": s["shard"],
                "run_id": s["run_id"],
                "bytes": s["bytes"],
                "training_rows": s["training_rows"],
                "numeric_witness_sha256": s["numeric_witness_sha256"],
            }
            for s in lock["detector_shards"]
        ],
    }
    config["witness"] = {
        "e563": {
            cohort: {
                "arm_metrics": {
                    "h1_residual90": {
                        m: e563["cohorts"][cohort]["arm_metrics"]["h1_residual90"][m]
                        for m in ("auroc", "index_mae")
                    }
                },
                "bootstrap_draw_sha256": e563["cohorts"][cohort][
                    "bootstrap_draw_sha256"
                ],
            }
            for cohort in ("grouped_oof_1428", "validation_304")
        },
        "e621_c24": {
            cohort: {
                m: e621["cohorts"][cohort]["arm_metrics"]["panther_c24_concat_mean"][m]
                for m in ("auroc", "index_mae")
            }
            for cohort in ("grouped_oof_1428", "validation_304")
        },
    }

    config_text = json.dumps(config, sort_keys=True)
    paths = _minimal_package(ENTRY, root)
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
            "--scratch",
            SCRATCH,
            "--threads",
            RESOURCES["cpu"],
        )
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/e637.private.stderr; then '
        'stage=$(cat /scratch/artifacts/e637.stage 2>/dev/null || echo startup); '
        "printf 'E637 PANTHER geometry/kernel worker failed at stage %s.\\n' \"$stage\" >&2; exit 1; fi"
    )
    settings = _cpu_settings(RESOURCES["cpu"], payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX + "scope": "e637-h1-l1-cm5-residual90-panther-c24-geometry-kernels-dev-only",
            PREFIX + "e563-aggregate-sha256": hashlib.sha256(e563_bytes).hexdigest(),
            PREFIX + "e621-aggregate-sha256": hashlib.sha256(e621_bytes).hexdigest(),
            PREFIX + "e492-fcos-lock-sha256": FCOS_LOCK_SHA,
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "card-sha256-h1-residual90": hashlib.sha256(
                h1_card_bytes
            ).hexdigest(),
            PREFIX + "output": "aggregate-json-stdout",
        },
        RESOURCES,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH
        ),
        None,
        "e637-h1-panther-geometry-kernels",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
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
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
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
