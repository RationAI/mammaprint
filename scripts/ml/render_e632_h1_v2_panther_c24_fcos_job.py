"""Render the E632 PANTHER C=24 multi-seed + Virchow2 + FCOS CPU Job locally. Never submits it."""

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


JOB = "mammaprint-e632-h1-v2-panther-c24-fcos-20261211-r2"
ENTRY = "scripts.ml.run_e632_h1_v2_panther_c24_fcos"
H1_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml"
V2_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90/l1.yaml"
E563_WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"


def render(root: Path = ROOT) -> dict:
    root = Path(root)
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config: dict = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }

    e563 = json.loads((root / E563_WITNESS).read_bytes())
    lock_bytes = (root / FCOS_LOCK).read_bytes()
    if hashlib.sha256(lock_bytes).hexdigest() != FCOS_LOCK_SHA:
        raise ValueError("E492 FCOS lock SHA-256 mismatch")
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

    v2_card_bytes = (root / V2_CARD).read_bytes()
    v2_uris = {
        split: yaml.safe_load(v2_card_bytes)["uris"][split]
        for split in ("train", "val")
    }
    v2_inv = e563["archive_inputs"]["virchow2_residual90"]
    for split, uri in v2_uris.items():
        if uri != v2_inv[split]["uri"]:
            raise ValueError(f"Virchow2 {split} URI differs from verified E563 receipt")

    config["h1_archive"] = {"uris": h1_uris, "inventory": h1_inv}
    config["v2_archive"] = {"uris": v2_uris, "inventory": v2_inv}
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
    config["baseline"] = {
        name: {
            metric: cohort["arm_metrics"]["h1_residual90"][metric]
            for metric in ("auroc", "index_mae")
        }
        for name, cohort in e563["cohorts"].items()
    }

    config_text = json.dumps(config, sort_keys=True)
    paths = _minimal_package(ENTRY, root)
    payload, archive_sha = _package_payload(paths, config_text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS, "scikit-learn")):
        command.extend(("--with", requirement))
    command.extend(
        ("python", "-m", ENTRY, "--config", CONFIG_NAME, "--scratch", SCRATCH)
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/e632.private.stderr; then '
        "printf '%s\\n' 'E632 multi-seed/V2/FCOS PANTHER worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings("4", payload, mlflow=True)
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
            PREFIX + "scope": "e632-h1-v2-panther-c24-multiseed-fcos-dev-only",
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "card-sha256-h1-residual90": hashlib.sha256(
                h1_card_bytes
            ).hexdigest(),
            PREFIX + "card-sha256-v2-residual90": hashlib.sha256(
                v2_card_bytes
            ).hexdigest(),
            PREFIX + "fcos-lock-sha256": FCOS_LOCK_SHA,
            PREFIX + "output": "aggregate-json-stdout",
        },
        {"cpu": "4", "memory": "20Gi"},
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH
        ),
        None,
        "e632-h1-v2-panther-c24-fcos",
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
            "subPath": source,
            "readOnly": True,
        }
        for filename, source, _ in inputs.values()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", help="Write the Job manifest to this path.")
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        Path(args.write).write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
