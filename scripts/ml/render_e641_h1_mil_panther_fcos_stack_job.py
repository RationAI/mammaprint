"""Render the E641 Attention MIL x PANTHER+FCOS stacking CPU Job locally. Never submits it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import RUNTIME
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import (
    CARD,
    E563_WITNESS,
    E565_WITNESS,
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


JOB = "mammaprint-e641-h1-mil-panther-fcos-stack-20261212"
ENTRY = "scripts.ml.run_e641_h1_mil_panther_fcos_stack"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
RESOURCES = {"cpu": "4", "memory": "16Gi"}
E631_WITNESS = "outputs/experiment-overview/evidence/e631-h1-abmil-antigrok-oof-summary-20261212.json"
E635_WITNESS = "outputs/experiment-overview/evidence/e635-h1-identity-attention-oof-summary-20261212.json"
E636_WITNESS = "outputs/experiment-overview/evidence/e636-h1-panther-multiscale-epi-fcos-results-20261212.json"
E631_FITS_SUBPATH = "mammaprint/grokking-diagnostics/e631-h1-abmil-antigrok-oof-20261211/fits"
E635_FITS_SUBPATH = "mammaprint/grokking-diagnostics/e635-h1-identity-attention-oof-20261212/fits"


def render(root: Path = ROOT) -> dict:
    root = Path(root)
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config: dict = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    config["e631_fits_dir"] = "/fit-input/e631-fits"
    config["e635_fits_dir"] = "/fit-input/e635-fits"

    e563_bytes = (root / E563_WITNESS).read_bytes()
    e565_bytes = (root / E565_WITNESS).read_bytes()
    e631_bytes = (root / E631_WITNESS).read_bytes()
    e635_bytes = (root / E635_WITNESS).read_bytes()
    e636_bytes = (root / E636_WITNESS).read_bytes()
    lock_bytes = (root / FCOS_LOCK).read_bytes()
    if hashlib.sha256(lock_bytes).hexdigest() != FCOS_LOCK_SHA:
        raise ValueError("E492 FCOS lock SHA-256 mismatch")

    e563 = json.loads(e563_bytes)
    e565 = json.loads(e565_bytes)
    e631 = json.loads(e631_bytes)
    e635 = json.loads(e635_bytes)
    e636 = json.loads(e636_bytes)
    lock = json.loads(lock_bytes)

    card_bytes = (root / CARD).read_bytes()
    published = yaml.safe_load(card_bytes)["uris"]
    uris = {split: published[split] for split in ("train", "val")}
    inventory = e565["archive_inputs"]
    for split, uri in uris.items():
        if uri != inventory[split]["uri"]:
            raise ValueError(f"{split} URI differs from verified E565 parent receipt")

    config["archive"] = {"uris": uris, "inventory": inventory}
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

    def _pick(metrics_obj: dict) -> dict[str, float]:
        return {m: float(metrics_obj[m]) for m in ("auroc", "index_mae")}

    config["witness"] = {
        "grouped_oof_1428": {
            "bootstrap_draw_sha256": e563["cohorts"]["grouped_oof_1428"][
                "bootstrap_draw_sha256"
            ],
            "arms": {
                "uniform": _pick(
                    e563["cohorts"]["grouped_oof_1428"]["arm_metrics"]["h1_residual90"]
                ),
                "panther_c24_epi": _pick(
                    e636["cohorts"]["grouped_oof_1428"]["arm_metrics"][
                        "panther_c24_epi"
                    ]
                ),
                "panther_c24_epi_plus_fcos_inter": _pick(
                    e636["cohorts"]["grouped_oof_1428"]["arm_metrics"][
                        "panther_c24_epi_plus_fcos_inter"
                    ]
                ),
                "e631_abmil": _pick(
                    e631["arms"]["e631_antigrok_512_cos"]["oof_ensemble_metrics"]
                ),
                "e635_head_reg": _pick(
                    e635["arms"]["e635_id_attn_head_reg"]["oof_ensemble_metrics"]
                ),
                "e635_nominal": _pick(
                    e635["arms"]["e635_id_attn_nominal"]["oof_ensemble_metrics"]
                ),
            },
        },
        "validation_304": {
            "bootstrap_draw_sha256": e563["cohorts"]["validation_304"][
                "bootstrap_draw_sha256"
            ],
            "arms": {
                "uniform": _pick(
                    e563["cohorts"]["validation_304"]["arm_metrics"]["h1_residual90"]
                ),
                "panther_c24_epi": _pick(
                    e636["cohorts"]["validation_304"]["arm_metrics"]["panther_c24_epi"]
                ),
                "panther_c24_epi_plus_fcos_inter": _pick(
                    e636["cohorts"]["validation_304"]["arm_metrics"][
                        "panther_c24_epi_plus_fcos_inter"
                    ]
                ),
                "e631_abmil": _pick(
                    e631["arms"]["e631_antigrok_512_cos"][
                        "archived_val_ensemble_metrics"
                    ]
                ),
                "e635_head_reg": _pick(
                    e635["arms"]["e635_id_attn_head_reg"][
                        "archived_val_ensemble_metrics"
                    ]
                ),
                "e635_nominal": _pick(
                    e635["arms"]["e635_id_attn_nominal"][
                        "archived_val_ensemble_metrics"
                    ]
                ),
            },
        },
    }

    config_text = json.dumps(config, sort_keys=True)
    paths = _minimal_package(ENTRY, root)
    payload, archive_sha = _package_payload(paths, config_text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        ("python", "-m", ENTRY, "--config", CONFIG_NAME, "--scratch", SCRATCH)
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/e641.private.stderr; then '
        'stage=$(cat /scratch/artifacts/e641.stage 2>/dev/null || echo startup); '
        "printf 'E641 Attention MIL x PANTHER+FCOS stacker failed at stage %s.\\n' \"$stage\" >&2; exit 1; fi"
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
            PREFIX + "scope": "e641-h1-l1-cm5-residual90-mil-panther-c24-epi-fcos-stack-dev-only",
            PREFIX + "e563-aggregate-sha256": hashlib.sha256(e563_bytes).hexdigest(),
            PREFIX + "e631-aggregate-sha256": hashlib.sha256(e631_bytes).hexdigest(),
            PREFIX + "e635-aggregate-sha256": hashlib.sha256(e635_bytes).hexdigest(),
            PREFIX + "e636-aggregate-sha256": hashlib.sha256(e636_bytes).hexdigest(),
            PREFIX + "e492-fcos-lock-sha256": FCOS_LOCK_SHA,
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "card-sha256-h1-cm5-parent": hashlib.sha256(
                card_bytes
            ).hexdigest(),
            PREFIX + "output": "aggregate-json-stdout",
        },
        RESOURCES,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH
        ),
        None,
        "e641-h1-mil-panther-fcos-stack",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] = True
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = (
        [
            {
                "name": "results",
                "mountPath": f"/fit-input/{filename}",
                "subPath": source_path,
                "readOnly": True,
            }
            for filename, source_path, _ in inputs.values()
        ]
        + [
            {
                "name": "results",
                "mountPath": "/fit-input/e631-fits",
                "subPath": E631_FITS_SUBPATH,
                "readOnly": True,
            },
            {
                "name": "results",
                "mountPath": "/fit-input/e635-fits",
                "subPath": E635_FITS_SUBPATH,
                "readOnly": True,
            },
            {"name": "scratch", "mountPath": "/scratch"},
        ]
    )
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
