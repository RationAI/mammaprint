"""Render the E644 E597 3x3 CM5 opening + E636 PANTHER + FCOS CPU Job locally. Never submits it."""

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


JOB = "mammaprint-e644-h1-e597-opening-panther-fcos-20261213-r2"
ENTRY = "scripts.ml.run_e644_h1_e597_opening_panther_fcos"
SELECTION_URI = (
    "mlflow-artifacts:/3/6d2c5bc4b2de4f2b9ef5987a163f2518/artifacts/selection"
)
CM5_TILER_CARD = "configs/data/tiled/cancer_mask_5/l1.yaml"
E597_WITNESS = "outputs/experiment-overview/evidence/e597-h1-isolated-tiles-aggregate-20261211.json"
E636_WITNESS = "outputs/experiment-overview/evidence/e636-h1-panther-multiscale-epi-fcos-results-20261212.json"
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
    e565_bytes = (root / E565_WITNESS).read_bytes()
    e597_bytes = (root / E597_WITNESS).read_bytes()
    e636_bytes = (root / E636_WITNESS).read_bytes()
    lock_bytes = (root / FCOS_LOCK).read_bytes()
    if hashlib.sha256(lock_bytes).hexdigest() != FCOS_LOCK_SHA:
        raise ValueError("E492 FCOS lock SHA-256 mismatch")

    e563 = json.loads(e563_bytes)
    e565 = json.loads(e565_bytes)
    e597 = json.loads(e597_bytes)
    e636 = json.loads(e636_bytes)
    lock = json.loads(lock_bytes)

    card_bytes = (root / CARD).read_bytes()
    published = yaml.safe_load(card_bytes)["uris"]
    uris = {split: published[split] for split in ("train", "val")}
    inventory = e565["archive_inputs"]
    for split, uri in uris.items():
        if uri != inventory[split]["uri"]:
            raise ValueError(f"{split} URI differs from verified E565 parent receipt")

    tiler_card_bytes = (root / CM5_TILER_CARD).read_bytes()
    tiler_uri = (yaml.safe_load(tiler_card_bytes) or {}).get("raw_uris", {}).get("all")
    if (
        not isinstance(tiler_uri, str)
        or "<" in tiler_uri
        or tiler_uri != e597["cm5_tiler"]["uri"]
    ):
        raise ValueError("CM5 tiler card URI differs from verified E597 receipt")

    config["archive"] = {"uris": uris, "inventory": inventory}
    config["selection"] = {
        "uri": SELECTION_URI,
        "tiler": tiler_uri,
        "expected_tiler": {
            name: e597["cm5_tiler"][name] for name in ("slides", "tiles")
        },
    }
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
        "e565": {
            cohort: {
                "arm_metrics": {
                    "epithelial_weighted": {
                        m: e565["cohorts"][cohort]["arm_metrics"][
                            "epithelial_weighted"
                        ][m]
                        for m in ("auroc", "index_mae")
                    }
                }
            }
            for cohort in ("grouped_oof_1428", "validation_304")
        },
        "e597": {
            cohort: {
                "arm_metrics": {
                    "opened": {
                        m: e597["cohorts"][cohort]["arm_metrics"]["opened"][m]
                        for m in ("auroc", "index_mae")
                    }
                }
            }
            for cohort in ("grouped_oof_1428", "validation_304")
        },
        "e636": {
            cohort: {
                "arm_metrics": {
                    arm: {
                        m: e636["cohorts"][cohort]["arm_metrics"][arm][m]
                        for m in ("auroc", "index_mae")
                    }
                    for arm in (
                        "panther_c24_epi_plus_fcos_inter",
                        "panther_ms_c16_24_32_epi_plus_fcos_inter",
                    )
                }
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
        'if ! "$@" 2>/scratch/worker/e644.private.stderr; then '
        'stage=$(cat /scratch/artifacts/e644.stage 2>/dev/null || echo startup); '
        'err=$(tail -n 1 /scratch/worker/e644.private.stderr 2>/dev/null | cut -c1-160 || true); '
        "printf 'E644 opening+PANTHER+FCOS worker failed at stage %s (%s).\\n' \"$stage\" \"$err\" >&2; exit 1; fi"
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
            PREFIX + "scope": "e644-h1-e597-opening-e636-panther-fcos-dev-only",
            PREFIX + "e563-aggregate-sha256": hashlib.sha256(e563_bytes).hexdigest(),
            PREFIX + "e565-aggregate-sha256": hashlib.sha256(e565_bytes).hexdigest(),
            PREFIX + "e597-aggregate-sha256": hashlib.sha256(e597_bytes).hexdigest(),
            PREFIX + "e636-aggregate-sha256": hashlib.sha256(e636_bytes).hexdigest(),
            PREFIX + "e492-fcos-lock-sha256": FCOS_LOCK_SHA,
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "card-sha256-h1-cm5-parent": hashlib.sha256(
                card_bytes
            ).hexdigest(),
            PREFIX + "card-sha256-cm5-tiler": hashlib.sha256(
                tiler_card_bytes
            ).hexdigest(),
            PREFIX + "output": "aggregate-json-stdout",
        },
        RESOURCES,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH
        ),
        None,
        "e644-h1-e597-opening-panther-fcos",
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
