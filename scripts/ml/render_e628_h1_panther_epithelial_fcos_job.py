"""Render the E628 orthogonal-combo (PANTHER+epithelial+FCOS) CPU Job locally. Never submits it."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import RUNTIME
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


def _minimal_package(entry: str, root: Path = ROOT) -> tuple[str, ...]:
    """Collect the exact local import closure of ``entry`` without legacy L2 bloat."""
    todo = [entry.replace(".", "/") + ".py"]
    found: set[str] = set()
    while todo:
        path = todo.pop()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse((Path(root) / path).read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module] + [
                    f"{node.module}.{alias.name}" for alias in node.names
                ]
            for name in names:
                candidate = name.replace(".", "/") + ".py"
                if (Path(root) / candidate).is_file():
                    todo.append(candidate)
    inits = {
        f"{pkg}/__init__.py"
        for pkg in ("ml", "preprocessing")
        if any(p.startswith(f"{pkg}/") for p in found)
    }
    return tuple(sorted(found | inits))


JOB = "mammaprint-e628-h1-panther-epithelial-fcos-20261211"
ENTRY = "scripts.ml.run_e628_h1_panther_epithelial_fcos"
CARD = "configs/data/embedded/cancer_mask_5_h_optimus_1/l1.yaml"
E563_WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
E565_WITNESS = "outputs/experiment-overview/evidence/e565-h1-epithelial-weighting-aggregate-20261210.json"
FCOS_LOCK = "outputs/experiment-overview/evidence/e492-training-source-lock-20261206.json"
FCOS_LOCK_SHA = "d38b1a557b5cf27c5ba555e8456228bb39718efdf4a418abb4d6650c13d2a005"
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
    lock_bytes = (root / FCOS_LOCK).read_bytes()
    if hashlib.sha256(lock_bytes).hexdigest() != FCOS_LOCK_SHA:
        raise ValueError("E492 FCOS lock SHA-256 mismatch")

    e563 = json.loads(e563_bytes)
    e565 = json.loads(e565_bytes)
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
        'if ! "$@" 2>/scratch/worker/e628.private.stderr; then '
        "printf '%s\\n' 'E628 orthogonal-combo worker failed.' >&2; exit 1; fi"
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
            PREFIX + "scope": "e628-h1-l1-cm5-residual90-panther-epithelial-fcos-dev-only",
            PREFIX + "e563-aggregate-sha256": hashlib.sha256(e563_bytes).hexdigest(),
            PREFIX + "e565-aggregate-sha256": hashlib.sha256(e565_bytes).hexdigest(),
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
        "e628-h1-panther-epithelial-fcos",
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
