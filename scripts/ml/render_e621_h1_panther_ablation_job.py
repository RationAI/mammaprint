"""Render the E621 PANTHER scaling/ablation/block-ridge CPU Job locally. Never submits it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, RUNTIME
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


JOB = "mammaprint-e621-h1-panther-ablation-20261211"
ENTRY = "scripts.ml.run_e621_h1_panther_ablation"
CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml"
WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"


def render(root: Path = ROOT) -> dict:
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config: dict = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    recorded = json.loads((Path(root) / WITNESS).read_bytes())
    card_bytes = (Path(root) / CARD).read_bytes()
    published = yaml.safe_load(card_bytes)["uris"]
    uris = {split: published[split] for split in ("train", "val")}
    inventory = recorded["archive_inputs"]["h1_residual90"]
    for split, uri in uris.items():
        if uri != inventory[split]["uri"]:
            raise ValueError(f"{split} URI differs from verified E563 receipt")
    config["archive"] = {"uris": uris, "inventory": inventory}
    config["baseline"] = {
        name: {
            metric: cohort["arm_metrics"]["h1_residual90"][metric]
            for metric in ("auroc", "index_mae")
        }
        for name, cohort in recorded["cohorts"].items()
    }
    config_text = json.dumps(config, sort_keys=True)
    paths = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/run_e563_h1_residual90_ridge.py",
        "scripts/ml/run_e619_h1_panther_pooling.py",
        ENTRY.replace(".", "/") + ".py",
    )
    payload, archive_sha = _package_payload(paths, config_text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS, "scikit-learn")):
        command.extend(("--with", requirement))
    command.extend(
        ("python", "-m", ENTRY, "--config", CONFIG_NAME, "--scratch", SCRATCH)
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/e621.private.stderr; then '
        "printf '%s\\n' 'E621 PANTHER ablation worker failed.' >&2; exit 1; fi"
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
            PREFIX + "scope": "e621-h1-l1-cm5-residual90-panther-scaling-ablation-dev-only",
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "card-sha256-h1-residual90": hashlib.sha256(
                card_bytes
            ).hexdigest(),
            PREFIX + "output": "aggregate-json-stdout",
        },
        {"cpu": "4", "memory": "12Gi"},
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH
        ),
        None,
        "e621-h1-panther-ablation",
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
    parser.add_argument("--write", type=Path, help="Write the manifest to this path")
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
