"""Render the E634 tissue-only PANTHER C=24 & CM5+tissue joint CPU Job locally. Never submits it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import RUNTIME
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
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


JOB = "mammaprint-e634-h1-tissue-panther-20261211-r2"
ENTRY = "scripts.ml.run_e634_h1_tissue_panther"
CM5_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml"
TISSUE_CARD = "configs/data/embedded/tissue_only_qc_residual90_h_optimus_1/l1.yaml"
E563_WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
E595_FIT_WITNESS = "outputs/experiment-overview/evidence/e595-e596-h1-tissue-residual90-fit-aggregate-20261211.json"
E621_WITNESS = "outputs/experiment-overview/evidence/e621-h1-panther-ablation-aggregate-20261211.json"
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
    e595_fit = json.loads((root / E595_FIT_WITNESS).read_bytes())
    e621 = json.loads((root / E621_WITNESS).read_bytes())

    cm5_card_bytes = (root / CM5_CARD).read_bytes()
    cm5_uris = {
        split: yaml.safe_load(cm5_card_bytes)["uris"][split]
        for split in ("train", "val")
    }
    cm5_inv = e563["archive_inputs"]["h1_residual90"]
    for split, uri in cm5_uris.items():
        if uri != cm5_inv[split]["uri"]:
            raise ValueError(f"CM5 {split} URI differs from verified E563 receipt")

    tissue_card_bytes = (root / TISSUE_CARD).read_bytes()
    tissue_uris = {
        split: yaml.safe_load(tissue_card_bytes)["uris"][split]
        for split in ("train", "val")
    }
    tissue_inv = e595_fit["tissue_inputs"]
    for split, uri in tissue_uris.items():
        if uri != tissue_inv[split]["uri"]:
            raise ValueError(f"Tissue {split} URI differs from verified E595 receipt")

    config["cm5_archive"] = {"uris": cm5_uris, "inventory": cm5_inv}
    config["tissue_archive"] = {"uris": tissue_uris, "inventory": tissue_inv}
    config["baseline"] = {
        name: {
            metric: cohort["arm_metrics"]["h1_residual90"][metric]
            for metric in ("auroc", "index_mae")
        }
        for name, cohort in e563["cohorts"].items()
    }
    config["e621_c24"] = {
        name: {
            metric: cohort["arm_metrics"]["panther_c24_concat_mean"][metric]
            for metric in ("auroc", "index_mae")
        }
        for name, cohort in e621["cohorts"].items()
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
        'if ! "$@" 2>/scratch/worker/e634.private.stderr; then '
        "printf '%s\\n' 'E634 tissue PANTHER worker failed.' >&2; exit 1; fi"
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
            PREFIX + "scope": "e634-h1-l1-tissue-panther-c24-mask-free-and-joint-dev-only",
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "card-sha256-h1-cm5-residual90": hashlib.sha256(
                cm5_card_bytes
            ).hexdigest(),
            PREFIX + "card-sha256-h1-tissue-residual90": hashlib.sha256(
                tissue_card_bytes
            ).hexdigest(),
            PREFIX + "output": "aggregate-json-stdout",
        },
        {"cpu": "4", "memory": "16Gi"},
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH
        ),
        None,
        "e634-h1-tissue-panther",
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
