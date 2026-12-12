"""Render the E633 PANTHER C=24 xOpat spatial prototype maps CPU Job locally. Never submits it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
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
from scripts.ml.run_e633_h1_panther_xopat_maps import (
    CM5_SELECTION_DIGEST,
    CM5_SELECTION_RUN,
    DEFAULT_XOPAT_URL,
)


JOB = "mammaprint-e633-h1-panther-xopat-maps-20261212-r3"
ENTRY = "scripts.ml.run_e633_h1_panther_xopat_maps"
CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml"
E563_WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
EXTRA_REQUIREMENTS = (
    "tifffile",
    "openslide-python==1.4.3",
    "openslide-bin==4.0.1.2",
    "ratiopath @ git+https://github.com/RationAI/ratiopath.git@8eb007e86388767193e73e89a0743f60254af9ec",
)


def render(root: Path = ROOT) -> dict:
    root = Path(root)
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config: dict = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    recorded = json.loads((root / E563_WITNESS).read_bytes())
    card_bytes = (root / CARD).read_bytes()
    train_uri = yaml.safe_load(card_bytes)["uris"]["train"]
    inventory = recorded["archive_inputs"]["h1_residual90"]
    if train_uri != inventory["train"]["uri"]:
        raise ValueError("Train URI differs from verified E563 receipt")

    config["archive"] = {
        "uris": {
            "train": train_uri,
            "val": yaml.safe_load(card_bytes)["uris"]["val"],
        },
        "inventory": inventory,
    }
    config["baseline"] = {
        "grouped_oof_1428": {
            metric: recorded["cohorts"]["grouped_oof_1428"]["arm_metrics"]["h1_residual90"][metric]
            for metric in ("auroc", "index_mae")
        }
    }
    config["mlflow_experiment_id"] = "3"
    config["xopat_url"] = DEFAULT_XOPAT_URL

    config_text = json.dumps(config, sort_keys=True)
    paths = _minimal_package(ENTRY, root)
    payload, archive_sha = _package_payload(paths, config_text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS, *EXTRA_REQUIREMENTS)):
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
            "--output",
            f"/fit-output/{JOB}",
        )
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/e633.private.stderr; then '
        'stage=$(cat /scratch/artifacts/e633.stage 2>/dev/null || echo startup); '
        "printf 'E633 PANTHER xOpat maps worker failed at stage %s.\\n' \"$stage\" >&2; exit 1; fi"
    )
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
        GIT_TERMINAL_PROMPT="0",
    )
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX + "scope": "e633-h1-panther-c24-xopat-spatial-maps-train-only",
            PREFIX + "source-payload-sha256": archive_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
            PREFIX + "card-sha256-h1-residual90": hashlib.sha256(
                card_bytes
            ).hexdigest(),
            PREFIX + "cm5-selection-run": CM5_SELECTION_RUN,
            PREFIX + "cm5-selection-digest": CM5_SELECTION_DIGEST,
            PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
            PREFIX + "mlflow-tracking-uri": "http://mlflow-s3.rationai-mlflow",
        },
        {"cpu": "4", "memory": "16Gi"},
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH
        ),
        None,
        "e633-h1-panther-xopat-maps",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"].append(
        {
            "name": "wsi-data",
            "persistentVolumeClaim": {"claimName": "data-ro", "readOnly": True},
        }
    )
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    # Pin the internal S3-backed MLflow tracking URI used by xOpat reports.
    container["env"] = [
        e for e in container["env"] if e.get("name") != "MLFLOW_TRACKING_URI"
    ] + [{"name": "MLFLOW_TRACKING_URI", "value": "http://mlflow-s3.rationai-mlflow"}]
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": source,
            "readOnly": True,
        }
        for filename, source, _ in inputs.values()
    ] + [
        {
            "name": "wsi-data",
            "mountPath": "/mnt/data/MOU/breast/mammaprint",
            "subPath": "MOU/breast/mammaprint",
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": "/mnt/projects/quality_control/resampled_mammaprint",
            "subPath": "quality_control/resampled_mammaprint",
            "readOnly": True,
        },
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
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
