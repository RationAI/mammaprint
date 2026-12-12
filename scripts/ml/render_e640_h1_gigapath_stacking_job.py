"""Render the E640 CPU Job manifest locally (blocked draft until E573 shard 3 is published on the card, submission-ready once published). Never submits it."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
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
from scripts.ml.run_e638_published_encoder_stacking import E563_POOLED_FILES


JOB = "mammaprint-e640-h1-gigapath-stacking-20261212"
ENTRY = "scripts.ml.run_e640_h1_gigapath_stacking"
EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
E563_WITNESS = EVIDENCE / "e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
COORD_WITNESS = EVIDENCE / "h1-parse-residual90-aggregate-20261210.json"
H1_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml"
V2_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90/l1.yaml"
GIGA_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_prov_gigapath/l1.yaml"
E563_INPUT = "/fit-input/e563"
SCRATCH = "/scratch/artifacts"
PREFIX = "mammaprint.rationai.org/"
RESOURCES = {"cpu": "4", "memory": "12Gi"}
RUN_ID = re.compile(r"^[a-f0-9]{32}$")


def render(root: Path = ROOT) -> dict:
    root = Path(root)
    e563 = json.loads((root / E563_WITNESS.relative_to(ROOT)).read_bytes())
    custody = json.loads((root / COORD_WITNESS.relative_to(ROOT)).read_bytes())["custody"]

    giga_bytes = (root / GIGA_CARD).read_bytes()
    giga_card = yaml.safe_load(giga_bytes)
    giga_shards: dict[str, str] = {}
    pending: list[str] = []
    for sid in ("0", "1", "2", "3"):
        rid = str(giga_card.get("shard_runs", {}).get(sid, "<run_id>"))
        if RUN_ID.fullmatch(rid):
            giga_shards[sid] = f"mlflow-artifacts:/3/{rid}/artifacts"
        else:
            giga_shards[sid] = f"mlflow-artifacts:/3/{rid}/artifacts"
            pending.append(f"E573-shard-{sid}")

    ready = not pending
    job_name = JOB if ready else f"{JOB}-blocked-draft"

    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config: dict = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    config["e563"] = {
        "directory": E563_INPUT,
        "manifest_sha256": e563["manifest_sha256"],
    }
    config["prov_gigapath"] = {
        "card": GIGA_CARD,
        "card_sha256": hashlib.sha256(giga_bytes).hexdigest(),
        "shards": giga_shards,
    }
    config["residual90"] = {
        split: {
            "tiles": info["shared_clean_tiles_per_modality"],
            "sha256": info["shared_clean_coordinate_sets_sha256"],
        }
        for split, info in custody.items()
    }
    config["witnesses"] = {
        cohort: {
            arm: {
                metric: e563["cohorts"][cohort]["arm_metrics"][arm][metric]
                for metric in ("auroc", "index_mae")
            }
            for arm in ("h1_residual90", "virchow2_residual90")
        }
        for cohort in ("grouped_oof_1428", "validation_304")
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
            "--output",
            f"/fit-output/{job_name}",
            "--scratch",
            SCRATCH,
        )
    )
    protected = (
        f'if ! "$@" 2>/fit-output/.{job_name}.private.stderr; then '
        "printf '%s\\n' 'E640 H1 + Prov-GigaPath stacking worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings(RESOURCES["cpu"], payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    mounts = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": subpath,
            "readOnly": True,
        }
        for filename, subpath, _ in inputs.values()
    ]
    for filename in ("manifest.json", *E563_POOLED_FILES.values()):
        mounts.append(
            {
                "name": "results",
                "mountPath": f"{E563_INPUT}/{filename}",
                "subPath": f"{PROJECT}/{E563_JOB}/{filename}",
                "readOnly": True,
            }
        )
    mounts.extend(
        (
            {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
            {"name": "scratch", "mountPath": "/scratch"},
        )
    )
    annotations = {
        f"{PREFIX}experiment": "E640",
        f"{PREFIX}cluster-context": CONTEXT,
        f"{PREFIX}submission-ready": "true" if ready else "false",
        f"{PREFIX}pending-upstream": ",".join(pending) if pending else "none",
        f"{PREFIX}inputs": f"{H1_CARD},{V2_CARD},{GIGA_CARD}",
        f"{PREFIX}h1-card-sha256": hashlib.sha256((root / H1_CARD).read_bytes()).hexdigest(),
        f"{PREFIX}v2-card-sha256": hashlib.sha256((root / V2_CARD).read_bytes()).hexdigest(),
        f"{PREFIX}gigapath-card-sha256": hashlib.sha256(giga_bytes).hexdigest(),
        f"{PREFIX}e563-manifest-sha256": e563["manifest_sha256"],
        f"{PREFIX}payload-sha256": archive_sha,
        f"{PREFIX}test-split-accessed": "false",
    }
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    manifest = _cpu_manifest(
        job_name,
        annotations,
        RESOURCES,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, job_name, *command], archive_sha, SCRATCH
        ),
        None,
        "e640-h1-gigapath-stacking",
    )
    pod = manifest["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = mounts
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    text = json.dumps(render(), indent=2, sort_keys=True) + "\n"
    if args.write is not None:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
