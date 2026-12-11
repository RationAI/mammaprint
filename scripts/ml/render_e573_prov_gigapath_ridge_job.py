"""Render the E573 (I06) Prov-GigaPath tile-mean ridge CPU Job for submission review.

Never submits it. Reads the four shard run IDs from
``configs/data/embedded/cancer_mask_5_qc_residual90_prov_gigapath/l1.yaml``.
While the card holds ``<run_id>`` placeholders, rendering yields a draft manifest
that the worker refuses; pass ``--require-published`` after all four E573 A40
embedding shards finish and the dataset card is updated and committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
from scripts.ml.render_e566_h1_spatial_tile_budget_job import CUSTODY, WITNESS
from scripts.ml.render_e573_prov_gigapath_embed_jobs import CARD, SHARDS
from scripts.ml.render_e586_h1_fold_ensemble_job import witnesses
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
from scripts.ml.run_e586_h1_fold_ensemble import ARTIFACTS, MANIFEST


JOB = "mammaprint-e573-gigapath-ridge-20261211"
ENTRY = "scripts.ml.run_e573_prov_gigapath_ridge"
E563_INPUT = "/fit-input/e563"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
RESOURCES = {"cpu": "4", "memory": "8Gi"}


def shard_uris(root=ROOT):
    """Embedding shard run artifact roots from the E573 card."""
    raw = (Path(root) / CARD).read_bytes()
    runs = (yaml.safe_load(raw) or {}).get("shard_runs", {})
    if set(runs) != {str(i) for i in range(SHARDS)}:
        raise ValueError(f"{CARD} must list exactly {SHARDS} shard runs")
    uris = {
        shard: f"mlflow-artifacts:/3/{runs[shard]}/artifacts"
        for shard in sorted(runs, key=int)
    }
    pending = any(run_id == "<run_id>" for run_id in runs.values())
    return uris, hashlib.sha256(raw).hexdigest(), pending


def render(*, require_published=False, root=ROOT):
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    recorded = json.loads((ROOT / WITNESS).read_bytes())
    config["e563"] = {
        "directory": E563_INPUT,
        "manifest_sha256": recorded["manifest_sha256"],
        "head_sha256": recorded["head_sha256"],
    }
    config["witnesses"] = witnesses(recorded)
    custody = json.loads((ROOT / CUSTODY).read_bytes())["custody"]
    config["coordinates"] = {
        split: {
            "tiles": custody[split]["residual90_published_reference_tiles"],
            "sha256": custody[split]["shared_clean_coordinate_sets_sha256"],
        }
        for split in ("train", "val")
    }
    shards, card_sha, pending = shard_uris(root)
    if pending and require_published:
        raise ValueError(f"{CARD} still holds <run_id> placeholders")
    config["embeddings"] = {"card": CARD, "card_sha256": card_sha, "shards": shards}
    config_text = json.dumps(config, sort_keys=True)
    paths = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/run_e563_h1_residual90_ridge.py",
        "scripts/ml/run_e586_h1_fold_ensemble.py",
        ENTRY.replace(".", "/") + ".py",
    )
    payload, archive_sha = _package_payload(tuple(dict.fromkeys(paths)), config_text)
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
        )
    )
    settings = _cpu_settings(RESOURCES["cpu"], payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    source_root = f"{PROJECT}/{E563_JOB}"
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "scope": "e573-prov-gigapath-l1-cm5-residual90-tile-mean-ridge-dev-only",
        PREFIX + "prerequisite-jobs": "E573 embedding shards (4 x A40), E563",
        PREFIX + "e563-output-root": f"/mnt/projects/{source_root}",
        PREFIX + "e563-manifest-sha256": recorded["manifest_sha256"],
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        PREFIX + "input-cards-published": "false" if pending else "true",
        PREFIX + "card-sha256-prov-gigapath": card_sha,
    }
    if pending:
        annotations[PREFIX + "submission-blocked"] = (
            "unpublished-e573-prov-gigapath-card"
        )
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        annotations,
        RESOURCES,
        settings,
        _worker_bootstrap(command, archive_sha, SCRATCH),
        None,
        "e573-prov-gigapath-ridge",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = (
        [
            {
                "name": "results",
                "mountPath": f"/fit-input/{filename}",
                "subPath": path,
                "readOnly": True,
            }
            for filename, path, _ in inputs.values()
        ]
        + [
            {
                "name": "results",
                "mountPath": f"{E563_INPUT}/{name}",
                "subPath": f"{source_root}/{name}",
                "readOnly": True,
            }
            for name in (MANIFEST, *ARTIFACTS)
        ]
        + [
            {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
            {"name": "scratch", "mountPath": "/scratch"},
        ]
    )
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="Write the manifest to this path")
    parser.add_argument("--require-published", action="store_true")
    args = parser.parse_args()
    text = json.dumps(render(require_published=args.require_published), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
