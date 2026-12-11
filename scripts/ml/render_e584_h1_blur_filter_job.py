"""Render the E584 stage-2 blur-filter refit CPU Job for exact submission review.

Never submits it. The stage-1 shard run IDs come from the Laplacian-variance
feature card. While the card holds ``<run_id>`` placeholders the render is a
draft that the worker refuses. Re-render with ``--require-published`` after the
card is updated with the verified run IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import card_uris
from scripts.ml.render_e566_h1_spatial_tile_budget_job import CUSTODY, WITNESS
from scripts.ml.render_e584_h1_laplacian_score_jobs import SHARDS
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


JOB = "mammaprint-e584-h1-blur-filter-20261211"
ENTRY = "scripts.ml.run_e584_h1_blur_filter"
CARD = "configs/data/features/laplacian_variance_l1_cm5_residual90.yaml"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
ARM = "h1_residual90"


def shard_uris(root=ROOT):
    """Stage-1 shard run artifact roots from the card; placeholders mean unpublished."""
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
    custody = json.loads((ROOT / CUSTODY).read_bytes())["custody"]
    uris, _ = card_uris(ARM)
    inventory = recorded["archive_inputs"][ARM]
    if uris != {scope: item["uri"] for scope, item in inventory.items()}:
        raise ValueError("The published H1 card differs from the E563 input")
    config["archive"] = {"uris": uris, "inventory": inventory}
    config["coordinates"] = {
        split: {
            "tiles": custody[split]["residual90_published_reference_tiles"],
            "sha256": custody[split]["shared_clean_coordinate_sets_sha256"],
        }
        for split in uris
    }
    config["baseline"] = {
        name: {
            metric: cohort["arm_metrics"][ARM][metric]
            for metric in ("auroc", "index_mae", "strong_high_risk_misses")
        }
        for name, cohort in recorded["cohorts"].items()
    }
    shards, card_sha, pending = shard_uris(root)
    if pending and require_published:
        raise ValueError(f"{CARD} still holds <run_id> placeholders")
    config["scores"] = {"card": CARD, "card_sha256": card_sha, "shards": shards}
    config_text = json.dumps(config, sort_keys=True)
    paths = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/run_e563_h1_residual90_ridge.py",
        ENTRY.replace(".", "/") + ".py",
    )
    payload, archive_sha = _package_payload(tuple(dict.fromkeys(paths)), config_text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        (
            "python", "-m", ENTRY,
            "--config", CONFIG_NAME,
            "--output", f"/fit-output/{JOB}",
            "--scratch", SCRATCH,
        )
    )
    settings = _cpu_settings("4", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "scope": "e584-h1-l1-cm5-residual90-laplacian-filter-development-only",
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(config_text.encode()).hexdigest(),
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        PREFIX + "prerequisite-jobs": "E584 stage 1 (8 Laplacian-variance shards)",
        PREFIX + "input-cards-published": "false" if pending else "true",
        PREFIX + "card-sha256-laplacian-variance": card_sha,
    }
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        annotations,
        {"cpu": "4", "memory": "8Gi"},
        settings,
        _worker_bootstrap(command, archive_sha, SCRATCH),
        None,
        "e584-blur-filter",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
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
    ] + [
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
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
