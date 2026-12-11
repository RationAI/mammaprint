"""Render the E574 stage-2 P24 mitosis evaluation CPU Job locally. Never submits it.

Stage-1 shard run IDs come from ``configs/data/features/mitosis_fcos_x101_p24_filtered.yaml``.
While that card holds ``<run_id>`` placeholders, the rendered manifest is a draft
that the worker refuses to run. After Stage 1 finishes, verify its shards, pass the
blinded human precision review gate, update the YAML card with the 8 verified run IDs,
and re-render with ``--require-published`` before asking for submission approval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
from scripts.ml.render_e574_fcos_p24_filter_jobs import CARD, SHARDS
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


JOB = "mammaprint-e574-p24-mitosis-eval-20261211"
ENTRY = "scripts.ml.run_e574_p24_mitosis_eval"
E563_WITNESS = (
    "outputs/experiment-overview/evidence/"
    "e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
)
MANIFEST = "outputs/experiment-overview/evidence/e574-p24-mitosis-eval.job.json"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/e574-eval"
E563_MOUNT = "/e563"
RESOURCES = {"cpu": "4", "memory": "8Gi"}


def shard_uris(root: Path = ROOT) -> tuple[dict[str, str], str, bool]:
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


def render(*, require_published: bool = False, root: Path = ROOT) -> dict:
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config: dict = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    e563 = json.loads((Path(root) / E563_WITNESS).read_bytes())
    config["e563"] = {
        "root": E563_MOUNT,
        "manifest_sha256": e563["manifest_sha256"],
        "head_sha256": e563["head_sha256"],
    }
    config["expected_baseline"] = {
        cohort: {
            metric: result["arm_metrics"]["h1_residual90"][metric]
            for metric in ("auroc", "index_mae", "strong_high_risk_misses")
        }
        for cohort, result in e563["cohorts"].items()
    }
    shards, card_sha, pending = shard_uris(root)
    if pending and require_published:
        raise ValueError(f"{CARD} still holds <run_id> placeholders")
    config["p24_shards"] = {"card": CARD, "card_sha256": card_sha, "shards": shards}
    config_text = json.dumps(config, sort_keys=True)

    paths = (
        "ml/__init__.py",
        "ml/ridge_screening.py",
        "preprocessing/__init__.py",
        "preprocessing/slide_statistics.py",
        "scripts/ml/e563_ridge_helpers.py",
        "scripts/ml/fit_magnification_mask_screen.py",
        "scripts/ml/magnification_mask_policies.py",
        "scripts/ml/pool_magnification_masks.py",
        "scripts/ml/record_families.py",
        "scripts/ml/run_e629_fcos_group_a_analysis.py",
        ENTRY.replace(".", "/") + ".py",
    )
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
            f"/fit-output/{JOB}",
            "--scratch",
            SCRATCH,
            "--threads",
            "4",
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
        PREFIX + "scope": "e574-p24-mitosis-eval-and-l0-focus-development-only",
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        PREFIX + "prerequisite-jobs": (
            f"E563 ({E563_JOB}), E574 stage 1 (8 P24 filter shards), "
            "and E574 blinded human precision review gate"
        ),
        PREFIX + "input-cards-published": "false" if pending else "true",
        PREFIX + "card-sha256-mitosis-p24-filtered": card_sha,
    }
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        annotations,
        RESOURCES,
        settings,
        _worker_bootstrap(command, archive_sha, SCRATCH),
        None,
        "e574-p24-eval",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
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
    ] + [
        {
            "name": "results",
            "mountPath": E563_MOUNT,
            "subPath": f"{PROJECT}/{E563_JOB}",
            "readOnly": True,
        },
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help=f"Write {MANIFEST}")
    parser.add_argument("--require-published", action="store_true")
    args = parser.parse_args()
    text = json.dumps(render(require_published=args.require_published), indent=2) + "\n"
    if args.write:
        (ROOT / MANIFEST).write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
