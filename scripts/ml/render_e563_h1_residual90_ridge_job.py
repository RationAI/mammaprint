"""Render the E563 CPU Job for exact submission review. Never submits it.

The H-optimus-1 residual90 card holds ``<run_id>`` placeholders until E562 has
published and verified its split artifacts. Rendering against placeholders gives
a draft. Re-render with ``--require-published`` after the card is updated, which
refuses placeholders. The worker refuses them too.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, PROJECT, RUNTIME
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


JOB = "mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210"
ENTRY = "scripts.ml.run_e563_h1_residual90_ridge"
CARDS = {
    "h1_residual90": (
        "configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml",
        1536,
    ),
    "virchow2_residual90": (
        "configs/data/embedded/cancer_mask_5_qc_residual90/l1.yaml",
        2560,
    ),
}
PLACEHOLDER = "mlflow-artifacts:/3/<run_id>/artifacts/{name}_{scope}"
PREFIX = "mammaprint.rationai.org/"


def card_uris(arm, root=ROOT):
    """Split URIs from the arm's card; placeholders mean the card is unpublished."""
    path = Path(root) / CARDS[arm][0]
    placeholder = {
        scope: PLACEHOLDER.format(name=arm, scope=scope) for scope in ("train", "val")
    }
    if not path.is_file():
        return placeholder, None
    raw = path.read_bytes()
    published = (yaml.safe_load(raw) or {}).get("uris", {})
    found = {scope: published.get(scope) for scope in ("train", "val")}
    if not all(isinstance(uri, str) for uri in found.values()):
        return placeholder, None
    return found, hashlib.sha256(raw).hexdigest()


def render(*, require_published=False, root=ROOT):
    inputs = {
        key: FILES[key]
        for key in ("reference_roster", "data_mapping", "pool", "pool_manifest")
    }
    pins = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    arms, cards = {}, {}
    for arm, (_, width) in CARDS.items():
        uris, cards[arm] = card_uris(arm, root)
        arms[arm] = {"width": width, "uris": uris}
    pending = [
        arm for arm in arms if any("<" in uri for uri in arms[arm]["uris"].values())
    ]
    if pending and require_published:
        raise ValueError(f"Cards are not published for {pending}")
    config = {
        "reference_roster": pins["reference_roster"],
        "data_mapping": pins["data_mapping"],
        "e90_pool": {"pool": pins["pool"], "pool_manifest": pins["pool_manifest"]},
        "arms": arms,
    }
    sources = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        ENTRY.replace(".", "/") + ".py",
    )
    payload, archive_sha = _package_payload(sources, json.dumps(config, sort_keys=True))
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
            "/scratch/artifacts",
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
        PREFIX + "scope": "h1-l1-cm5-residual90-ridge-baseline-grouped-oof-validation",
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        PREFIX + "prerequisite-jobs": "E562",
        PREFIX + "input-cards-published": "false" if pending else "true",
    }
    for arm, checksum in cards.items():
        annotations[PREFIX + f"card-sha256-{arm.replace('_', '-')}"] = (
            checksum or "pending"
        )
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        annotations,
        {"cpu": "4", "memory": "6Gi"},
        settings,
        _worker_bootstrap(command, archive_sha, "/scratch/artifacts"),
        None,
        "e563-h1-residual90-ridge",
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
