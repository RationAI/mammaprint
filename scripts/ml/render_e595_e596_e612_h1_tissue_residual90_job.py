"""Render the E595/E596/E612 H1 tissue residual90 CPU Job for submission review. Never submits it.

The tissue residual90 card holds ``<run_id>`` placeholders until the E595 dataset
Job has published and its inventories are verified. Rendering against them gives
a draft that the worker refuses. Re-render with ``--require-published`` after the
card is updated. E612 is included only once its band card is published;
until then the Job covers E595 and E596.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
from scripts.ml.render_e586_h1_fold_ensemble_job import WITNESS, witnesses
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


JOB = "mammaprint-e595-e596-e612-h1-tissue-residual90-20261211"
ENTRY = "scripts.ml.run_e595_e596_e612_h1_tissue_residual90"
TISSUE_CARD = "configs/data/embedded/tissue_only_qc_residual90_h_optimus_1/l1.yaml"
BAND_CARD = (
    "configs/data/derived/e612_h1_l1_tissue_residual90_peri_epithelial_band.yaml"
)
DATASET_JOB = "mammaprint-e595-h1-l1-tissue-residual90-filter-20261211"
E563_INPUT = "/fit-input/e563"
BAND_INPUT = "/fit-input/e612"
E563_FILES = (
    "manifest.json",
    "pooled-h1_residual90.private.npz",
    "predictions.private.npz",
    "aggregate.json",
)
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
RESOURCES = {"cpu": "4", "memory": "8Gi"}
PAYLOAD_LIMIT = 120 * 1024


def package(entry=ENTRY, root=ROOT):
    """The entry module and every repository module it imports, transitively."""
    found, todo = set(), [entry.replace(".", "/") + ".py"]
    while todo:
        path = todo.pop()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse((Path(root) / path).read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for name in names:
                candidate = name.replace(".", "/") + ".py"
                if (Path(root) / candidate).is_file():
                    todo.append(candidate)
    inits = {
        f"{package}/__init__.py"
        for package in ("ml", "preprocessing")
        if any(path.startswith(f"{package}/") for path in found)
    }
    return tuple(sorted(found | inits))


def tissue_card(root=ROOT):
    raw = (Path(root) / TISSUE_CARD).read_bytes()
    uris = (yaml.safe_load(raw) or {}).get("uris", {})
    found = {scope: uris.get(scope) for scope in ("train", "val")}
    if not all(isinstance(uri, str) for uri in found.values()):
        raise ValueError(f"{TISSUE_CARD} lacks train and validation URIs")
    pending = any("<" in uri for uri in found.values())
    return found, hashlib.sha256(raw).hexdigest(), pending


def band_card(root=ROOT):
    """Band table paths and digests; None while the card holds placeholders."""
    raw = (Path(root) / BAND_CARD).read_bytes()
    card = yaml.safe_load(raw) or {}
    values = [card.get("artifact_root", "")] + [
        str(card["artifacts"][split]["sha256"]) for split in ("train", "val")
    ]
    if any("<" in value for value in values):
        return None, None
    prefix = "/mnt/projects/"
    if not card["artifact_root"].startswith(prefix + "mammaprint/"):
        raise ValueError("The band table must live on the projects-rw volume")
    spec = {
        "card": BAND_CARD,
        "card_sha256": hashlib.sha256(raw).hexdigest(),
        "files": {
            split: {
                "path": f"{BAND_INPUT}/{card['artifacts'][split]['file']}",
                "sha256": card["artifacts"][split]["sha256"],
            }
            for split in ("train", "val")
        },
    }
    mounts = {
        f"{BAND_INPUT}/{card['artifacts'][split]['file']}": (
            card["artifact_root"].removeprefix(prefix)
            + "/"
            + card["artifacts"][split]["file"]
        )
        for split in ("train", "val")
    }
    return spec, mounts


def render(*, require_published=False, root=ROOT):
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    source = (ROOT / WITNESS).read_bytes()
    recorded = json.loads(source)
    config["e563"] = {
        "directory": E563_INPUT,
        "manifest_sha256": recorded["manifest_sha256"],
        "head_sha256": recorded["head_sha256"],
    }
    config["witnesses"] = witnesses(recorded)
    uris, card_sha, pending = tissue_card(root)
    if pending and require_published:
        raise ValueError(f"{TISSUE_CARD} still holds <run_id> placeholders")
    config["tissue"] = {"uris": uris, "card": TISSUE_CARD, "card_sha256": card_sha}
    bands, band_mounts = band_card(root)
    config["bands"] = bands
    config["studies"] = ["E595", "E596"] + (["E612"] if bands else [])
    config_text = json.dumps(config, sort_keys=True)
    payload, archive_sha = _package_payload(package(), config_text)
    if len(payload) > PAYLOAD_LIMIT:
        raise ValueError("Worker payload exceeds the 120 KiB environment limit")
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
    protected = (
        'if ! "$@" 2>/scratch/worker/e595.private.stderr; then '
        "printf '%s\\n' 'E595/E596/E612 worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings(RESOURCES["cpu"], payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    e563_root = f"{PROJECT}/{E563_JOB}"
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "scope": "e595-e596-e612-h1-l1-tissue-residual90-development-only",
        PREFIX + "studies": ",".join(config["studies"]),
        PREFIX + "prerequisite-jobs": f"E563, {DATASET_JOB}",
        PREFIX + "e563-output-root": f"/mnt/projects/{e563_root}",
        PREFIX + "e563-aggregate-sha256": hashlib.sha256(source).hexdigest(),
        PREFIX + "e563-manifest-sha256": recorded["manifest_sha256"],
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        PREFIX + "input-cards-published": "false" if pending else "true",
        PREFIX + "card-sha256-tissue-residual90": card_sha,
        PREFIX + "e612-band-card": "published" if bands else "pending",
    }
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        JOB,
        annotations,
        RESOURCES,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, SCRATCH
        ),
        None,
        "e595-h1-tissue-residual90",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    read_only = [
        (f"/fit-input/{filename}", path) for filename, path, _ in inputs.values()
    ]
    read_only += [
        (f"{E563_INPUT}/{name}", f"{e563_root}/{name}") for name in E563_FILES
    ]
    read_only += sorted((band_mounts or {}).items())
    container["volumeMounts"] = [
        {"name": "results", "mountPath": mount, "subPath": path, "readOnly": True}
        for mount, path in read_only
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
