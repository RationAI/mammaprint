"""Render the E565-1 epithelium score CPU Jobs locally. Never submits them.

``--scope development`` scores train and validation. ``--scope test`` is a separate
Job that must stay unsubmitted until the user approves another use of the test split.
Copy the checksums from each verified output manifest to the dataset card.
"""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_cm5_followup_job import CPU_TORCH_WHEEL
from scripts.ml.render_corrected_epithelium_job import CARD, EVIDENCE, PREFIX
from scripts.ml.render_e565_h1_epithelial_weighting_job import CARD as PARENT_CARD
from scripts.ml.render_e565_h1_epithelial_weighting_job import CUSTODY
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    POOL_REQUIREMENTS,
    REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e565_1_epithelium_scores import SCOPES
from scripts.ml.run_e574_fcos_p24_filter_shards import EPITHELIUM_ROOT
from scripts.ml.run_e584_h1_laplacian_scores import (
    MANIFEST_SHA256,
    SELECTION_DIGEST,
    SELECTION_URI,
)


ENTRY = "scripts.ml.run_e565_1_epithelium_scores"
E642_RESULT = EVIDENCE / "e642-e636-test-inference-result-20261213.json"
PROJECT_ROOT = "/mnt/projects/mammaprint/magnification-mask-screen"
OUTPUT_MOUNT = "/score-output"
SCRATCH = "/scratch/artifacts"
WORKERS = "8"
SOURCES = (
    "preprocessing/__init__.py",
    "preprocessing/slide_statistics.py",
    "scripts/ml/magnification_mask_policies.py",
    "scripts/ml/pool_magnification_masks.py",
    "scripts/ml/run_e584_h1_laplacian_scores.py",
    ENTRY.replace(".", "/") + ".py",
)
# Versions from uv.lock, which also produced the archived scores. openslide-bin is
# not in the lock. E574 and E584 read the same slides and masks with this version.
OVERLAY_REQUIREMENTS = (
    f"torch @ {CPU_TORCH_WHEEL}",
    "albumentations==2.0.8",
    "geopandas==1.1.3",
    "imagecodecs==2026.3.6",
    "openslide-bin==4.0.1.2",
    "openslide-python==1.4.3",
    "pillow==12.1.1",
    "pyvips==3.1.1",
    "rasterio==1.5.0",
    "ray[data]==2.54.1",
    "scikit-image==0.26.0",
    "shapely==2.1.2",
    "tifffile==2026.3.3",
    "zarr==3.1.6",
    "ratiopath @ git+https://github.com/RationAI/ratiopath.git@8eb007e86388767193e73e89a0743f60254af9ec",
)


def archive_config(scope, source):
    """Pin each split of the parent archive to its verified inventory."""
    if scope == "test":
        result = json.loads(E642_RESULT.read_bytes())
        pins = {
            "test": {
                "uri": result["test_inputs"]["archive_uri"],
                "inventory_sha256": result["test_archive_inventory_sha256"],
            }
        }
    else:
        custody = json.loads((ROOT / CUSTODY).read_bytes())["custody"]
        pins = {
            split: {
                key: custody[split]["h1_split_archive_inventory"][key]
                for key in ("uri", "inventory_sha256")
            }
            for split in SCOPES[scope]
        }
    uris = yaml.safe_load((ROOT / PARENT_CARD).read_text(encoding="utf-8"))["uris"]
    for split, pin in pins.items():
        if pin["uri"] != uris[split]:
            raise ValueError(f"{split} differs from the verified H1 parent archive")
        pin["slides"] = source["slides"][split]
        pin["tiles"] = source["tiles"][split]
    return pins


def render(scope):
    card = yaml.safe_load((ROOT / CARD).read_text(encoding="utf-8"))
    name = card["producer"]["jobs"][scope]
    folder = Path(card["artifact_root"]).relative_to(PROJECT_ROOT) / scope
    config_text = json.dumps(
        {
            "scope": scope,
            "archive": archive_config(scope, card["source"]),
            "epithelium_root": EPITHELIUM_ROOT,
            "selection": {
                "uri": SELECTION_URI,
                "manifest_sha256": MANIFEST_SHA256,
                "digest": SELECTION_DIGEST,
            },
        },
        sort_keys=True,
    )
    payload, payload_sha = _package_payload(SOURCES, config_text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in (*REQUIREMENTS, *POOL_REQUIREMENTS, *OVERLAY_REQUIREMENTS):
        command.extend(("--with", requirement))
    command.extend(("python", "-m", ENTRY, "--config", CONFIG_NAME))
    command.extend(("--output", f"{OUTPUT_MOUNT}/{folder}", "--scratch", SCRATCH))
    command.extend(("--workers", WORKERS))
    # Tracebacks can name slides, so they stay in the Pod.
    protected = (
        'if ! "$@" 2>/scratch/worker/e565-1.private.stderr; then '
        "printf '%s\\n' 'E565-1 epithelium score worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings("1", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
        GIT_TERMINAL_PROMPT="0",
    )
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "scope": f"e565-1-epithelium-scores-{scope}-only-no-labels",
        PREFIX + "source-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "dataset-card": CARD,
        PREFIX + "output": f"{PROJECT_ROOT}/{folder}",
    }
    if scope == "test":
        annotations[PREFIX + "hold"] = "requires-user-approval-for-test-split-use"
    job = _cpu_manifest(
        name,
        annotations,
        {"cpu": WORKERS, "memory": "16Gi"},
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, name, *command], payload_sha, SCRATCH
        ),
        None,
        "e565-1-epithelium-scores",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": EPITHELIUM_ROOT,
            "subPath": EPITHELIUM_ROOT.removeprefix("/mnt/projects/"),
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": OUTPUT_MOUNT,
            "subPath": PROJECT_ROOT.removeprefix("/mnt/projects/"),
        },
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=SCOPES, required=True)
    print(json.dumps(render(parser.parse_args().scope), indent=2))
