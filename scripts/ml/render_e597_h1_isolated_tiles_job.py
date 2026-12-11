"""Render the E597 isolated-tile removal CPU Job locally for submission review. Never submits it.

The Job reads the saved E563 output directory read-only and verifies it against
the E563 manifest pinned from the committed E563 aggregate. It also reads the
pinned L1 CM5 frozen-selection manifest, the L1 cancer-mask and tissue tiler
artifacts named by their raw-tile cards, and the E563 H1 residual90 train and
validation bags from MLflow. It writes the E597 aggregate and private per-slide
files to a new directory on the project PVC and prints the aggregate to stdout.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import shlex
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
from scripts.ml.render_e563_h1_residual90_ridge_job import card_uris
from scripts.ml.render_e566_h1_spatial_tile_budget_job import CUSTODY, WITNESS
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
from scripts.ml.run_e597_h1_isolated_tiles import ARTIFACTS, MANIFEST


JOB = "mammaprint-e597-h1-isolated-tiles-20261211"
ENTRY = "scripts.ml.run_e597_h1_isolated_tiles"
ARM = "h1_residual90"
SELECTION_URI = (
    "mlflow-artifacts:/3/6d2c5bc4b2de4f2b9ef5987a163f2518/artifacts/selection"
)
TILER_CARDS = {
    "tiler": "configs/data/tiled/cancer_mask_5/l1.yaml",
    "tissue_tiler": "configs/data/tiled/tissue_only/l1.yaml",
}
E563_INPUT = "/fit-input/e563"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
RESOURCES = {"cpu": "4", "memory": "16Gi"}
WORKER_FILE = ENTRY.replace(".", "/") + ".py"
WORKER_ENV = "MAMMAPRINT_E597_WORKER"
MAX_ENV_CHARS = 120 * 1024
WORKER_DECODE = (
    "import base64, gzip, hashlib, os\n"
    "from pathlib import Path\n"
    f'blob = base64.b64decode(os.environ["{WORKER_ENV}"], validate=True)\n'
    'if hashlib.sha256(blob).hexdigest() != "{sha}":\n'
    '    raise ValueError("E597 worker checksum mismatch")\n'
    f'Path("{WORKER_FILE}").write_bytes(gzip.decompress(blob))'
)


def worker_payload() -> tuple[str, str]:
    """The gzip+base64 E597 worker source and the SHA-256 of the gzip bytes."""
    blob = gzip.compress((ROOT / WORKER_FILE).read_bytes(), mtime=0)
    encoded = base64.b64encode(blob).decode()
    if len(encoded) > MAX_ENV_CHARS:
        raise ValueError("The E597 worker is too large for one environment variable")
    return encoded, hashlib.sha256(blob).hexdigest()


def tiler_uri(card: str) -> tuple[str, str]:
    raw = (ROOT / card).read_bytes()
    uri = (yaml.safe_load(raw) or {}).get("raw_uris", {}).get("all")
    if (
        not isinstance(uri, str)
        or "<" in uri
        or not uri.startswith("mlflow-artifacts:/3/")
    ):
        raise ValueError(f"{card} does not name a published whole tiler artifact")
    return uri, hashlib.sha256(raw).hexdigest()


def render():
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    source = (ROOT / WITNESS).read_bytes()
    recorded = json.loads(source)
    custody = json.loads((ROOT / CUSTODY).read_bytes())["custody"]
    config["e563"] = {
        "directory": E563_INPUT,
        "manifest_sha256": recorded["manifest_sha256"],
        "head_sha256": recorded["head_sha256"],
    }
    config["witnesses"] = witnesses(recorded)
    uris, residual90_card_sha = card_uris(ARM)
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
    tilers = {key: tiler_uri(card) for key, card in TILER_CARDS.items()}
    config["selection"] = {"uri": SELECTION_URI} | {
        key: uri for key, (uri, _) in tilers.items()
    }
    config_text = json.dumps(config, sort_keys=True)
    paths = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/run_e563_h1_residual90_ridge.py",
    )
    # The shared E563 import chain fills the standard payload, so the E597 worker
    # travels in its own variable. Both refuse values above the 120 KiB cap.
    payload, archive_sha = _package_payload(paths, config_text)
    worker, worker_sha = worker_payload()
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
        f"python3 -c {shlex.quote(WORKER_DECODE.format(sha=worker_sha))}\n"
        f"unset {WORKER_ENV}\n"
        f'if ! "$@" 2>/fit-output/{JOB}.private.stderr; then '
        "printf '%s\\n' 'E597 isolated-tile worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings(RESOURCES["cpu"], payload, mlflow=True)
    settings.update(
        {WORKER_ENV: worker},
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    source_root = f"{PROJECT}/{E563_JOB}"
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "scope": "e597-h1-l1-cm5-residual90-isolated-tiles-development-only",
        PREFIX + "prerequisite-jobs": "E563",
        PREFIX + "e563-output-root": f"/mnt/projects/{source_root}",
        PREFIX + "e563-aggregate-sha256": hashlib.sha256(source).hexdigest(),
        PREFIX + "e563-manifest-sha256": recorded["manifest_sha256"],
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "worker-payload-sha256": worker_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        PREFIX + "card-sha256-h1-residual90": residual90_card_sha,
        PREFIX + "card-sha256-l1-cm5-tiler": tilers["tiler"][1],
        PREFIX + "card-sha256-l1-tissue-tiler": tilers["tissue_tiler"][1],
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
        "e597-h1-isolated-tiles",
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
    args = parser.parse_args()
    text = json.dumps(render(), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
