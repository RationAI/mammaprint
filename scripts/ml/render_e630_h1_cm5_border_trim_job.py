"""Render the E630 CM5 border-trimming CPU Job locally for submission review. Never submits it.

The Job reads the saved E563 output directory read-only and verifies it against
the E563 manifest pinned from the committed E563 aggregate. It reads the pinned
L1 CM5 frozen-selection manifest, the L1 cancer-mask and tissue tiler artifacts
(pinned to the file digests recorded by the E597 run) and the E563 H1 residual90
train and validation bags from MLflow. The committed E597 aggregate supplies the
label-blind removal counts and the 3x3-opening metrics the worker must
reproduce. It writes the E630 aggregate and private per-slide files to a new
directory on the project PVC and prints the aggregate to stdout.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import shlex
from pathlib import Path

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
from scripts.ml.render_e563_h1_residual90_ridge_job import card_uris
from scripts.ml.render_e566_h1_spatial_tile_budget_job import CUSTODY, WITNESS
from scripts.ml.render_e586_h1_fold_ensemble_job import witnesses
from scripts.ml.render_e597_h1_isolated_tiles_job import (
    E563_INPUT,
    SELECTION_URI,
    TILER_CARDS,
    tiler_uri,
)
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
from scripts.ml.run_e597_h1_isolated_tiles import (
    ARTIFACTS,
    MANIFEST,
    SELECTION_SHA256,
)


JOB = "mammaprint-e630-h1-cm5-border-trim-20261211"
ENTRY = "scripts.ml.run_e630_h1_cm5_border_trim"
ARM = "h1_residual90"
E597_AGGREGATE = "outputs/experiment-overview/evidence/e597-h1-isolated-tiles-aggregate-20261211.json"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
RESOURCES = {"cpu": "4", "memory": "16Gi"}
WORKER_FILES = (
    "scripts/ml/run_e597_h1_isolated_tiles.py",
    ENTRY.replace(".", "/") + ".py",
)
WORKER_ENV = "MAMMAPRINT_E630_WORKERS"
MAX_ENV_CHARS = 120 * 1024
WORKER_DECODE = (
    "import base64, gzip, hashlib, json, os\n"
    "from pathlib import Path\n"
    f'blob = base64.b64decode(os.environ["{WORKER_ENV}"], validate=True)\n'
    'if hashlib.sha256(blob).hexdigest() != "{sha}":\n'
    '    raise ValueError("E630 worker checksum mismatch")\n'
    "for name, text in json.loads(gzip.decompress(blob)).items():\n"
    '    Path(name).write_text(text, encoding="utf-8")'
)


def worker_payload() -> tuple[str, str]:
    """The gzip+base64 E597 and E630 worker sources and the SHA-256 of the gzip bytes."""
    files = {name: (ROOT / name).read_text(encoding="utf-8") for name in WORKER_FILES}
    blob = gzip.compress(json.dumps(files, sort_keys=True).encode(), mtime=0)
    encoded = base64.b64encode(blob).decode()
    if len(encoded) > MAX_ENV_CHARS:
        raise ValueError("The E630 workers are too large for one environment variable")
    return encoded, hashlib.sha256(blob).hexdigest()


def e597_witness(aggregate: dict) -> dict:
    """Label-blind counts, tiler receipts and 3x3-opening metrics of the E597 run."""
    if (aggregate.get("experiment"), aggregate.get("status")) != ("E597", "scored"):
        raise ValueError("Expected the scored E597 aggregate")
    coverage = aggregate["calibration"]["coverage"]
    keys = ("removed_tiles", "fallback_slides", "slides_with_removal")
    return {
        "tilers": {
            name: {k: aggregate[source][k] for k in ("uri", "slides", "tiles")}
            for name, source in (
                ("tiler", "cm5_tiler"),
                ("tissue_tiler", "tissue_tiler"),
            )
        },
        "coverage": {
            split: {
                key: coverage[split][key]
                for key in (
                    "residual90_tiles",
                    "edge200_tiles",
                    "bag_tiles_by_cm5_neighbour_count",
                )
            }
            | {
                "opened": {
                    k: coverage[split]["opened"][k]
                    for k in (*keys, "removed_edge200_tiles")
                }
            }
            for split in ("train", "val")
        },
        "opened_metrics": {
            cohort: {
                k: values["arm_metrics"]["opened"][k] for k in ("auroc", "index_mae")
            }
            for cohort, values in aggregate["cohorts"].items()
        },
    }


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
    e597_source = (ROOT / E597_AGGREGATE).read_bytes()
    e597 = json.loads(e597_source)
    config["e597"] = e597_witness(e597)
    read = {k: v["uri"] for k, v in config["e597"]["tilers"].items()}
    if (
        read != {k: config["selection"][k] for k in TILER_CARDS}
        or e597["residual90_coordinates"] != config["coordinates"]
        or e597["selection"]["manifest_sha256"] != SELECTION_SHA256
    ):
        raise ValueError("The E597 run read other tilers or bags than this Job")
    config_text = json.dumps(config, sort_keys=True)
    paths = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/run_e563_h1_residual90_ridge.py",
    )
    # The shared E563 import chain fills the standard payload, so the E597 and
    # E630 workers travel in their own variable. Both refuse values above 120 KiB.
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
        "printf '%s\\n' 'E630 border-trim worker failed.' >&2; exit 1; fi"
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
        PREFIX + "scope": "e630-h1-l1-cm5-residual90-border-trim-development-only",
        PREFIX + "prerequisite-jobs": "E563,E597",
        PREFIX + "e563-output-root": f"/mnt/projects/{source_root}",
        PREFIX + "e563-aggregate-sha256": hashlib.sha256(source).hexdigest(),
        PREFIX + "e563-manifest-sha256": recorded["manifest_sha256"],
        PREFIX + "e597-aggregate-sha256": hashlib.sha256(e597_source).hexdigest(),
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
        "e630-h1-cm5-border-trim",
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
