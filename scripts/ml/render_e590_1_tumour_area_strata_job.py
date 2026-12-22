"""Render the E590-1 uncapped tumour-area strata CPU Job locally. Never submits it."""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

from scripts.ml import render_e590_h1_error_strata_job as e590
from scripts.ml.render_e85_e86_storage_local_fit import RUNTIME
from scripts.ml.render_e566_h1_spatial_tile_budget_job import CUSTODY
from scripts.ml.render_e597_h1_isolated_tiles_job import (
    SELECTION_URI,
    TILER_CARDS,
    tiler_uri,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    POOL_REQUIREMENTS,
    ROOT,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e597_h1_isolated_tiles import SELECTION_DIGEST, SELECTION_SHA256


JOB = "mammaprint-e590-1-tumour-area-strata"
ENTRY = "scripts.ml.run_e590_1_tumour_area_strata"
EVIDENCE = "outputs/experiment-overview/evidence"
E590_RESULT = f"{EVIDENCE}/e590-h1-error-strata-aggregate-20261211.json"
E597_RESULT = f"{EVIDENCE}/e597-h1-isolated-tiles-aggregate-20261211.json"
RERUN_ENV = "MAMMAPRINT_E590_1_PAYLOAD"
PREFIX = e590.PREFIX


def selection_input():
    """The frozen selection that E597 matched to the uncapped tiler, with totals."""
    uri, card_sha = tiler_uri(TILER_CARDS["tiler"])
    source = (ROOT / E597_RESULT).read_bytes()
    e597 = json.loads(source)
    custody = json.loads((ROOT / CUSTODY).read_bytes())["custody"]
    if e597["cm5_tiler"]["uri"] != uri or e597["selection"] != {
        "digest": SELECTION_DIGEST,
        "manifest_sha256": SELECTION_SHA256,
    }:
        raise ValueError("E597 did not verify this selection against this tiler")
    coverage = e597["calibration"]["coverage"]
    return {
        "uri": SELECTION_URI,
        "tiler": uri,
        "grid_tiles": {s: coverage[s]["lattice_cm5_cells"] for s in coverage},
        "sampled_tiles": {s: custody[s]["parent_tiles_per_modality"] for s in custody},
    }, {
        PREFIX + "e597-aggregate-sha256": hashlib.sha256(source).hexdigest(),
        PREFIX + "card-sha256-l1-cm5-tiler": card_sha,
    }


def render():
    """The E590 Job plus the area worker, the selection manifest and MLflow reads."""
    job = e590.render()
    container = job["spec"]["template"]["spec"]["containers"][0]
    archived = next(e["value"] for e in container["env"] if e["name"] == PAYLOAD_ENV)
    archived_sha = job["metadata"]["annotations"][PREFIX + "source-payload-sha256"]
    sources = json.loads(gzip.decompress(base64.b64decode(archived, validate=True)))

    source = (ROOT / E590_RESULT).read_bytes()
    recorded = json.loads(source)
    if recorded["experiment"] != "E590":
        raise ValueError("Expected the recorded E590 aggregate")
    del recorded["elapsed_seconds"]
    selection, receipts = selection_input()
    config = json.loads(sources[CONFIG_NAME])
    config |= {"selection": selection, "e590": recorded}
    config_text = json.dumps(config, sort_keys=True)
    # The E590 payload is close to the size cap of one variable and stays unchanged.
    # The second payload is unpacked after it and replaces the config.
    payload, payload_sha = _package_payload(
        (
            "scripts/ml/run_e597_h1_isolated_tiles.py",
            ENTRY.replace(".", "/") + ".py",
        ),
        config_text,
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS)):
        command.extend(("--with", requirement))
    command.extend(
        ("python", "-m", ENTRY, "--config", CONFIG_NAME, "--scratch", e590.SCRATCH)
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/e590-1.private.stderr; then '
        "printf '%s\\n' 'E590-1 tumour-area worker failed.' >&2; exit 1; fi"
    )
    inner = _worker_bootstrap(
        ["/bin/bash", "-c", protected, JOB, *command], payload_sha, e590.SCRATCH
    ).replace(PAYLOAD_ENV, RERUN_ENV)
    container["args"] = [
        _worker_bootstrap(["/bin/bash", "-c", inner], archived_sha, e590.SCRATCH)
    ]
    settings = {e["name"]: e["value"] for e in container["env"]}
    settings |= _cpu_settings(e590.RESOURCES["cpu"], archived, mlflow=True)
    settings[RERUN_ENV] = payload
    container["env"] = [{"name": k, "value": v} for k, v in settings.items()]
    container["name"] = JOB.removeprefix("mammaprint-")
    job["metadata"]["name"] = JOB
    job["spec"]["template"]["metadata"]["labels"]["app"] = JOB
    job["metadata"]["annotations"] |= receipts | {
        PREFIX + "scope": "e590-1-h1-uncapped-cm5-area-strata-development-only",
        PREFIX + "rerun-of": e590.JOB,
        PREFIX + "e590-aggregate-sha256": hashlib.sha256(source).hexdigest(),
        PREFIX + "rerun-payload-sha256": payload_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
    }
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
