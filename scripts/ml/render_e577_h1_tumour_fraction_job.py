"""Render the E577 tumour-fraction covariate CPU Job locally for review. Never submits it.

The default Job counts the residual90 L2 CM5 and L2 tissue tiles of every
development slide from the published Virchow2 bags (coordinates only), replays
E563 from its saved outputs, and scores the mask-fraction arm. The lab-recorded
tumour-cell fraction is off: no pinned source exists. Once a development-only lab
table is placed at ``LAB_SOURCE`` on the PVC, ``--lab-fraction-sha256`` renders the
follow-up Job that adds the lab arms, and ``--counts-sha256`` lets it reuse the
saved counts of the first Job instead of reading the bags again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PACKAGE, PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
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
from scripts.ml.run_e577_h1_tumour_fraction import (
    BAGS,
    COHORTS,
    COUNTS,
    DRAWS,
    E563_FILES,
    H1,
    SEED,
)


JOB = "mammaprint-e577-h1-tumour-fraction-20261211"
LAB_JOB = "mammaprint-e577-h1-lab-tumour-fraction-20261211"
ENTRY = "scripts.ml.run_e577_h1_tumour_fraction"
MANIFEST = "outputs/experiment-overview/evidence/e577-h1-tumour-fraction.job.json"
WITNESS = "outputs/experiment-overview/evidence/e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
CARDS = {
    "cm5_residual90": "configs/data/embedded/cancer_mask_5_qc_residual90/l2.yaml",
    "tissue_residual90": "configs/data/embedded/tissue_only_qc_residual90/l2.yaml",
}
LAB_SOURCE = "mammaprint/e577-inputs/lab-tumour-cell-fraction.private.csv"
E563_INPUT = "/fit-input/e563"
LAB_INPUT = "/fit-input/lab-tumour-cell-fraction.csv"
COUNTS_INPUT = "/fit-input/e577-tile-counts.npz"
PREFIX = "mammaprint.rationai.org/"
SCRATCH = "/scratch/artifacts"
RESOURCES = {"cpu": "4", "memory": "8Gi"}
PAYLOAD_LIMIT = 120 * 1024
SHA256 = re.compile("[0-9a-f]{64}")


def witnesses(recorded):
    if (
        recorded["experiment"] != "E563"
        or recorded["paired_family_bootstrap_draws"] != DRAWS
        or recorded["paired_family_bootstrap_seed"] != SEED
        or recorded["test_inputs"] != []
    ):
        raise ValueError("The committed E563 aggregate is not the expected baseline")
    return {
        cohort: {
            "auroc": recorded["cohorts"][cohort]["arm_metrics"][H1]["auroc"],
            "index_mae": recorded["cohorts"][cohort]["arm_metrics"][H1]["index_mae"],
            "bootstrap_draw_sha256": recorded["cohorts"][cohort][
                "bootstrap_draw_sha256"
            ],
        }
        for cohort in COHORTS
    }


def bag_uris():
    """Train and validation URIs of both L2 residual90 cards; test is never read."""
    bags, checksums = {}, {}
    for bag in BAGS:
        raw = (ROOT / CARDS[bag]).read_bytes()
        uris = (yaml.safe_load(raw) or {}).get("uris", {})
        found = {scope: uris.get(scope) for scope in ("train", "val")}
        if not all(isinstance(u, str) and "<" not in u for u in found.values()):
            raise ValueError(f"The {bag} card has no published train/val URIs")
        bags[bag] = {"uris": found}
        checksums[bag] = hashlib.sha256(raw).hexdigest()
    return bags, checksums


def pinned(value, label):
    if value is not None and not SHA256.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def render(lab_sha256=None, counts_sha256=None):
    lab_sha256 = pinned(lab_sha256, "The lab table digest")
    counts_sha256 = pinned(counts_sha256, "The saved count digest")
    if counts_sha256 and not lab_sha256:
        raise ValueError("Saved counts are reused only by the lab follow-up Job")
    name = LAB_JOB if lab_sha256 else JOB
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
    bags, card_sha = bag_uris()
    config["bags"] = bags
    if counts_sha256:
        config["counts"] = {"path": COUNTS_INPUT, "sha256": counts_sha256}
    if lab_sha256:
        config["lab_fraction"] = {"path": LAB_INPUT, "sha256": lab_sha256}
    config_text = json.dumps(config, sort_keys=True)
    paths = (
        *PACKAGE,
        "scripts/ml/fit_optimus_l1_benchmark.py",
        "scripts/ml/run_e563_h1_residual90_ridge.py",
        ENTRY.replace(".", "/") + ".py",
    )
    payload, archive_sha = _package_payload(paths, config_text)
    if len(payload) >= PAYLOAD_LIMIT:
        raise ValueError("The worker payload exceeds the 120 KiB env-var limit")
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
            f"/fit-output/{name}",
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
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "experiment": "E577",
        PREFIX + "scope": "e577-h1-residual90-tumour-fraction-development-only",
        PREFIX + "prerequisite-jobs": "E563",
        PREFIX + "e563-aggregate-sha256": hashlib.sha256(source).hexdigest(),
        PREFIX + "e563-manifest-sha256": recorded["manifest_sha256"],
        PREFIX + "lab-fraction": f"pinned-{lab_sha256}" if lab_sha256 else "blocked",
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{name}",
    }
    for bag, checksum in card_sha.items():
        annotations[PREFIX + f"card-sha256-{bag.replace('_', '-')}"] = checksum
    # Requests equal limits. No ephemeral-storage, no scratch size limit, no deadline.
    job = _cpu_manifest(
        name,
        annotations,
        RESOURCES,
        settings,
        _worker_bootstrap(command, archive_sha, SCRATCH),
        None,
        "e577-tumour-fraction",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    source_root = f"{PROJECT}/{E563_JOB}"
    mounts = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": path,
            "readOnly": True,
        }
        for filename, path, _ in inputs.values()
    ] + [
        {
            "name": "results",
            "mountPath": f"{E563_INPUT}/{item}",
            "subPath": f"{source_root}/{item}",
            "readOnly": True,
        }
        for item in ("manifest.json", *E563_FILES)
    ]
    if counts_sha256:
        mounts.append(
            {
                "name": "results",
                "mountPath": COUNTS_INPUT,
                "subPath": f"{PROJECT}/{JOB}/{COUNTS}",
                "readOnly": True,
            }
        )
    if lab_sha256:
        mounts.append(
            {
                "name": "results",
                "mountPath": LAB_INPUT,
                "subPath": LAB_SOURCE,
                "readOnly": True,
            }
        )
    container["volumeMounts"] = [
        *mounts,
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help=f"Write {MANIFEST}")
    parser.add_argument("--lab-fraction-sha256", help="Pinned digest of LAB_SOURCE")
    parser.add_argument("--counts-sha256", help="Digest of the first Job's counts")
    args = parser.parse_args()
    job = render(args.lab_fraction_sha256, args.counts_sha256)
    text = json.dumps(job, indent=2) + "\n"
    if args.write:
        if job["metadata"]["name"] != JOB:
            raise ValueError(
                "Only the default mask-fraction Job is written to evidence"
            )
        (ROOT / MANIFEST).write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
