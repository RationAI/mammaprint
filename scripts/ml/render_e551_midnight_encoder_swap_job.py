"""Render the planned E551 CPU Job for exact submission review. Never submits it."""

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
from scripts.ml.run_e551_midnight_encoder_swap import (
    ARMS,
    E563_POOL_NAME,
    REPLAY_COHORTS,
    published_splits,
)


JOB = "mammaprint-e551-midnight-residual90-20261210"
ENTRY = "scripts.ml.run_e551_midnight_encoder_swap"
EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
E563_OUTPUT = f"{PROJECT}/mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210"
CARDS = {
    "midnight_12k": "configs/data/embedded/cancer_mask_5_midnight_12k/l1.yaml",
    "midnight_12k_spectra": (
        "configs/data/embedded/cancer_mask_5_midnight_12k_spectra/l1.yaml"
    ),
}
WIDTH = 3072
PLACEHOLDER = "mlflow-artifacts:/3/<run_id>/artifacts/{name}_{scope}"
PREFIX = "mammaprint.rationai.org/"


def card_uris(arm):
    """Read split URIs from the arm's data card; placeholders mean it is unpublished."""
    path = ROOT / CARDS[arm]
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
    if any("<" in uri for uri in found.values()):
        return found, None
    return found, hashlib.sha256(raw).hexdigest()


def render(*, require_published=False):
    reference = json.loads(
        (
            EVIDENCE / "e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
        ).read_bytes()
    )
    coordinates = json.loads(
        (EVIDENCE / "h1-parse-residual90-aggregate-20261210.json").read_bytes()
    )["custody"]
    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    inputs["pool_manifest"] = (
        "e563-manifest.json",
        f"{E563_OUTPUT}/manifest.json",
        reference["manifest_sha256"],
    )
    inputs["pool"] = (E563_POOL_NAME, f"{E563_OUTPUT}/{E563_POOL_NAME}", None)
    pins = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    arms, cards = {}, {}
    for arm in ARMS:
        uris, cards[arm] = card_uris(arm)
        arms[arm] = {"width": WIDTH, "uris": uris}
    pending = [arm for arm in ARMS if not published_splits(arms[arm])]
    if pending and require_published:
        raise ValueError(f"Cards are not published for {pending}")
    if (
        not pending
        and len({uri for spec in arms.values() for uri in spec["uris"].values()}) != 4
    ):
        raise ValueError("Expected four distinct Midnight development archives")
    config = {
        "reference_roster": pins["reference_roster"],
        "data_mapping": pins["data_mapping"],
        "e563_pool": {"path": pins["pool"]["path"], "manifest": pins["pool_manifest"]},
        "baseline": {
            cohort: {
                metric: reference["cohorts"][cohort]["arm_metrics"]["h1_residual90"][
                    metric
                ]
                for metric in ("auroc", "index_mae")
            }
            for cohort in REPLAY_COHORTS
        },
        "residual90": {
            split: {
                "tiles": info["shared_clean_tiles_per_modality"],
                "coordinate_sha256": info["shared_clean_coordinate_sets_sha256"],
            }
            for split, info in coordinates.items()
        },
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
    protected = (
        'if ! "$@" 2>/scratch/worker/e551.private.stderr; then '
        "printf '%s\n' 'E551 Midnight comparison worker failed.' >&2; exit 1; fi"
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
        PREFIX
        + "scope": "midnight-12k-l1-cm5-residual90-grouped-oof-validation-transport",
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        PREFIX + "e563-manifest-sha256": reference["manifest_sha256"],
        PREFIX + "prerequisite-jobs": "E549,E550",
        PREFIX + "input-cards-published": "false" if pending else "true",
    }
    for arm, checksum in cards.items():
        annotations[PREFIX + f"card-sha256-{arm.replace('_', '-')}"] = (
            checksum or "pending"
        )
    job = _cpu_manifest(
        JOB,
        annotations,
        {"cpu": "4", "memory": "6Gi"},
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command],
            archive_sha,
            "/scratch/artifacts",
        ),
        None,
        "e551-midnight-encoder-swap",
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
