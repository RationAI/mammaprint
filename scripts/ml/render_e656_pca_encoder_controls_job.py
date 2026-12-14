"""Render the E656 development-only CPU Job locally."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as BASELINE_JOB
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_e638_published_encoder_stacking_job import (
    E563_INPUT,
    E563_WITNESS,
    H1_CARD,
    V2_CARD,
)
from scripts.ml.render_l1_cm5_encoder_fusion_job import FILES
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.run_e638_published_encoder_stacking import E563_POOLED_FILES
from scripts.ml.run_e656_pca_encoder_controls import (
    H1,
    OOF,
    STACK_256,
    TIFF,
    V2,
    VALIDATION,
)


JOB = "mammaprint-e656-pca-encoder-controls-20261214"
ENTRY = "scripts.ml.run_e656_pca_encoder_controls"
E638_WITNESS = (
    ROOT / "outputs/experiment-overview/evidence/"
    "e638-published-encoder-stacking-aggregate-20261212.json"
)
RESOURCES = {"cpu": "4", "memory": "8Gi"}


def render() -> dict:
    e563 = json.loads(E563_WITNESS.read_bytes())
    witness_bytes = E638_WITNESS.read_bytes()
    e638 = json.loads(witness_bytes)
    if e563["experiment"] != "E563" or e563["test_inputs"]:
        raise ValueError("Expected the development-only E563 baseline")
    if e638["experiment"] != "E638" or e638["test_inputs"]:
        raise ValueError("Expected the development-only E638 aggregate")

    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    config["e563"] = {
        "directory": E563_INPUT,
        "manifest_sha256": e563["manifest_sha256"],
    }
    config["e638_witness_sha256"] = hashlib.sha256(witness_bytes).hexdigest()

    tiff_arms = (H1, V2, STACK_256)
    other_arms = (
        *tiff_arms,
        "h1_pca256_only",
        "h1_pca512_only",
        "h1_v2_pca512_equal_concat",
    )
    witnesses = {}
    for cohort, arms in (
        (TIFF, tiff_arms),
        (OOF, other_arms),
        (VALIDATION, other_arms),
    ):
        frozen = e638["cohorts"][cohort]
        witnesses[cohort] = {
            key: frozen[key] for key in ("slides", "families", "bootstrap_draw_sha256")
        }
        witnesses[cohort]["arm_metrics"] = {
            arm: {
                metric: frozen["arm_metrics"][arm][metric]
                for metric in ("auroc", "index_mae")
            }
            for arm in arms
        }
    config["witnesses"] = witnesses

    payload, archive_sha = _package_payload(
        _minimal_package(ENTRY), json.dumps(config, sort_keys=True)
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in RUNTIME:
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
        )
    )
    protected = (
        f'if ! "$@" 2>/fit-output/.{JOB}.private.stderr; then '
        "printf '%s\n' 'E656 PCA control worker failed.' >&2; exit 1; fi"
    )
    settings = _cpu_settings(RESOURCES["cpu"], payload, mlflow=False)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    info = {
        "target-context": CONTEXT,
        "scope": "e656-same-coordinate-h1-v2-pca-controls-development-only",
        "e563-manifest-sha256": e563["manifest_sha256"],
        "e638-witness-sha256": config["e638_witness_sha256"],
        "source-payload-sha256": archive_sha,
        "h1-card-sha256": hashlib.sha256((ROOT / H1_CARD).read_bytes()).hexdigest(),
        "v2-card-sha256": hashlib.sha256((ROOT / V2_CARD).read_bytes()).hexdigest(),
        "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
    }
    job = _cpu_manifest(
        JOB,
        {f"mammaprint.rationai.org/{key}": value for key, value in info.items()},
        RESOURCES,
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, JOB, *command], archive_sha, "/scratch"
        ),
        None,
        "e656-pca-encoder-controls",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    reads = [
        (f"/fit-input/{filename}", subpath) for filename, subpath, _ in inputs.values()
    ] + [
        (f"{E563_INPUT}/{filename}", f"{PROJECT}/{BASELINE_JOB}/{filename}")
        for filename in ("manifest.json", *E563_POOLED_FILES.values())
    ]
    container["volumeMounts"] = [
        {"name": "results", "mountPath": mount, "subPath": source, "readOnly": True}
        for mount, source in reads
    ] + [
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", required=True, type=Path)
    args = parser.parse_args()
    args.write.write_text(json.dumps(render(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
