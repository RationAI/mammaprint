"""Render the submission-ready E638 CPU Job manifest locally. Never submits it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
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
from scripts.ml.run_e638_published_encoder_stacking import (
    E563_POOLED_FILES,
    WIDTHS,
    refuse_test_or_placeholder,
)


JOB = "mammaprint-e638-published-encoder-stacking-20261212-r2"
ENTRY = "scripts.ml.run_e638_published_encoder_stacking"
EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
E563_WITNESS = EVIDENCE / "e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
COORD_WITNESS = EVIDENCE / "h1-parse-residual90-aggregate-20261210.json"
H1_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml"
V2_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90/l1.yaml"
H0_CARD = "configs/data/embedded/cancer_mask_5_h_optimus_0/l1.yaml"
E563_INPUT = "/fit-input/e563"
SCRATCH = "/scratch/artifacts"
PREFIX = "mammaprint.rationai.org/"
RESOURCES = {"cpu": "4", "memory": "12Gi"}


def render(root: Path = ROOT) -> dict:
    root = Path(root)
    e563 = json.loads((root / E563_WITNESS.relative_to(ROOT)).read_bytes())
    custody = json.loads((root / COORD_WITNESS.relative_to(ROOT)).read_bytes())["custody"]

    h1_card_bytes = (root / H1_CARD).read_bytes()
    v2_card_bytes = (root / V2_CARD).read_bytes()
    h0_card_bytes = (root / H0_CARD).read_bytes()
    h0_uris = {
        split: yaml.safe_load(h0_card_bytes)["uris"][split]
        for split in ("train", "val")
    }
    refuse_test_or_placeholder(h0_uris)

    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config: dict = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    config["e563"] = {
        "directory": E563_INPUT,
        "manifest_sha256": e563["manifest_sha256"],
    }
    config["h0_archive"] = {
        "width": WIDTHS["h0_residual90"],
        "uris": h0_uris,
    }
    config["residual90"] = {
        split: {
            "tiles": info["shared_clean_tiles_per_modality"],
            "coordinate_sha256": info["shared_clean_coordinate_sets_sha256"],
        }
        for split, info in custody.items()
    }
    config["witnesses"] = {
        cohort: {
            arm: {
                metric: e563["cohorts"][cohort]["arm_metrics"][arm][metric]
                for metric in ("auroc", "index_mae")
            }
            for arm in ("h1_residual90", "virchow2_residual90")
        }
        for cohort in ("grouped_oof_1428", "validation_304")
    }

    config_text = json.dumps(config, sort_keys=True)
    paths = _minimal_package(ENTRY, root)
    payload, archive_sha = _package_payload(paths, config_text)
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *POOL_REQUIREMENTS, "scikit-learn")):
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
        'if ! "$@" 2>/scratch/worker/e638.private.stderr; then '
        "printf '%s\\n' 'E638 published encoder stacking worker failed.' >&2; exit 1; fi"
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
        PREFIX + "scope": "e638-published-l1-cm5-residual90-encoder-stacking-pca-dev-only",
        PREFIX + "prerequisite-jobs": "E563 (published H1/V2 residual90 pools), OPTIMUS-L1-SPLIT-PUBLICATION (H0)",
        PREFIX + "e563-manifest-sha256": e563["manifest_sha256"],
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        PREFIX + "input-cards-published": "true",
        PREFIX + "card-sha256-h1-residual90": hashlib.sha256(h1_card_bytes).hexdigest(),
        PREFIX + "card-sha256-v2-residual90": hashlib.sha256(v2_card_bytes).hexdigest(),
        PREFIX + "card-sha256-h0-parent": hashlib.sha256(h0_card_bytes).hexdigest(),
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
        "e638-published-encoder-stacking",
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
                "subPath": source,
                "readOnly": True,
            }
            for filename, source, _ in inputs.values()
        ]
        + [
            {
                "name": "results",
                "mountPath": f"{E563_INPUT}/{name}",
                "subPath": f"{e563_root}/{name}",
                "readOnly": True,
            }
            for name in ("manifest.json", *E563_POOLED_FILES.values())
        ]
        + [
            {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
            {"name": "scratch", "mountPath": "/scratch"},
        ]
    )
    return job


def main() -> None:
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
