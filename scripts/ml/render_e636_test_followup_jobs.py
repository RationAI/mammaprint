"""Render the E636 test inference and abstention Jobs locally."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from preprocessing.slide_statistics import digest
from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import (
    CARD,
    FCOS_LOCK,
    FCOS_LOCK_SHA,
    _minimal_package,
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
from scripts.ml.run_e628_h1_panther_epithelial_fcos import FCOS_VAL_RUN
from scripts.ml.run_e642_e636_test_inference import ARM


EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
E636_RESULTS = EVIDENCE / "e636-h1-panther-multiscale-epi-fcos-results-20261212.json"
E562_RESULTS = EVIDENCE / "e562-h1-l1-cm5-residual90-aggregate-20261210.json"
HELDOUT_CARD = ROOT / "configs/data/features/mitosis_fcos_x101_heldout.yaml"
FCOS_TEST_RUN = "3a6ae288a51a4a438e0c0b524074d594"
# Verified held-out summary, registered in fa42a12256d63d5145647bbe5e0cea5acf5d07ea.
FCOS_TEST_SHA = "bf803203afe5fd6581cdd69af1cccc52d74c799a77e65956783c7329bbd79dbd"
FCOS_TEST_BYTES = 22053

BASENAMES = {
    "inference": "e642-e636-test-inference",
    "abstention": "e643-e636-abstention",
    "c16-test": "e650-e636-c16-test-inference",
}
JOB_NAMES = {
    stage: f"mammaprint-{base}-20261213-r2"
    for stage, base in BASENAMES.items()
    if stage != "c16-test"
}
JOB_NAMES["c16-test"] = f"mammaprint-{BASENAMES['c16-test']}-20261214"
E636_REPLAY_NODE = "kub-cs1.priv.cerit-sc.cz"
E649_BASE = "e649-e636-c16-prototype-naming"
E649_RETRY_JOB = f"mammaprint-{E649_BASE}-20261214-r2"
C16_REPLAY_TOLERANCES = {"beta": 1e-4, "index_mae": 1e-6, "other_metrics": 1e-10}
ENTRIES = {
    "inference": "scripts.ml.run_e642_e636_test_inference",
    "abstention": "scripts.ml.run_e643_e636_abstention",
    "c16-test": "scripts.ml.run_e650_e636_c16_test_inference",
}
RESOURCES = {
    "inference": {"cpu": "4", "memory": "16Gi"},
    "abstention": {"cpu": "2", "memory": "4Gi"},
    "c16-test": {"cpu": "4", "memory": "8Gi"},
}
OUTPUT_MOUNT = Path("/fit-output")
SCRATCH = "/scratch/artifacts"
INPUTS = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
PREFIX = "mammaprint.rationai.org/"


def output_dir(stage: str) -> Path:
    return OUTPUT_MOUNT / BASENAMES[stage]


def common_config() -> dict:
    return {
        name: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for name, (filename, _, checksum) in INPUTS.items()
    }


def inference_config() -> dict:
    witness = json.loads(E636_RESULTS.read_bytes())
    if witness["experiment"] != "E636" or witness["test_inputs"]:
        raise ValueError("Expected the development-only E636 evidence")
    raw_lock = (ROOT / FCOS_LOCK).read_bytes()
    if hashlib.sha256(raw_lock).hexdigest() != FCOS_LOCK_SHA:
        raise ValueError("E492 FCOS lock SHA-256 mismatch")
    lock = json.loads(raw_lock)
    uris = yaml.safe_load((ROOT / CARD).read_bytes())["uris"]
    archive = {
        "uris": {split: uris[split] for split in ("train", "val")},
        "inventory": witness["archive_inputs"],
    }
    if archive["uris"] != {
        split: row["uri"] for split, row in archive["inventory"].items()
    }:
        raise ValueError("Development H1 card differs from E636")
    fcos_uris = yaml.safe_load(HELDOUT_CARD.read_bytes())["uris"]
    for split, run in (("val", FCOS_VAL_RUN), ("test", FCOS_TEST_RUN)):
        if fcos_uris[split] != f"mlflow-artifacts:/3/{run}/artifacts/summary.parquet":
            raise ValueError(
                f"{split} FCOS URI differs from the verified held-out summary"
            )
    test_tiles = json.loads(E562_RESULTS.read_bytes())["per_split"]["test"]
    betas = witness["fcos_betas"]
    return common_config() | {
        "archive": archive,
        "fcos": {
            "canonical_training_order_sha256": lock["canonical_training_order_sha256"],
            "train_numeric_witness_sha256": lock[
                "detector_training_numeric_witness_sha256"
            ],
            "train_shards": [
                {
                    key: shard[key]
                    for key in (
                        "shard",
                        "run_id",
                        "bytes",
                        "training_rows",
                        "numeric_witness_sha256",
                    )
                }
                for shard in lock["detector_shards"]
            ],
        },
        "witness": {
            "oof_beta": {
                str(row["fold"]): row["betas"]["panther_c24_epi"]["interaction"]
                for row in betas["grouped_oof_1428"]
            },
            "validation_beta": betas["validation_304"]["panther_c24_epi"][
                "interaction"
            ],
            "oof_metrics": witness["cohorts"]["grouped_oof_1428"]["arm_metrics"][ARM],
            "validation_metrics": witness["cohorts"]["validation_304"]["arm_metrics"][
                ARM
            ],
        },
        "test": {
            "archive_uri": uris["test"],
            "parent_tiles": test_tiles["parent_tiles"],
            "kept_tiles": test_tiles["kept_tiles"],
            "fcos": {
                "run_id": FCOS_TEST_RUN,
                "bytes": FCOS_TEST_BYTES,
                "sha256": FCOS_TEST_SHA,
            },
        },
    }


def render(stage: str) -> dict:
    base = BASENAMES[stage]
    config = inference_config()
    needs_mlflow = stage != "abstention"
    c16 = stage == "c16-test"
    review_files = {
        "review_receipt": "aggregate.json",
        "frozen_model": "frozen-c16.private.npz",
    }
    if c16:
        config = {
            "data_mapping": config["data_mapping"],
            "test": config["test"],
            "replay_tolerances": C16_REPLAY_TOLERANCES,
            **{name: f"/review-input/{file}" for name, file in review_files.items()},
        }
    elif not needs_mlflow:
        config = common_config() | {
            "inference_directory": str(output_dir("inference")),
            "inference_config_sha256": digest(config),
        }
    entry = ENTRIES[stage]
    paths = _minimal_package(entry, ROOT)
    payload, archive_sha = _package_payload(paths, json.dumps(config, sort_keys=True))
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    extra_requirements = POOL_REQUIREMENTS if needs_mlflow else ("matplotlib==3.10.8",)
    for requirement in dict.fromkeys((*RUNTIME, *extra_requirements)):
        command.extend(("--with", requirement))
    command.extend(
        (
            "python",
            "-m",
            entry,
            "--config",
            CONFIG_NAME,
            "--scratch",
            SCRATCH,
            "--output",
            str(output_dir(stage)),
        )
    )
    settings = _cpu_settings(RESOURCES[stage]["cpu"], payload, mlflow=needs_mlflow)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if not needs_mlflow:
        settings["MPLBACKEND"] = "Agg"
    protected = (
        'if ! "$@" 2>/scratch/worker/worker.private.stderr; then '
        "stage=$(cat /scratch/artifacts/stage 2>/dev/null || echo startup); "
        'printf "E636 follow-up failed at stage %s.\n" "$stage" >&2; exit 1; fi'
    )
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{base}",
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": digest(config),
        PREFIX + "e636-arm": "panther_c16_epi_plus_fcos_inter" if c16 else ARM,
    }
    if c16:
        annotations[PREFIX + "depends-on"] = E649_RETRY_JOB
        annotations[PREFIX + "scope"] = "fixed-e649-c16-model-historical-308-slide-test"
    elif not needs_mlflow:
        annotations[PREFIX + "depends-on"] = JOB_NAMES["inference"]
    job = _cpu_manifest(
        JOB_NAMES[stage],
        annotations,
        RESOURCES[stage],
        settings,
        _worker_bootstrap(
            ["/bin/bash", "-c", protected, base, *command], archive_sha, SCRATCH
        ),
        None,
        base,
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    if needs_mlflow:
        pod["affinity"] = {
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [
                        {
                            "matchFields": [
                                {
                                    "key": "metadata.name",
                                    "operator": "In",
                                    "values": [E636_REPLAY_NODE],
                                }
                            ]
                        }
                    ]
                }
            }
        }
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": f"/fit-input/{filename}",
            "subPath": source,
            "readOnly": True,
        }
        for key, (filename, source, _) in INPUTS.items()
        if not c16 or key == "data_mapping"
    ] + [
        {"name": "results", "mountPath": str(OUTPUT_MOUNT), "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    if c16:
        container["volumeMounts"].extend(
            {
                "name": "results",
                "mountPath": f"/review-input/{filename}",
                "subPath": f"{PROJECT}/{E649_BASE}/{filename}",
                "readOnly": True,
            }
            for filename in review_files.values()
        )
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(BASENAMES))
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(render(args.stage), indent=2) + "\n"
    if args.write:
        args.write.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
