"""Render the five E655 validation prototype review Jobs locally."""

import argparse
import json
from pathlib import Path

import yaml

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml.e595_ridge_core import refuse_unpublished
from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e492_nested_optimus_mitosis_job import bootstrap, package_payload
from scripts.ml.render_e573_prov_gigapath_ridge_job import shard_uris
from scripts.ml.render_e613_h1_concept_review_packet_job import (
    REQUIREMENTS as WSI_RUNTIME,
)
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_e636_test_followup_jobs import INPUTS, PREFIX, SCRATCH
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    PAYLOAD_ENV,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
)
from scripts.ml.run_e573_prov_gigapath_ridge import (
    refuse_unpublished as check_shard_uris,
)


ENTRY = "scripts.ml.run_e655_encoder_prototype_review"
EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
ENCODERS = {
    "h-optimus-0": ("A", "cancer_mask_5_h_optimus_0", 1536, True),
    "virchow2": ("B", "cancer_mask_5_qc_residual90", 2560, False),
    "prov-gigapath": ("C", "cancer_mask_5_qc_residual90_prov_gigapath", 1536, False),
    "midnight-12k": ("D", "cancer_mask_5_midnight_12k", 3072, True),
    "midnight-12k-spectra": ("E", "cancer_mask_5_midnight_12k_spectra", 3072, True),
}
RESOURCES = {"cpu": "4", "memory": "16Gi"}


def archive_config(encoder, card):
    uris = yaml.safe_load(card.read_bytes())["uris"]
    if encoder == "prov-gigapath":
        bases, _, pending = shard_uris()
        if pending or uris != {
            key: f"{base}/embeddings" for key, base in bases.items()
        }:
            raise ValueError("Prov-GigaPath shard URIs differ from the published card")
        check_shard_uris(bases)
        witness = json.loads(
            (EVIDENCE / "e573-prov-gigapath-ridge-aggregate-20261212.json").read_bytes()
        )
        return {
            "shards": {
                shard: {
                    "uri": uri,
                    "sha256": witness["embedding_shards"][shard][
                        "shard_manifest_sha256"
                    ],
                }
                for shard, uri in bases.items()
            }
        }
    if encoder in ("virchow2", "h-optimus-1"):
        witness = json.loads(
            (
                EVIDENCE / "e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
            ).read_bytes()
        )
        arm = "virchow2_residual90" if encoder == "virchow2" else "h1_residual90"
        inventory = witness["archive_inputs"][arm]
    elif encoder == "h-optimus-0":
        witness = json.loads(
            (
                EVIDENCE / "e638-published-encoder-stacking-aggregate-20261212.json"
            ).read_bytes()
        )
        inventory = witness["h0_archive_receipts"]
    else:
        witness = json.loads(
            (EVIDENCE / "e551-midnight-residual90-aggregate-20261213.json").read_bytes()
        )
        inventory = witness["archive_inputs"][encoder.replace("-", "_")]
    dev = {split: uris[split] for split in ("train", "val")}
    if dev != {split: item["uri"] for split, item in inventory.items()}:
        raise ValueError(
            "Published development URIs differ from the verified inventory"
        )
    spec = {"uris": dev, "inventory": inventory}
    refuse_unpublished({encoder: spec})
    return spec


def render(encoder):
    code, directory, width, filter_parent = ENCODERS[encoder]
    card = ROOT / "configs/data/embedded" / directory / "l1.yaml"
    roster_name, _, roster_sha = INPUTS["reference_roster"]
    config = {
        "reference_roster": {"path": f"/fit-input/{roster_name}", "sha256": roster_sha},
        "archive": archive_config(encoder, card)
        | {"width": width, "filter_parent": filter_parent},
        "encoder": encoder,
        "packet_code": code,
    }
    return render_review_job(
        f"e655-c16-review-{encoder}",
        ENTRY,
        config,
        card,
        "family-purged-c16-fit-and-validation-prototype-review",
    )


def render_review_job(base, entry, config, card, scope, *, extra_files=None):
    roster_name, roster_source, _ = INPUTS["reference_roster"]
    roster_mount = f"/fit-input/{roster_name}"
    job_name = f"mammaprint-{base}-20261214"
    payload, archive_sha = package_payload(
        _minimal_package(entry),
        json.dumps(config, sort_keys=True),
        extra_files=extra_files,
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in dict.fromkeys((*RUNTIME, *WSI_RUNTIME)):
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
            f"/fit-output/{base}",
        )
    )
    protected = (
        'if ! "$@" 2>/scratch/worker/worker.private.stderr; then '
        "stage=$(cat /scratch/artifacts/stage 2>/dev/null || echo startup); "
        f'printf "{base.partition("-")[0].upper()} failed at stage %s.\n" "$stage" >&2; exit 1; fi'
    )
    settings = _cpu_settings(RESOURCES["cpu"], "", mlflow=True)
    del settings[PAYLOAD_ENV]
    settings.update(
        payload,
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
        GIT_TERMINAL_PROMPT="0",
    )
    annotations = {
        PREFIX + "target-context": CONTEXT,
        PREFIX + "scope": scope,
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{base}",
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": digest(config),
        PREFIX + "input-card-sha256": file_digest(card),
    }
    job = _cpu_manifest(
        job_name,
        annotations,
        RESOURCES,
        settings,
        bootstrap(
            ["/bin/bash", "-c", protected, base, *command],
            tuple(payload),
            archive_sha,
            scratch=SCRATCH,
        ),
        None,
        base,
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["volumes"].append(
        {
            "name": "wsi-data",
            "persistentVolumeClaim": {"claimName": "data-ro", "readOnly": True},
        }
    )
    container = pod["containers"][0]
    container["securityContext"]["readOnlyRootFilesystem"] = True
    container["volumeMounts"] = [
        {
            "name": "results",
            "mountPath": roster_mount,
            "subPath": roster_source,
            "readOnly": True,
        },
        {"name": "results", "mountPath": "/fit-output", "subPath": PROJECT},
        {"name": "scratch", "mountPath": "/scratch"},
        {
            "name": "wsi-data",
            "mountPath": "/mnt/data/MOU/breast/mammaprint",
            "subPath": "MOU/breast/mammaprint",
            "readOnly": True,
        },
        {
            "name": "results",
            "mountPath": "/mnt/projects/quality_control/resampled_mammaprint",
            "subPath": "quality_control/resampled_mammaprint",
            "readOnly": True,
        },
    ]
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-dir", type=Path, required=True)
    args = parser.parse_args()
    for encoder in ENCODERS:
        path = args.write_dir / f"e655-c16-review-{encoder}.job.json"
        path.write_text(json.dumps(render(encoder), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
