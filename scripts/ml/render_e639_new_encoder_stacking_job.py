"""Render the E639 new-encoder stacking CPU Job manifest locally. Never submits it.

While Prov-GigaPath (E573 shard 3), Midnight-12k (E549), or Midnight-12k-SPECTRA
(E550) still hold ``<run_id>`` placeholders in their dataset cards, rendering emits
a safe blocked draft manifest that the worker refuses. Pass ``--require-published``
once all three cards are updated and committed with verified MLflow run IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.ml.render_e85_e86_storage_local_fit import PROJECT, RUNTIME
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_e551_midnight_encoder_swap_job import (
    CARDS as MIDNIGHT_CARDS,
    WIDTH as MIDNIGHT_WIDTH,
    card_uris as midnight_card_uris,
)
from scripts.ml.render_e563_h1_residual90_ridge_job import JOB as E563_JOB
from scripts.ml.render_e573_prov_gigapath_embed_jobs import CARD as GIGA_CARD
from scripts.ml.render_e573_prov_gigapath_ridge_job import shard_uris as giga_shard_uris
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
from scripts.ml.run_e638_published_encoder_stacking import E563_POOLED_FILES


JOB = "mammaprint-e639-new-encoder-stacking-20261212"
ENTRY = "scripts.ml.run_e639_new_encoder_stacking"
EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
E563_WITNESS = EVIDENCE / "e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json"
COORD_WITNESS = EVIDENCE / "h1-parse-residual90-aggregate-20261210.json"
H1_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml"
V2_CARD = "configs/data/embedded/cancer_mask_5_qc_residual90/l1.yaml"
E563_INPUT = "/fit-input/e563"
SCRATCH = "/scratch/artifacts"
PREFIX = "mammaprint.rationai.org/"
RESOURCES = {"cpu": "4", "memory": "12Gi"}


def render(*, require_published: bool = False, root: Path = ROOT) -> dict:
    root = Path(root)
    e563 = json.loads((root / E563_WITNESS.relative_to(ROOT)).read_bytes())
    custody = json.loads((root / COORD_WITNESS.relative_to(ROOT)).read_bytes())["custody"]

    h1_card_bytes = (root / H1_CARD).read_bytes()
    v2_card_bytes = (root / V2_CARD).read_bytes()

    giga_shards, giga_card_sha, giga_pending = giga_shard_uris(root)
    midnight_specs = {}
    midnight_card_shas = {}
    pending = []
    if giga_pending:
        pending.append("prov_gigapath")
    for arm in ("midnight_12k", "midnight_12k_spectra"):
        uris, card_sha = midnight_card_uris(arm)
        midnight_specs[arm] = {"width": MIDNIGHT_WIDTH, "uris": uris}
        midnight_card_shas[arm] = card_sha
        if card_sha is None:
            pending.append(arm)

    if pending and require_published:
        raise ValueError(f"Unpublished dataset cards block E639: {pending}")

    inputs = {key: FILES[key] for key in ("reference_roster", "data_mapping")}
    config: dict = {
        key: {"path": f"/fit-input/{filename}", "sha256": checksum}
        for key, (filename, _, checksum) in inputs.items()
    }
    config["e563"] = {
        "directory": E563_INPUT,
        "manifest_sha256": e563["manifest_sha256"],
    }
    config["coordinates"] = {
        split: {
            "tiles": custody[split]["residual90_published_reference_tiles"],
            "sha256": custody[split]["shared_clean_coordinate_sets_sha256"],
        }
        for split in ("train", "val")
    }
    config["residual90"] = {
        split: {
            "tiles": info["shared_clean_tiles_per_modality"],
            "coordinate_sha256": info["shared_clean_coordinate_sets_sha256"],
        }
        for split, info in custody.items()
    }
    config["new_encoders"] = {
        "prov_gigapath": {
            "card": GIGA_CARD,
            "card_sha256": giga_card_sha,
            "shards": giga_shards,
        },
        **midnight_specs,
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
        'if ! "$@" 2>/scratch/worker/e639.private.stderr; then '
        "printf '%s\\n' 'E639 new-encoder stacking worker failed.' >&2; exit 1; fi"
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
        PREFIX + "scope": "e639-new-encoder-stacking-h1-gigapath-midnight-residual90-dev-only",
        PREFIX + "prerequisite-jobs": "E563 (published), E573 shard 3, E549 + split publication, E550 + split publication",
        PREFIX + "e563-manifest-sha256": e563["manifest_sha256"],
        PREFIX + "source-payload-sha256": archive_sha,
        PREFIX + "input-config-sha256": hashlib.sha256(
            config_text.encode()
        ).hexdigest(),
        PREFIX + "output-root": f"/mnt/projects/{PROJECT}/{JOB}",
        PREFIX + "input-cards-published": "false" if pending else "true",
        PREFIX + "card-sha256-h1-residual90": hashlib.sha256(h1_card_bytes).hexdigest(),
        PREFIX + "card-sha256-v2-residual90": hashlib.sha256(v2_card_bytes).hexdigest(),
        PREFIX + "card-sha256-prov-gigapath": giga_card_sha,
        PREFIX + "card-sha256-midnight-12k": midnight_card_shas["midnight_12k"] or "pending",
        PREFIX + "card-sha256-midnight-12k-spectra": midnight_card_shas["midnight_12k_spectra"] or "pending",
    }
    if pending:
        annotations[PREFIX + "submission-blocked"] = (
            "unpublished-new-encoder-cards:" + ",".join(pending)
        )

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
        "e639-new-encoder-stacking",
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
    parser.add_argument("--require-published", action="store_true")
    args = parser.parse_args()
    text = json.dumps(render(require_published=args.require_published), indent=2) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
