"""Render the MP-SWEEP-OCT17-SEEDS-1 Jobs locally. Never submits them.

Stages, in order, for levels 2 to 5:

1. ``score``: rescore epithelium on the threshold scan (CPU, one Job per level).
2. ``ridge``: one ridge per mask on mean embeddings (CPU, one Job per level).
3. ``filter``: publish the three ``epithel_p50*`` datasets (CPU, one Job per level).
4. ``fit``: the sweep's mask axis on the corrected datasets (24 Jobs with three seeds
   on one GPU each, 72 fits).

Stages 2 and 3 need the scan card of the level, and stage 4 needs the three embedding
cards. The renderer refuses a card that still holds ``<run_id>``.
"""

import argparse
import hashlib
import json
from pathlib import PurePosixPath

import yaml

from scripts.ml import render_training_batch_job as training
from scripts.ml.render_e565_1_epithelium_scores_job import OVERLAY_REQUIREMENTS
from scripts.ml.render_e565_1_epithelium_scores_job import SOURCES as SCORE_SOURCES
from scripts.ml.render_l2_mask_threshold_grid_job import render_threshold_job
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    CONTEXT,
    NAMESPACE,
    POOL_REQUIREMENTS,
    REQUIREMENTS,
    ROOT,
    _cpu_manifest,
    _cpu_settings,
    _package_payload,
    _worker_bootstrap,
)
from scripts.ml.render_residual90_mask_threshold_jobs import CONFIG as SCAN_PINS
from scripts.ml.render_residual90_mask_threshold_jobs import level_config
from scripts.ml.run_e574_fcos_p24_filter_shards import EPITHELIUM_ROOT


EXPERIMENT = "MP-SWEEP-OCT17-SEEDS-1"
PREFIX = "mammaprint.rationai.org/"
JOB = "mammaprint-mp-sweep-oct17-seeds-1"
LEVELS = (2, 3, 4, 5)
CUTOFF = 0.25
MASKS_ENTRY = "scripts.ml.run_mp_sweep_oct17_seeds_1_epithelium_masks"
RIDGE_ENTRY = "scripts.ml.run_mp_sweep_oct17_seeds_1_mask_ridge"
SCAN_CARD = "configs/data/tiled/threshold_scan_epithel_p50/l{}.yaml"
TISSUE_CARD = "configs/data/embedded/tissue_only/l{}.yaml"
MASKS_CARD = "configs/data/embedded/{}/l{}.yaml"
# Corrected dataset, and the old one that its sweep key pointed to.
MASKS = {
    "e025p50": ("epithel_p50", "epithel"),
    "ean5p50": ("epithel_p50_and_cancer_5", "epithel_and_cancer_5"),
    "eor5p50": ("epithel_p50_or_cancer_5", "epithel_or_cancer_5"),
}
PROJECT = "/mnt/projects/mammaprint"
MAPPING = f"{PROJECT}/data_mapping.csv"

# Head of feat/tiling-values from 6 October 2026. The sweep Jobs checked out that branch,
# and its training code did not change between 8 September and the sweep.
RECIPE = "e86923d6223a5b88ad9efcc9bd3da9db31fbbfd2"
LAUNCHER = "8ad4676a2ee87a9b06ac47b973945462e07342c1"
AGGREGATORS = ("mean", "attention")
SEEDS = [0, 1, 2]
GPU = "mig-1g.10gb"
# Fits run together per level. Bounded by GPU memory (training_batch_memory.md) and by
# scratch: every fit downloads its own training and validation bags, as in the sweep.
PARALLEL = {2: 1, 3: 2, 4: 3, 5: 3}
FIT_MEMORY_GIB = {2: {"mean": 20, "attention": 40}, 3: {"mean": 20, "attention": 40}}


def read_card(path, key):
    card = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
    if "<" in json.dumps(card[key]):
        raise ValueError(f"{path} still holds <run_id>. Publish and verify it first.")
    return card


def mount(path, *, read_only=True):
    return {
        "name": "results",
        "mountPath": path,
        "subPath": path.removeprefix("/mnt/projects/"),
        "readOnly": read_only,
    }


def masks_job(stage, level, config, requirements, resources, mounts, scratch):
    """A CPU Job for one stage of the mask rebuild."""
    name = f"{JOB}-epi-{stage}-l{level}"
    config_text = json.dumps(config, sort_keys=True)
    payload, payload_sha = _package_payload(
        (
            *SCORE_SOURCES,
            "preprocessing/filter_embeddings.py",
            MASKS_ENTRY.replace(".", "/") + ".py",
        ),
        config_text,
    )
    command = ["uv", "run", "--no-project", "--python", "3.12"]
    for requirement in requirements:
        command.extend(("--with", requirement))
    command.extend(("python", "-m", MASKS_ENTRY, stage, "--config", CONFIG_NAME))
    command.extend(("--scratch", scratch, "--workers", resources["cpu"]))
    settings = _cpu_settings("1", payload, mlflow=True)
    settings.update(
        HOME="/scratch",
        XDG_CACHE_HOME="/scratch/.cache",
        UV_PYTHON_INSTALL_DIR="/scratch/uv-python",
        PYTHONDONTWRITEBYTECODE="1",
        GIT_TERMINAL_PROMPT="0",
        MLFLOW_TRACKING_USERNAME="kissmi",
        MLFLOW_HTTP_REQUEST_TIMEOUT="600",
    )
    job = _cpu_manifest(
        name,
        {
            PREFIX + "target-context": CONTEXT,
            PREFIX + "experiment": EXPERIMENT,
            PREFIX + "scope": f"epithelium-{stage}-l{level}-all-splits-no-labels",
            PREFIX + "source-payload-sha256": payload_sha,
            PREFIX + "input-config-sha256": hashlib.sha256(
                config_text.encode()
            ).hexdigest(),
        },
        resources,
        settings,
        _worker_bootstrap(command, payload_sha, "/scratch/artifacts"),
        None,
        f"epithelium-{stage}",
    )
    pod = job["spec"]["template"]["spec"]
    pod["nodeSelector"] = {"kubernetes.io/arch": "amd64"}
    pod["containers"][0]["volumeMounts"] = [
        *mounts,
        {"name": "scratch", "mountPath": "/scratch"},
    ]
    return job


def score_job(level):
    pins = json.loads((ROOT / SCAN_PINS).read_text())["levels"][str(level)]
    config = {
        "level": level,
        "scan": {key: pins["scores"][key] for key in ("uri", "sha256")},
        "epithelium_root": EPITHELIUM_ROOT,
        "data_mapping": MAPPING,
    }
    return masks_job(
        "score",
        level,
        config,
        (*REQUIREMENTS, *POOL_REQUIREMENTS, *OVERLAY_REQUIREMENTS),
        {"cpu": str(pins["cpu"]), "memory": pins["memory"]},
        [mount(EPITHELIUM_ROOT), mount(MAPPING)],
        "/scratch/artifacts",
    )


def filter_job(level):
    """The original filter Job's resources and work volume, with the corrected scan."""
    embeddings = f"{PROJECT}/embeddings"
    work = f"{PROJECT}/magnification-mask-screen"
    config = {
        "level": level,
        "scan": {
            "uri": read_card(SCAN_CARD.format(level), "raw_uris")["raw_uris"]["all"]
        },
        "embeddings": {
            "uri": read_card(TISSUE_CARD.format(level), "uris")["uris"]["all"],
            "path": f"{embeddings}/l{level}_tissue_embed",
        },
        "data_mapping": MAPPING,
        "epithelium_cutoff": CUTOFF,
    }
    return masks_job(
        "filter",
        level,
        config,
        (*REQUIREMENTS, *POOL_REQUIREMENTS),
        {"cpu": "16", "memory": "64Gi"},
        [mount(embeddings), mount(MAPPING), mount(work, read_only=False)],
        work,
    )


def ridge_job(level):
    config, cpus, memory = level_config(level)
    del config["residual_cutoff"], config["thresholds"], config["combined_grid"]
    scan = read_card(SCAN_CARD.format(level), "raw_uris")["raw_uris"]["all"]
    config |= {
        "experiment": EXPERIMENT,
        "scores": {"uri": scan},
        "epithelium_cutoff": CUTOFF,
    }
    name = f"mp-sweep-oct17-seeds-1-mask-ridge-l{level}"
    return render_threshold_job(
        json.dumps(config, sort_keys=True),
        f"mammaprint-{name}",
        f"/results/{name}",
        cpus,
        memory,
        entry=RIDGE_ENTRY,
        extra_paths=(
            "ml/__init__.py",
            "ml/ridge_screening.py",
            "scripts/ml/fit_magnification_mask_screen.py",
            RIDGE_ENTRY.replace(".", "/") + ".py",
        ),
    )


def fit_job(level, mask, aggregator):
    """Three seeds of one sweep configuration, trained with the sweep's own code."""
    family, old_family = MASKS[mask]
    card = read_card(MASKS_CARD.format(family, level), "uris")
    dataset = f"dataset.levels.{level}"
    parallel = PARALLEL[level]
    memory = parallel * FIT_MEMORY_GIB.get(level, {}).get(aggregator, 16)
    name = f"{JOB}-{mask}-l{level}-{aggregator}"
    job = training.render_job(
        argparse.Namespace(
            context=CONTEXT,
            namespace=NAMESPACE,
            job_name=name,
            batch_id=name.removeprefix("mammaprint-"),
            source_commit=LAUNCHER,
            overlay_base=RECIPE,
            overlay_embedding_loader=False,
            image="cerit.io/rationai/base:2.0.6",
            gpu=GPU,
            cpu="8",
            memory=f"{memory}Gi",
            shm="8Gi",
            scratch_size=None,
            ephemeral_storage=None,
            output_root=PurePosixPath(PROJECT, "training-batches", EXPERIMENT.lower()),
            username="kissmi",
            experiment="ml/train_mil_embeddings_regression",
            seeds=SEEDS,
            max_parallel=parallel,
            stage_embeddings=None,
            threads_per_fit=2,
            active_deadline_seconds=None,
            override=[
                # The recipe commit has only the old card. Its name and URIs are replaced.
                f"data/embedded={old_family}/l{level}",
                f"{dataset}.name={card['name']}",
                *(f"{dataset}.uris.{key}={uri}" for key, uri in card["uris"].items()),
                f"ml/aggregator={aggregator}",
                "ml/head=linear",
                "test_after_fit=false",
                "~datamodule.test",
                f"+logger.tags.data_variant={family}",
                f"+logger.tags.level=level_{level}",
                f"+logger.tags.rerun_of={EXPERIMENT.removesuffix('-1')}",
            ],
        )
    )
    volumes = job["spec"]["template"]["spec"]["volumes"]
    next(v for v in volumes if v["name"] == "scratch")["emptyDir"] = {}
    job["metadata"]["annotations"][PREFIX + "experiment"] = EXPERIMENT
    return job


def render(stage, levels=LEVELS):
    if stage == "fit":
        jobs = [
            fit_job(level, mask, aggregator)
            for level in levels
            for mask in MASKS
            for aggregator in AGGREGATORS
        ]
    else:
        stages = {"score": score_job, "ridge": ridge_job, "filter": filter_job}
        jobs = [stages[stage](level) for level in levels]
    return {"apiVersion": "v1", "kind": "List", "items": jobs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "ridge", "filter", "fit"))
    parser.add_argument("--level", type=int, choices=LEVELS)
    args = parser.parse_args()
    levels = LEVELS if args.level is None else (args.level,)
    print(json.dumps(render(args.stage, levels), indent=2))
