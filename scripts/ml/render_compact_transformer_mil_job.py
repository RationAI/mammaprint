"""Render the four-arm compact transformer screen as one offline Job."""

import argparse
import hashlib
import json
import subprocess
from typing import Any

from scripts.ml import render_training_batch_job as batch
from scripts.ml.submit_compact_transformer_mil_job import (
    CONTEXT,
    H1_JOB_NAME,
    JOB_NAME,
    NAMESPACE,
)


BASE = "212a1cf5ceb3f1e76d4f232103e6edbaf37172cc"
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
OUTPUT = "/mnt/projects/mammaprint/training-batches/compact-transformer-20261207"
EXPERIMENT = "ml/train_mil_embeddings_compact_transformer_regression"
CARD = "cancer_mask_5/l2"
SPLIT_URIS = (
    "mlflow-artifacts:/3/b88229631c214c8e8d1161ce5f2ef23b/artifacts/l2_cancer_mask_5_embed_train",
    "mlflow-artifacts:/3/d47d498ad0524ad2b14a140779a66e4f/artifacts/l2_cancer_mask_5_embed_val",
)
H1_CARD = "cancer_mask_5_h_optimus_1/l1"
H1_SPLIT_URIS = (
    "mlflow-artifacts:/3/859fac2062e84837b3c2cbe66d4c165a/artifacts/l1_cancer_mask_5_h_optimus_1_embed_train",
    "mlflow-artifacts:/3/859fac2062e84837b3c2cbe66d4c165a/artifacts/l1_cancer_mask_5_h_optimus_1_embed_val",
)
H1_OUTPUT = "/mnt/projects/mammaprint/training-batches/h1-compact-transformer-20261207"
MAPPING = "/mnt/projects/mammaprint/data_mapping.csv"
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
TOPOLOGY_REFERENCE = "outputs/experiment-overview/evidence/mp-l3-transformer-mig24-memory-probe-20261207.json"
TOPOLOGY_SHA256 = "eaa2b9a729af0cae17a7214f36fe1f06d0cc48f78ac8542bb6c5f63fd3ea2f6f"
RUNTIME_OVERLAY = (
    f"configs/experiment/{EXPERIMENT}.yaml",
    "configs/ml/aggregator/compact_transformer.yaml",
    "configs/ml/metrics/prediction_sd.yaml",
    "configs/ml/metrics/r2.yaml",
    "configs/ml/metrics/strong_high_risk_misses.yaml",
    "ml/metrics/regression.py",
    "ml/models/aggregators/__init__.py",
    "ml/models/aggregators/compact_transformer.py",
)
ARMS = {
    "mean": ("ml/aggregator=mean",),
    "gated": ("ml/aggregator=abmil_attention",),
    "query": ("ml/aggregator=compact_transformer", "ml.aggregator.contextualize=false"),
    "contextual": (
        "ml/aggregator=compact_transformer",
        "ml.aggregator.contextualize=true",
    ),
}
SEEDS = (0, 1, 2)
GPU_PROFILE = "mig-2g.24gb"
MAX_PARALLEL = 5
STAGING = f"{batch.SCRATCH}/shared-embeddings"
TRAIN_VAL_MAPPING = f"{batch.SCRATCH}/train-val-mapping.csv"
MAPPING_PROJECTION = r"""import csv
import hashlib
import io
import sys
from pathlib import Path

source, destination, expected_sha = sys.argv[1:]
payload = Path(source).read_bytes()
if hashlib.sha256(payload).hexdigest() != expected_sha:
    sys.exit('Original mapping SHA-256 does not match the reviewed input')
reader = csv.DictReader(io.StringIO(payload.decode('utf-8-sig'), newline=''))
fields = ('path', 'split', 'mammaprint_index')
if not set(fields).issubset(reader.fieldnames or ()):
    sys.exit('Original mapping lacks the required path, split or index column')
splits = set()
with Path(destination).open('x', encoding='utf-8', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in reader:
        split = row['split']
        if split in ('train', 'val'):
            splits.add(split)
            writer.writerow({field: row[field] for field in fields})
if splits != {'train', 'val'}:
    sys.exit('Original mapping does not contain both train and validation rows')
"""
STAGE_INPUTS = rf""".venv/bin/python - {MAPPING} {TRAIN_VAL_MAPPING} {MAPPING_SHA256} <<'PY'
{MAPPING_PROJECTION}PY
mkdir -p {batch.SCRATCH}/input-downloads
TMPDIR={batch.SCRATCH}/input-downloads .venv/bin/python -m scripts.ml.stage_training_batch_embeddings \
    --train-uri "$6" --val-uri "$7" --output {STAGING}
"""


def git_output(*argv: str) -> str:
    return subprocess.check_output(["git", *argv], cwd=batch.ROOT, text=True).strip()


def reviewed_topology(gpu_profile: str = GPU_PROFILE) -> batch.JobTopology:
    reference = (batch.ROOT / TOPOLOGY_REFERENCE).read_bytes()
    if hashlib.sha256(reference).hexdigest() != TOPOLOGY_SHA256:
        raise ValueError("The topology reference differs from the reviewed manifest")
    spec = json.loads(reference)["spec"]
    pod = spec["template"]["spec"]
    container = pod["containers"][0]
    env = {item["name"]: item.get("value") for item in container["env"]}
    return {
        "gpu_limits": {f"nvidia.com/{gpu_profile}": 1},
        "node_selector": pod.get("nodeSelector", {}),
        "mounts": [
            mount for mount in container["volumeMounts"] if mount["name"] == "projects"
        ],
        "volumes": [
            volume for volume in pod["volumes"] if volume["name"] == "projects"
        ],
        "https_proxy": env["HTTPS_PROXY"],
        "no_proxy": env["NO_PROXY"],
        "ttl": spec["ttlSecondsAfterFinished"],
    }


def build_bootstrap(source: str, card_path: str, split_uris: tuple[str, str]) -> str:
    card = git_output("show", f"{BASE}:configs/data/embedded/{card_path}.yaml")
    for split, uri in zip(("train", "val"), split_uris, strict=True):
        if f'  {split}: "{uri}"' not in card.splitlines():
            raise ValueError(
                f"Published {card_path} {split} artifact differs from its reviewed pin"
            )

    # Verify the checked-out runtime bytes after applying the committed overlay.
    paths = (*batch.OVERLAY_PATHS, *RUNTIME_OVERLAY)
    checks = "\n".join(
        f'test "$(git hash-object {path})" = {git_output("rev-parse", f"{source}:{path}")}'
        for path in paths
    )
    runner = "exec .venv/bin/python -m scripts.ml.run_training_batch"
    return batch.BOOTSTRAP.replace(
        f"printf '%s\\n' \"$2\" > {batch.SCRATCH}/spec.json",
        f"{checks}\nprintf '%s\\n' \"$2\" > {batch.SCRATCH}/spec.json",
    ).replace(runner, STAGE_INPUTS + runner)


def render(source: str, *, h1_cm5: bool = False, mig10: bool = False) -> dict[str, Any]:
    if mig10 and not h1_cm5:
        raise ValueError("The MIG 10 profile is scoped to the H1 CM5 pilot.")
    gpu_profile = "mig-1g.10gb" if mig10 else GPU_PROFILE
    card = H1_CARD if h1_cm5 else CARD
    split_uris = H1_SPLIT_URIS if h1_cm5 else SPLIT_URIS
    job_name = H1_JOB_NAME if h1_cm5 else JOB_NAME
    level = 1 if h1_cm5 else 2
    uris_key = f"dataset.levels.{level}.uris"
    args = argparse.Namespace(
        context=CONTEXT,
        namespace=NAMESPACE,
        job_name=job_name,
        batch_id=job_name,
        source_commit=source,
        overlay_base=BASE,
        overlay_embedding_loader=False,
        image=IMAGE,
        gpu=gpu_profile,
        cpu="16",
        memory="48Gi",
        shm="8Gi",
        scratch_size="176Gi",
        ephemeral_storage=None if mig10 else "192Gi",
        output_root=H1_OUTPUT if h1_cm5 else OUTPUT,
        username="kissmi",
        experiment=EXPERIMENT,
        max_parallel=MAX_PARALLEL,
        threads_per_fit=2,
        active_deadline_seconds=None if mig10 else 432000,
    )
    common = [
        f"data/embedded={card}",
        f"dataset.data_mapping={TRAIN_VAL_MAPPING}",
        f"{uris_key}.train={STAGING}/train",
        f"{uris_key}.val={STAGING}/val",
        f"~{uris_key}.all",
        f"~{uris_key}.test",
        "~datamodule.test",
        "test_after_fit=false",
        f"+logger.tags.training_base_commit={BASE}",
    ]
    if h1_cm5:
        common.extend(
            [
                "ml.encoder.in_dim=1536",
                "metadata.description='L1 H-optimus-1 CM5 index regression with matched pooling arms.'",
            ]
        )
    runs = []
    for seed in SEEDS:
        args.seeds = (seed,)
        for arm, overrides in ARMS.items():
            args.override = [*common, *overrides, f"+logger.tags.training_arm={arm}"]
            (run,) = batch.seed_spec(args)["runs"]
            # The experiment config itself is supplied by the source overlay.
            argv = [
                f"+logger.tags.training_recipe_commit={source}"
                if value.startswith("+logger.tags.training_recipe_commit=")
                else value
                for value in run["argv"]
            ]
            runs.append({"id": f"{arm}-{run['id']}", "argv": argv})
    job = batch.render_job(
        args,
        spec={
            "version": 1,
            "batch_id": job_name,
            "max_parallel": MAX_PARALLEL,
            "runs": runs,
        },
        overlay_paths=RUNTIME_OVERLAY,
        bootstrap=build_bootstrap(source, card, split_uris),
        bootstrap_args=split_uris,
        topology=reviewed_topology(gpu_profile),
    )
    job["metadata"]["annotations"].update(
        {
            batch.ANNOTATION + "scope": "level-1-h1-cm5-train,val"
            if h1_cm5
            else "level-2-cm5-train,val",
            batch.ANNOTATION + "mapping-sha256": MAPPING_SHA256,
        }
    )
    return job


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True, type=batch.git_sha)
    parser.add_argument("--mig10", action="store_true", help="Request one 10 GB MIG.")
    parser.add_argument(
        "--h1-cm5", action="store_true", help="Use the published L1 H1 CM5 bags."
    )
    args = parser.parse_args(argv)
    try:
        print(
            json.dumps(
                render(args.source_commit, h1_cm5=args.h1_cm5, mig10=args.mig10),
                indent=2,
            )
        )
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Could not render the compact transformer Job: {error}\n")


if __name__ == "__main__":
    main()
