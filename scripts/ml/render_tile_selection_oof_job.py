"""Render an offline A40 Job for either grouped tile-selection comparison."""

import argparse
import json
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from scripts.ml import render_agent_attention_oof_job as agent
from scripts.ml import render_compact_transformer_mil_job as compact
from scripts.ml import render_training_batch_job as batch


if TYPE_CHECKING:
    from scripts.ml.run_training_batch import RunSpec


TOKEN_WORKER = "scripts.ml.stage_h1_cluster_tokens"
TOKEN_BAGS = f"{batch.SCRATCH}/cluster-token-bags"
TOKEN_FOLDS = f"{batch.SCRATCH}/cluster-token-folds"
H1_CARD = "cancer_mask_5_qc_residual90_h_optimus_1/l1"
H1_CARD_PATH = f"configs/data/embedded/{H1_CARD}.yaml"
H1_TRAIN_URI = (
    "mlflow-artifacts:/3/bd07838770304918a3571ed7151b8dc5/artifacts/"
    "cancer_mask_5_h_optimus_1_qc_residual90/embeddings_train"
)
COMMON_OVERLAY = (
    *agent.RUNTIME_OVERLAY,
    "ml/data/datasets/single_scale.py",
    # The current aggregator registry imports this class in both experiments.
    "ml/models/aggregators/cluster_tokens.py",
)


@dataclass(frozen=True)
class Plan:
    job_name: str
    card: str
    train_uri: str
    level: int
    cpu: str
    memory: str
    max_parallel: int
    training_folds: str
    arms: dict[str, tuple[str, ...]]
    overlay: tuple[str, ...] = COMMON_OVERLAY


PLANS = {
    "sampling": Plan(
        job_name="mp-l2-tissue-residual90-agent-sampling-20261210",
        card=agent.CARD,
        train_uri=agent.TRAIN_URI,
        level=2,
        cpu="16",
        memory="80Gi",
        max_parallel=2,
        training_folds=agent.FOLD_ROOT,
        arms={
            "uniform1024": ("datamodule.train.train_tile_cap=1024",),
            "uniform256": ("datamodule.train.train_tile_cap=256",),
            "spatial256": (
                "datamodule.train.train_tile_cap=256",
                "+datamodule.train.tile_sampling=spatial",
            ),
        },
    ),
    "clusters": Plan(
        job_name="mp-h1-l1-cm5-residual90-cluster-oof-20261210",
        card=H1_CARD,
        train_uri=H1_TRAIN_URI,
        level=1,
        cpu="12",
        memory="48Gi",
        max_parallel=2,
        training_folds=TOKEN_FOLDS,
        arms={
            "weighted": ("ml.aggregator.contextualize=false",),
            "transformer": ("ml.aggregator.contextualize=true",),
        },
        overlay=(
            *COMMON_OVERLAY,
            H1_CARD_PATH,
            TOKEN_WORKER.replace(".", "/") + ".py",
            "ml/models/encoders/__init__.py",
            "ml/models/encoders/counted_tile_projector.py",
            "configs/ml/encoder/counted_tile_projector.yaml",
            "configs/ml/aggregator/cluster_tokens.yaml",
        ),
    ),
}


def build_bootstrap(source: str, experiment: str, plan: Plan) -> str:
    card_path = f"configs/data/embedded/{plan.card}.yaml"
    card_ref = source if card_path in plan.overlay else compact.BASE
    card = compact.git_output("show", f"{card_ref}:{card_path}")
    if f'  train: "{plan.train_uri}"' not in card.splitlines():
        raise ValueError(
            "The training artifact differs from its reviewed dataset card."
        )

    checks = "\n".join(
        f'test "$(git hash-object {path})" = {compact.git_output("rev-parse", f"{source}:{path}")}'
        for path in (*batch.OVERLAY_PATHS, *plan.overlay)
    )
    run_command = ".venv/bin/python -m scripts.ml.run_training_batch"
    before, runner_flags = batch.BOOTSTRAP.split(f"exec {run_command}", maxsplit=1)
    writer = f"printf '%s\\n' \"$2\" > {batch.SCRATCH}/spec.json"
    setup, probe = before.split(writer, maxsplit=1)
    setup = setup.replace("set -euo pipefail\n", "set -euo pipefail\numask 077\n", 1)
    prepare = f".venv/bin/python -m {agent.PREPARE} --roster {agent.ROSTER} --mapping {compact.MAPPING}"
    stage_inputs = rf"""mkdir -p {batch.SCRATCH}/shared-embeddings {batch.SCRATCH}/input-downloads
TMPDIR={batch.SCRATCH}/input-downloads .venv/bin/python - "$6" {agent.STAGED} <<'PY'
import json
import sys
from pathlib import Path

from scripts.ml.stage_training_batch_embeddings import stage_split

try:
    inventory = stage_split(sys.argv[1], Path(sys.argv[2]))
except Exception:
    raise SystemExit("Training archive staging failed.") from None
print("staged_embeddings=" + json.dumps(inventory), flush=True)
PY
{prepare} --embeddings {agent.STAGED} --output {agent.FOLD_ROOT}
"""
    if experiment == "clusters":
        stage_inputs += rf"""OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv/bin/python -m {TOKEN_WORKER} --input {agent.STAGED} --output {TOKEN_BAGS} \
    --roster {agent.FOLD_ROOT}/roster.private.csv --workers 4
{prepare} --embeddings {TOKEN_BAGS} --output {plan.training_folds}
"""
    dispatch = rf"""exec .venv/bin/python -c '
import subprocess
import sys
from pathlib import Path

from scripts.ml.run_training_batch import main

output_root, attempt, execution = sys.argv[1:4]
status = main(sys.argv[4:])
if status:
    raise SystemExit(status)
run_root = Path(output_root) / "{plan.job_name}" / attempt / execution
subprocess.run(
    [sys.executable, "-m", "{agent.EVALUATE}", "--experiment", "{experiment}",
     "--folds", "{plan.training_folds}", "--ridge-folds", "{agent.FOLD_ROOT}",
     "--runs", str(run_root), "--output", str(run_root / "aggregate.json")],
    check=True,
)
' "$3" "$5" "$TRAIN_POD_UID"
"""
    return (
        setup
        + checks
        + "\n"
        + writer
        + probe
        + stage_inputs
        + dispatch.rstrip("\n")
        + runner_flags
    )


def fold_run(args: argparse.Namespace, plan: Plan, fold: int, arm: str) -> "RunSpec":
    root = f"{plan.training_folds}/fold-{fold}"
    levels = f"dataset.levels.{plan.level}.uris"
    model = (
        (
            "ml/aggregator=agent_attention",
            "+trainer.callbacks.outer_predictions.capped_tiles=256",
        )
        if plan.level == 2
        else (
            "ml/encoder=counted_tile_projector",
            "ml/aggregator=cluster_tokens",
            "feature_dim=256",
            "datamodule.train.train_tile_cap=null",
        )
    )
    args.override = [
        f"data/embedded={plan.card}",
        f"dataset.data_mapping={root}/mapping.csv",
        f"{levels}.train={root}/train",
        f"{levels}.val={root}/val",
        f"{levels}.test={root}/held",
        f"~{levels}.all",
        "test_after_fit=true",
        f"+trainer.callbacks.outer_predictions._target_={agent.EVALUATE}.OuterPredictions",
        "++logger.log_model=false",
        "metadata.description='Residual90 original-training family-held folds.'",
        f"+logger.tags.training_base_commit={compact.BASE}",
        f"+logger.tags.training_arm={arm}",
        f"+logger.tags.training_outer_fold=fold-{fold}",
        *model,
        *plan.arms[arm],
    ]
    (run,) = batch.seed_spec(args)["runs"]
    argv = [
        f"+logger.tags.training_recipe_commit={args.source_commit}"
        if value.startswith("+logger.tags.training_recipe_commit=")
        else value
        for value in run["argv"]
    ]
    argv.append(
        "++trainer.callbacks.model_checkpoint.dirpath=$"
        "{oc.env:TRAIN_RUN_DIR}/checkpoints"
    )
    return {"id": f"{arm}-fold-{fold}", "argv": argv}


def render(source: str, experiment: str) -> dict[str, Any]:
    plan = PLANS[experiment]
    output_parent = batch.PROJECTS / "mammaprint/training-batches"
    args = argparse.Namespace(
        context=compact.CONTEXT,
        namespace=compact.NAMESPACE,
        job_name=plan.job_name,
        batch_id=plan.job_name,
        source_commit=batch.git_sha(source),
        overlay_base=compact.BASE,
        overlay_embedding_loader=False,
        image=compact.IMAGE,
        gpu="a40",
        cpu=plan.cpu,
        memory=plan.memory,
        shm="8Gi",
        scratch_size=None,
        ephemeral_storage=None,
        active_deadline_seconds=None,
        output_root=str(output_parent / plan.job_name),
        username="kissmi",
        experiment=compact.EXPERIMENT,
        seeds=(agent.SEED,),
        max_parallel=plan.max_parallel,
        threads_per_fit=2,
    )
    job = batch.render_job(
        args,
        spec={
            "version": 1,
            "batch_id": plan.job_name,
            "max_parallel": plan.max_parallel,
            "runs": [
                fold_run(args, plan, fold, arm)
                for fold in agent.FOLDS
                for arm in plan.arms
            ],
        },
        overlay_paths=plan.overlay,
        bootstrap=build_bootstrap(source, experiment, plan),
        bootstrap_args=(plan.train_uri,),
        topology=agent.reviewed_topology(),
    )
    pod = job["spec"]["template"]["spec"]
    for volume in pod["volumes"]:
        if volume["name"] == "scratch":
            volume["emptyDir"].pop("sizeLimit", None)
    pod["containers"][0]["env"].append(
        {"name": "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "value": "false"}
    )
    job["metadata"]["annotations"].update(
        {
            batch.ANNOTATION + "scope": f"residual90-{experiment}-original-train",
            batch.ANNOTATION + "mapping-sha256": compact.MAPPING_SHA256,
            batch.ANNOTATION + "roster-sha256": agent.ROSTER_SHA256,
        }
    )
    return job


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=tuple(PLANS))
    parser.add_argument("--source-commit", required=True, type=batch.git_sha)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(render(args.source_commit, args.experiment), indent=2))
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Could not render the tile-selection Job: {error}\n")


if __name__ == "__main__":
    main()
