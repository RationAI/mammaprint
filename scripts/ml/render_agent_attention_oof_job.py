"""Render the fixed five-fold residual90 agent-attention Job locally."""

import argparse
import json
import subprocess
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from scripts.ml import render_compact_transformer_mil_job as compact
from scripts.ml import render_training_batch_job as batch


if TYPE_CHECKING:
    from scripts.ml.run_training_batch import RunSpec


JOB_NAME = "mp-l2-tissue-residual90-agent-oof-20261210"
RETRY_JOB_NAME = f"{JOB_NAME}-r1"
SEED = 0
FOLDS = (1, 2, 3, 4, 5)
ARMS = {
    "agent": ("ml/aggregator=agent_attention",),
    "query": compact.ARMS["query"],
    "gated": compact.ARMS["gated"],
    "mean": compact.ARMS["mean"],
}
CARD = "tissue_only_qc_residual90/l2"
TRAIN_URI = (
    "mlflow-artifacts:/3/8a79b450d8244f888ae86b67af6c4d2c/artifacts/embeddings_train"
)
ROSTER = "/mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv"
ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
OUTPUT = "/mnt/projects/mammaprint/training-batches/agent-attention-oof-20261210"
STAGED = f"{batch.SCRATCH}/shared-embeddings/train"
FOLD_ROOT = f"{batch.SCRATCH}/grouped-input"
PREPARE = "scripts.ml.prepare_agent_attention_folds"
EVALUATE = "scripts.ml.evaluate_agent_attention_oof"
RUNTIME_OVERLAY = (
    *compact.RUNTIME_OVERLAY,
    "ml/models/aggregators/agent_attention.py",
    "configs/ml/aggregator/agent_attention.yaml",
    PREPARE.replace(".", "/") + ".py",
    EVALUATE.replace(".", "/") + ".py",
)


def build_bootstrap(source: str) -> str:
    card_path = f"configs/data/embedded/{CARD}.yaml"
    card = compact.git_output("show", f"{compact.BASE}:{card_path}")
    if f'  train: "{TRAIN_URI}"' not in card.splitlines():
        raise ValueError(
            "The published training artifact differs from its reviewed pin"
        )

    checks = "\n".join(
        f'test "$(git hash-object {path})" = {compact.git_output("rev-parse", f"{source}:{path}")}'
        for path in (*batch.OVERLAY_PATHS, *RUNTIME_OVERLAY)
    )
    run_command = ".venv/bin/python -m scripts.ml.run_training_batch"
    before, runner_flags = batch.BOOTSTRAP.split(f"exec {run_command}", maxsplit=1)
    writer = f"printf '%s\\n' \"$2\" > {batch.SCRATCH}/spec.json"
    setup, probe = before.split(writer, maxsplit=1)
    stage_inputs = rf"""mkdir -p {batch.SCRATCH}/shared-embeddings {batch.SCRATCH}/input-downloads
TMPDIR={batch.SCRATCH}/input-downloads .venv/bin/python - "$6" {STAGED} <<'PY'
import json
import sys
from pathlib import Path

from scripts.ml.stage_training_batch_embeddings import stage_split

print("staged_embeddings=" + json.dumps(stage_split(sys.argv[1], Path(sys.argv[2]))), flush=True)
PY
.venv/bin/python -m {PREPARE} \
    --roster {ROSTER} --mapping {compact.MAPPING} \
    --embeddings {STAGED} --output {FOLD_ROOT}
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
run_root = Path(output_root) / "{JOB_NAME}" / attempt / execution
subprocess.run(
    [sys.executable, "-m", "{EVALUATE}", "--folds", "{FOLD_ROOT}", "--runs", str(run_root),
     "--output", str(run_root / "aggregate.json")],
    check=True,
)
' "$3" "$5" "$TRAIN_POD_UID"
"""
    setup = setup.replace("set -euo pipefail\n", "set -euo pipefail\numask 077\n", 1)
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


def reviewed_topology() -> batch.JobTopology:
    topology = compact.reviewed_topology("gpu")
    topology["node_selector"] = {"nvidia.com/gpu.product": "NVIDIA-A40"}
    projects = next(
        mount for mount in topology["mounts"] if mount["name"] == "projects"
    )
    read_only = [
        {
            "name": projects["name"],
            "mountPath": path,
            "subPath": str(PurePosixPath(path).relative_to(batch.PROJECTS)),
            "readOnly": True,
        }
        for path in (ROSTER, compact.MAPPING)
    ]
    output_parent = PurePosixPath(OUTPUT).parent
    topology["mounts"] = [
        *read_only,
        {
            "name": projects["name"],
            "mountPath": str(output_parent),
            "subPath": str(output_parent.relative_to(batch.PROJECTS)),
        },
    ]
    return topology


def fold_run(args: argparse.Namespace, fold: int, arm: str) -> "RunSpec":
    root = f"{FOLD_ROOT}/fold-{fold}"
    args.override = [
        f"data/embedded={CARD}",
        f"dataset.data_mapping={root}/mapping.csv",
        f"dataset.levels.2.uris.train={root}/train",
        f"dataset.levels.2.uris.val={root}/val",
        f"dataset.levels.2.uris.test={root}/held",
        "~dataset.levels.2.uris.all",
        "test_after_fit=true",
        f"+trainer.callbacks.outer_predictions._target_={EVALUATE}.OuterPredictions",
        "++logger.log_model=false",
        "metadata.description='L2 tissue residual90 original-training family-held folds.'",
        f"+logger.tags.training_base_commit={compact.BASE}",
        f"+logger.tags.training_arm={arm}",
        f"+logger.tags.training_outer_fold=fold-{fold}",
        *ARMS[arm],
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


def render(source: str, *, retry: bool = False) -> dict[str, Any]:
    args = argparse.Namespace(
        context=compact.CONTEXT,
        namespace=compact.NAMESPACE,
        job_name=RETRY_JOB_NAME if retry else JOB_NAME,
        batch_id=JOB_NAME,
        source_commit=batch.git_sha(source),
        overlay_base=compact.BASE,
        overlay_embedding_loader=False,
        image=compact.IMAGE,
        gpu="a40",
        cpu="16",
        memory="80Gi",
        shm="8Gi",
        scratch_size=None,
        ephemeral_storage=None,
        active_deadline_seconds=None,
        output_root=OUTPUT,
        username="kissmi",
        experiment=compact.EXPERIMENT,
        seeds=(SEED,),
        max_parallel=2,
        threads_per_fit=2,
    )
    job = batch.render_job(
        args,
        spec={
            "version": 1,
            "batch_id": JOB_NAME,
            "max_parallel": args.max_parallel,
            "runs": [fold_run(args, fold, arm) for fold in FOLDS for arm in ARMS],
        },
        overlay_paths=RUNTIME_OVERLAY,
        bootstrap=build_bootstrap(source),
        bootstrap_args=(TRAIN_URI,),
        topology=reviewed_topology(),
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
            batch.ANNOTATION + "scope": "level-2-tissue-residual90-original-train",
            batch.ANNOTATION + "mapping-sha256": compact.MAPPING_SHA256,
            batch.ANNOTATION + "roster-sha256": ROSTER_SHA256,
        }
    )
    return job


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True, type=batch.git_sha)
    parser.add_argument(
        "--retry", action="store_true", help="Render the retry attempt."
    )
    args = parser.parse_args(argv)
    try:
        print(json.dumps(render(args.source_commit, retry=args.retry), indent=2))
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Could not render the grouped agent-attention Job: {error}\n")


if __name__ == "__main__":
    main()
