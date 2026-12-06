"""Recover the 18 reviewed seed 0-2 sweep runs without test scores.

Preview: uv run python scripts/ml/retry_failed_non_h100_sweep_jobs.py
Submit one: uv run python scripts/ml/retry_failed_non_h100_sweep_jobs.py --apply

Each invocation plans at most one job by default, submits only with --apply, and
exits. Run it again whenever you want the next recovery. --max-jobs sets an
explicit batch size; repeat --run-id to select particular reviewed runs.

The list comes from the MLflow console-log audit on 2026-10-13. Seventeen runs
need training again; one reached testing and can replay test from its checkpoint.
Training retries create new MLflow runs with the original configuration name and
a recovery_of tag. Test recovery appends to its original run and backs up its log.
Original runs and Kubernetes jobs are retained.
Recovery placement defaults to mig-2g.20gb and mig-1g.10gb, with each job
assigned to the eligible MIG queue with the fewest projected waiting jobs.
--gpu A40 explicitly places this invocation's recoveries on A40 instead.
"""

import argparse
import math
import re
import shlex
import tempfile
from collections import Counter
from pathlib import Path

from kube_jobs import storage, submit_job
from kube_jobs.constants import JOB_NAMESPACE
from mlflow import MlflowClient
from omegaconf import OmegaConf

if __package__:
    from scripts.ml import run_train_sweep as sweep
    from scripts.ml.retry_failed_jobs import _batch_api, list_jobs
else:
    import run_train_sweep as sweep
    from retry_failed_jobs import _batch_api, list_jobs


# Only these reviewed runs are eligible; unrelated future incomplete runs require
# their own review to decide whether fit completed or only test should be replayed.
REVIEWED_RUN_IDS = (
    "37bcc96404fe435b88f695866d57ff5d",
    "31887722a06c4d0a88a4e678d5b8a80a",
    "d6120847705948cc9fd3f7ac73be39f6",
    "42d32b3a553b4c5ebd24fb225e678231",
    "e58d0c3fa394450b8096f7de0b6c6a02",
    "4f99ed9c996741efa0aeb433c74e6553",
    "a9eb931df9994555bdc9077234b7ed5d",
    "e5d08168204147fcbdb847cfdf6f772d",
    "88029af0eb7b48a39c79d85fb23d1711",
    "db23dfa5e2094a7397692d200ba47411",
    "13baa5c80cbe4d0cbb48e4c6545e7b5c",
    "5825f8209eea44d0ae088e5bc5278706",
    "f932d03661824af59b67969717cdcac3",
    "e88f4e4c4a2f4dab8303939c16905e82",
    "4ac0e3bb04174becbdd64708c6aed510",
    "6a1196563def4f3cb5e72fb0ddbb2d40",
    "e2534eecc96c4248b2d42a125aec3b76",
    "a498a8627caf4ccab069c53fd5ce422b",
)
TEST_ONLY_RUN_ID = "d6120847705948cc9fd3f7ac73be39f6"
RECOVERY_GPUS = ("mig-2g.20gb", "mig-1g.10gb")
NAME_PATTERN = re.compile(
    r"^mammaprint-sweep-(?P<dataset>tissue|cm5|cm9|e025|eor5|ean5)-"
    r"l(?P<level>[2-5])-(?P<head>mlp|linear)-"
    r"(?P<aggregator>mean|max|attention|transformer)-"
    r"(?P<objective>bce|regression|joint)-s(?P<seed>[0-2])$"
)
TEST_METRICS = {
    "bce": "test/f1",
    "regression": "test/thresholded_f1",
    "joint": "test/joint_f1",
}


def _run_state(
    mlflow: MlflowClient, experiment_id: str, name: str, metric: str
) -> tuple[bool, bool]:
    runs = mlflow.search_runs(
        [experiment_id], filter_string=f"attributes.run_name = '{name}'",
        max_results=50_000,
    )
    scored = any(math.isfinite(run.data.metrics.get(metric, math.nan)) for run in runs)
    active = any(run.info.status == "RUNNING" for run in runs)
    return scored, active


def _training_command(mlflow: MlflowClient, run_id: str, dst: Path) -> str:
    dst.mkdir(parents=True, exist_ok=True)
    path = mlflow.download_artifacts(run_id, "configs/hydra.yaml", str(dst))
    config = OmegaConf.load(path)
    overrides = OmegaConf.select(config, "overrides.task")
    if overrides is None:
        overrides = OmegaConf.select(config, "hydra.overrides.task")
    if not overrides:
        raise ValueError(f"No original Hydra overrides for {run_id}.")
    drop = {"mode", "checkpoint", "test_after_fit", "logger.run_id"}
    kept = [str(o) for o in overrides if str(o).split("=", 1)[0].lstrip("+~") not in drop]
    return shlex.join([
        "uv", "run", "-m", "ml.train", *kept, "mode=fit", "test_after_fit=true",
        f"++logger.tags.recovery_of={run_id}",
    ])


def _positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Batch size must be at least 1.")
    return result


def _job_in_flight(job) -> bool:
    if job.metadata.deletion_timestamp or (job.status and job.status.active):
        return True
    if job.status:
        terminal = bool(job.status.succeeded) or any(
            condition.type in {"Complete", "Failed"} and condition.status == "True"
            for condition in (job.status.conditions or [])
        )
        if terminal:
            return False
    # A newly created Job may not have an active count yet.
    return True


def _next_recovery_job_name(base_name: str, jobs) -> str | None:
    pattern = re.compile(re.escape(base_name) + r"(?:-\d+)?$")
    attempts = [job for job in jobs if pattern.fullmatch(job.metadata.name)]
    if any(_job_in_flight(job) for job in attempts):
        return None
    existing = {job.metadata.name for job in attempts}
    if base_name not in existing:
        return base_name
    attempt = 2
    while f"{base_name}-{attempt}" in existing:
        attempt += 1
    return f"{base_name}-{attempt}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Submit this invocation's selected recovery jobs.")
    parser.add_argument("--max-jobs", type=_positive_int, default=1,
                        help="Maximum jobs to plan/submit in this invocation (default: 1).")
    parser.add_argument("--run-id", action="append", choices=REVIEWED_RUN_IDS,
                        help="Select a reviewed source run; repeat to select several.")
    parser.add_argument("--gpu", choices=("A40", *RECOVERY_GPUS),
                        help="Pin this invocation to one GPU type (default: both MIG types).")
    parser.add_argument("--git-ref", default=sweep.GIT_REF, help="Code ref used by recovery pods.")
    args = parser.parse_args()

    mlflow = MlflowClient(tracking_uri=sweep.MLFLOW_LOOKUP_URI)
    batch = _batch_api()
    jobs = list_jobs(batch)
    active_names = {
        re.sub(r"(?:-\d+)+$", "", job.metadata.name)
        for job in jobs if _job_in_flight(job)
    }
    # Configure the imported sweep policy for this process only. Eligibility and
    # RAM and GPU eligibility rules stay centralized in run_train_sweep.py.
    requested_gpus = (args.gpu,) if args.gpu else RECOVERY_GPUS
    sweep.GPUS = tuple(gpu for gpu in requested_gpus if gpu in sweep.GPUS)
    if not sweep.GPUS:
        raise ValueError("The sweep policy contains no requested GPU types.")
    waiting = sweep.pending_gpu_counts(sweep.USERNAME)
    projected = {gpu: waiting.get(gpu, 0) for gpu in sweep.GPUS}
    plan = []
    eligible = []
    run_ids = tuple(dict.fromkeys(args.run_id)) if args.run_id else REVIEWED_RUN_IDS
    for run_id in run_ids:
        run = mlflow.get_run(run_id)
        name = run.info.run_name
        match = NAME_PATTERN.fullmatch(name)
        if not match:
            raise ValueError(f"Reviewed run has an unexpected configuration name: {name}")
        config = match.groupdict()
        metric = TEST_METRICS[config["objective"]]
        mode = "test" if run_id == TEST_ONLY_RUN_ID else "fit"
        prefix = "mammaprint-resume-test-" if mode == "test" else "mammaprint-retry-"
        job_name = _next_recovery_job_name(prefix + run_id, jobs)
        scored, active = _run_state(mlflow, run.info.experiment_id, name, metric)
        if scored:
            print(f"Skip {name}: a test score already exists.")
            continue
        if name in active_names or job_name is None or active:
            print(f"Skip {name}: an original/recovery job or active MLflow run already exists.")
            continue
        eligible.append((run_id, run, config, metric, mode, job_name))
    print(f"Eligible recoveries: {len(eligible)}; selected this invocation: {min(len(eligible), args.max_jobs)}.")
    with tempfile.TemporaryDirectory(prefix="mammaprint-recovery-") as tmp:
        for run_id, run, config, metric, mode, job_name in eligible[:args.max_jobs]:
            name = run.info.run_name
            resources = sweep._resources_for_job(
                projected,
                config["dataset"], sweep.DATASETS[config["dataset"]],
                int(config["level"]), config["objective"],
                sweep.EXPERIMENTS[config["objective"]], config["aggregator"],
                config["head"], int(config["seed"]),
            )
            if mode == "test":
                artifacts = {a.path for a in mlflow.list_artifacts(run_id, "checkpoints/best")}
                if "checkpoints/best/checkpoint.ckpt" not in artifacts:
                    raise ValueError(f"Test recovery checkpoint is missing for {run_id}.")
                resources.update(cpu=16, memory="48Gi")
                command = shlex.join(["uv", "run", "-m", "ml.resume_test", "--run-id", run_id])
            else:
                command = _training_command(mlflow, run_id, Path(tmp) / run_id)
            plan.append((name, run.info.experiment_id, metric, mode, job_name, resources, command))

    counts = Counter(item[3] for item in plan)
    print(f"Recovery plan: {counts['fit']} training retries, {counts['test']} test-only retries.")
    for name, _, _, mode, job_name, resources, _ in plan:
        print(f"  {mode}: {name} -> {job_name} {resources}")
    if not args.apply:
        print("Preview only. Add --apply to submit this reviewed selection.")
        return 0

    for name, experiment_id, metric, _, job_name, resources, command in plan:
        scored, active = _run_state(mlflow, experiment_id, name, metric)
        if scored or active:
            print(f"Skip {name}: a score or active attempt appeared after planning.")
            continue
        submit_job(
            job_name=job_name, username=sweep.USERNAME, image=sweep.IMAGE,
            cpu=resources["cpu"], memory=resources["memory"], gpu=resources["gpu"],
            public=False,
            script=[
                "git clone https://github.com/rationAI/mammaprint workdir", "cd workdir",
                f"git checkout {shlex.quote(args.git_ref)}",
                f"export MLFLOW_TRACKING_URI={shlex.quote(sweep.POD_MLFLOW_TRACKING_URI)}",
                "uv sync --frozen", command,
            ],
            storage=[storage.secure.DATA, storage.secure.PROJECTS],
        )
        # submit_job can swallow a creation failure, so confirm the actual Job.
        created = batch.read_namespaced_job(job_name, JOB_NAMESPACE)
        gpu_resources = {
            key
            for container in created.spec.template.spec.containers
            for key in (container.resources.limits or {})
            if key == "nvidia.com/gpu" or key.startswith("nvidia.com/mig-")
        }
        expected_gpu_resource = "nvidia.com/gpu" if resources["gpu"] == "A40" else f"nvidia.com/{resources['gpu']}"
        if gpu_resources != {expected_gpu_resource}:
            raise ValueError(f"Unexpected GPU request for {job_name}: {gpu_resources}")
        if resources["gpu"] == "A40":
            selectors = created.spec.template.spec.node_selector or {}
            if selectors.get("nvidia.com/gpu.product") != "NVIDIA-A40":
                raise ValueError(f"Unexpected A40 node selection for {job_name}: {selectors}")
        print(f"Confirmed recovery job: {created.metadata.name} [{resources['gpu']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
