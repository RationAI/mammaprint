"""Force-retry a single training job by name — delete it and re-run it, whatever its status.

Unlike ``retry_failed_jobs.py`` (which loops and picks the *last failed* job), this
targets **one job you name** and retries it regardless of whether it's ACTIVE,
SUCCEEDED, FAILED or already gone. Use it to re-kick a run you want redone.

What it does:

  1. looks up the Job ``<name>`` (label ``created_by=<USER>``),
  2. copies its spec into a fresh Job under a bumped name (``-<n>`` -> ``-<n+1>``,
     else ``-2`` appended) so image / resources / command are preserved exactly,
  3. deletes the old Job (its name is a unique key; a re-create with the same name
     would 409 — and if it was still running, this stops it),
  4. optionally deletes the job's MLflow run(s) so the retry starts clean.

MLflow linkage: the sweep scripts set ``metadata.run_name={job_name}``, so the
MLflow run's *run name* equals the Kubernetes job name. Pass ``--mlflow-uri`` to
delete every run whose run-name matches the job name (both the old name and the
bumped retry name, to be safe) in the given experiment.

The MLflow URI comes from --mlflow-uri or, if omitted, the MLFLOW_TRACKING_URI env
var; with neither set, the K8s job is retried but no MLflow runs are touched.

Usage:
    uv run python scripts/ml/retry_job.py <job-name>
    uv run python scripts/ml/retry_job.py <job-name> --mlflow-uri http://mlflow-s3.rationai-mlflow
    MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow uv run python scripts/ml/retry_job.py <job-name>
    uv run python scripts/ml/retry_job.py <job-name> --mlflow-uri <uri> --experiment MammaPrint
    uv run python scripts/ml/retry_job.py <job-name> --gpu H100
    uv run python scripts/ml/retry_job.py <job-name> --gpu A40
    uv run python scripts/ml/retry_job.py <job-name> --dry-run       # show the plan, change nothing
    uv run python scripts/ml/retry_job.py <job-name> --no-bump       # reuse the same name

Reads/writes only jobs labelled with your username. Requires a working kubectl
context (the same one kube_jobs submits to).
"""

import argparse
import copy
import os
import re
import sys

from kube_jobs.constants import CLUSTER, JOB_NAMESPACE
from kubernetes import client
from kubernetes.config import load_kube_config


USER = "kissmi"  # created_by label — the jobs this script is allowed to touch
DEFAULT_EXPERIMENT = "MammaPrint"  # metadata.experiment_name in configs/base.yaml
GPU_NODE_SELECTORS = {
    "A40": {"nvidia.com/gpu.product": "NVIDIA-A40"},
    "H100": {"nvidia.com/gpu.product": "NVIDIA-H100-NVL"},
}


def _batch_api() -> client.BatchV1Api:
    load_kube_config(context=CLUSTER)
    return client.BatchV1Api()


def _is_active(job: client.V1Job) -> bool:
    return bool(job.status and job.status.active)


def _is_succeeded(job: client.V1Job) -> bool:
    return bool(job.status and job.status.succeeded)


def _is_failed(job: client.V1Job) -> bool:
    return bool(job.status and job.status.failed)


def _status_str(job: client.V1Job) -> str:
    if _is_active(job):
        return "ACTIVE"
    if _is_succeeded(job):
        return "SUCCEEDED"
    if _is_failed(job):
        return "FAILED"
    return "UNKNOWN"


def get_job(batch: client.BatchV1Api, name: str) -> client.V1Job | None:
    """Fetch one of this user's jobs by name, or None if it's gone."""
    try:
        job = batch.read_namespaced_job(name=name, namespace=JOB_NAMESPACE)
    except client.ApiException as e:
        if e.status == 404:
            return None
        raise
    labels = (job.metadata.labels or {}) if job.metadata else {}
    if labels.get("created_by") != USER:
        raise SystemExit(
            f"Refusing to touch {name!r}: created_by={labels.get('created_by')!r}, "
            f"not {USER!r}."
        )
    return job


def _bump_name(name: str) -> str:
    """`...-bce-1` -> `...-bce-2`; a name without a trailing `-<n>` gets `-2`."""
    m = re.match(r"^(.*)-(\d+)$", name)
    if m:
        return f"{m.group(1)}-{int(m.group(2)) + 1}"
    return f"{name}-2"


def _retry_manifest(
    job: client.V1Job, new_name: str, gpu: str | None = None
) -> client.V1Job:
    """Copy a Job's spec into a fresh Job named `new_name`, stripping runtime fields.

    Kubernetes injects immutable fields into a running Job's pod template (the
    `controller-uid`/`job-name` selector labels and `batch.kubernetes.io/*`). Those
    must be removed or the create is rejected — we rebuild a clean metadata/spec and
    carry over only what we set at submit time.
    """
    src = job.spec
    tmpl = copy.deepcopy(src.template)

    # Drop the auto-injected selector labels; keep our own app/created_by labels.
    labels = dict(tmpl.metadata.labels or {}) if tmpl.metadata else {}
    for k in list(labels):
        if k.startswith("batch.kubernetes.io/") or k in {"controller-uid", "job-name"}:
            del labels[k]
    labels["app"] = new_name
    tmpl.metadata = client.V1ObjectMeta(labels=labels)

    # Rename the container so its name matches the new job (cosmetic, matches submit).
    for c in tmpl.spec.containers:
        c.name = new_name

    if gpu in GPU_NODE_SELECTORS:
        for container in tmpl.spec.containers:
            resources = container.resources or client.V1ResourceRequirements()
            limits = dict(resources.limits or {})
            requests = dict(resources.requests or {})
            for resource_name in list(limits):
                if resource_name == "nvidia.com/gpu" or resource_name.startswith(
                    "nvidia.com/mig-"
                ):
                    del limits[resource_name]
            for resource_name in list(requests):
                if resource_name == "nvidia.com/gpu" or resource_name.startswith(
                    "nvidia.com/mig-"
                ):
                    del requests[resource_name]
            limits["nvidia.com/gpu"] = "1"
            resources.limits = limits
            resources.requests = requests
            container.resources = resources

        node_selector = dict(tmpl.spec.node_selector or {})
        node_selector.update(GPU_NODE_SELECTORS[gpu])
        tmpl.spec.node_selector = node_selector

    new_spec = client.V1JobSpec(
        backoff_limit=src.backoff_limit,
        ttl_seconds_after_finished=src.ttl_seconds_after_finished,
        template=tmpl,
    )
    return client.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=client.V1ObjectMeta(name=new_name, labels={"created_by": USER}),
        spec=new_spec,
    )


def delete_mlflow_runs(
    mlflow_uri: str, experiment: str, run_names: list[str], dry_run: bool
) -> None:
    """Delete every MLflow run whose run-name is in `run_names`, in `experiment`.

    The sweep scripts pass ``metadata.run_name={job_name}``, so a run's name equals
    its Kubernetes job name. We match on that and delete the runs so the retry starts
    from a clean slate. `mlflow.delete_run` is a soft-delete (moves to trash) — the
    server's own GC hard-removes it later, which we never do here (that's prohibited).
    """
    from mlflow import MlflowClient
    from mlflow.entities import ViewType

    mlflow_client = MlflowClient(tracking_uri=mlflow_uri)

    exp = mlflow_client.get_experiment_by_name(experiment)
    if exp is None:
        print(f"  MLflow experiment {experiment!r} not found; nothing to delete.")
        return

    # MLflow's search filter only supports `IN (...)` for run_id, not run_name, and
    # has no OR — so we search one name at a time and merge (dedup by run_id).
    runs = {}
    for name in run_names:
        # Escape single quotes to keep the filter string well-formed.
        safe = name.replace("'", "\\'")
        for r in mlflow_client.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string=f"attributes.run_name = '{safe}'",
            run_view_type=ViewType.ACTIVE_ONLY,  # already-trashed runs left alone
        ):
            runs[r.info.run_id] = r

    if not runs:
        print(f"  No active MLflow runs named {run_names} in {experiment!r}.")
        return

    for r in runs.values():
        rid = r.info.run_id
        rname = r.info.run_name
        if dry_run:
            print(f"  [dry-run] would delete MLflow run {rname} ({rid}).")
            continue
        mlflow_client.delete_run(rid)
        print(f"  Deleted MLflow run {rname} ({rid}).")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("job_name", help="Exact name of the job to retry.")
    parser.add_argument(
        "--mlflow-uri",
        default=os.getenv("MLFLOW_TRACKING_URI"),
        help="MLflow tracking URI; if set (flag or MLFLOW_TRACKING_URI env), delete the "
        "job's MLflow run(s) too. No MLflow cleanup happens when neither is provided.",
    )
    parser.add_argument(
        "--experiment",
        default=DEFAULT_EXPERIMENT,
        help=f"MLflow experiment to search for the run (default {DEFAULT_EXPERIMENT}).",
    )
    parser.add_argument(
        "--no-bump",
        action="store_true",
        help="Re-create under the SAME name instead of bumping the -<n> suffix.",
    )
    parser.add_argument(
        "--gpu",
        choices=tuple(GPU_NODE_SELECTORS),
        help="Override the copied job's GPU request.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the plan (job + MLflow) without changing anything.",
    )
    args = parser.parse_args()

    batch = _batch_api()
    old = args.job_name
    job = get_job(batch, old)

    if job is None:
        print(
            f"Job {old!r} not found (already gone via TTL, or never existed).\n"
            f"Nothing to copy a spec from — cannot retry a job that no longer exists."
        )
        # We can still clean up MLflow for a vanished job if asked.
        if args.mlflow_uri:
            print(f"\nCleaning MLflow runs for {old!r} anyway:")
            delete_mlflow_runs(args.mlflow_uri, args.experiment, [old], args.dry_run)
        return 1

    new = old if args.no_bump else _bump_name(old)
    print(f"Job {old!r} is {_status_str(job)}  ->  retry as {new!r}")

    manifest = _retry_manifest(job, new, gpu=args.gpu)
    if args.gpu:
        print(f"GPU override: {args.gpu}")

    # Names to purge from MLflow: the old run and (if bumped) the new one too, so a
    # previous failed attempt at `new` doesn't collide with this fresh submit.
    mlflow_names = [old] if new == old else [old, new]

    if args.dry_run:
        print("[dry-run] would delete the old job and create the retry; no changes made.")
        if args.mlflow_uri:
            print(f"[dry-run] MLflow ({args.experiment} @ {args.mlflow_uri}):")
            delete_mlflow_runs(args.mlflow_uri, args.experiment, mlflow_names, dry_run=True)
        return 0

    # 1) Delete the old Job (frees the name; stops it if still running).
    try:
        batch.delete_namespaced_job(
            name=old, namespace=JOB_NAMESPACE, propagation_policy="Background"
        )
        print(f"Deleted old job {old}.")
    except client.ApiException as e:
        if e.status == 404:
            print(f"Old job {old} already gone (TTL); nothing to delete.")
        else:
            raise

    # 2) Delete MLflow run(s) so the retry logs fresh.
    if args.mlflow_uri:
        print(f"MLflow ({args.experiment} @ {args.mlflow_uri}):")
        delete_mlflow_runs(args.mlflow_uri, args.experiment, mlflow_names, dry_run=False)

    # 3) Re-create the job.
    try:
        resp = batch.create_namespaced_job(body=manifest, namespace=JOB_NAMESPACE)
        print(f"Retry submitted: {resp.metadata.name} 🚀")
    except client.ApiException as e:
        print(f"Retry creation failed: {e.reason} ({e.status})", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
