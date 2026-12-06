"""Submit a K8s job that re-runs the failed test-set inference for one run and appends
the results to that same MLflow run (see ``ml/resume_test.py`` for the mechanism).

Use this when a training run finished ``fit`` (its best checkpoint is in MLflow) but
the post-fit ``test`` step died — typically a transient slide-download failure. This
does NOT retrain: it downloads the logged checkpoint and re-runs only ``test``, writing
``test/*`` metrics back into the original run via its ``run_id``.

The job runs in the same pod shape as training (data mounts + GPU) so the test set's
slides are reachable.

Usage:
    uv run python scripts/ml/submit_resume_test.py --run-name <original-job/run-name>
    uv run python scripts/ml/submit_resume_test.py --run-id <mlflow-run-id>
    uv run python scripts/ml/submit_resume_test.py --run-name <name> --branch feat/tiling-values
"""

import argparse

from kube_jobs import storage, submit_job


USER = "kissmi"
MLFLOW_URI = "http://mlflow-s3.rationai-mlflow"
DEFAULT_BRANCH = "feat/tiling-values"  # matches the training sweeps' checkout
IMAGE = "cerit.io/rationai/base:2.0.6"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-id", help="MLflow run id to resume test for.")
    src.add_argument("--run-name", help="MLflow run name (== original job name).")
    parser.add_argument("--experiment", default="MammaPrint",
                        help="Experiment to search when using --run-name.")
    parser.add_argument("--branch", default=DEFAULT_BRANCH,
                        help=f"Git branch to check out (default {DEFAULT_BRANCH}).")
    parser.add_argument("--gpu", default="A40", help="GPU type (default A40).")
    args = parser.parse_args()

    # A distinct job name so it doesn't collide with the original job.
    ident = args.run_id or args.run_name
    job_name = f"mammaprint-resume-test-{ident}"[:63].rstrip("-")

    resume_flag = f"--run-id {args.run_id}" if args.run_id else f"--run-name {args.run_name}"

    submit_job(
        job_name=job_name,
        username=USER,
        image=IMAGE,
        cpu=16,
        memory="48Gi",
        gpu=args.gpu,
        public=False,
        script=[
            "git clone https://github.com/rationAI/mammaprint workdir",
            "cd workdir",
            f"git checkout {args.branch}",
            f"export MLFLOW_TRACKING_URI={MLFLOW_URI}",
            "uv sync --frozen",
            f"uv run -m ml.resume_test {resume_flag} --experiment {args.experiment}",
        ],
        storage=[storage.secure.DATA, storage.secure.PROJECTS],
    )
    print(f"Submitted resume-test job: {job_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
