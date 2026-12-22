"""Render the MP-JUL-PILOT-MIL-SWEEP-1 Jobs offline. Never submits them.

The July pruning advice had BCE values only for mean pooling, at L4 and L5, and was
applied at L3. The rerun therefore trains mean pooling with a linear head at L3-L5 for
the three losses and seeds 0-2: nine training Jobs with three fits each, then one CPU
Job that scores the 27 checkpoints on validation.
"""

import argparse
import base64
import contextlib
import gzip
import hashlib
import io
import json
import subprocess
from pathlib import Path

from scripts.ml import render_h1_mil_validation_export_job as export
from scripts.ml import render_training_batch_job as renderer
from scripts.ml.render_data_ready_mil_jobs import CONTEXT, IMAGE, MIG10, NAMESPACE
from scripts.ml.run_mp_jul_pilot_mil_sweep_1_scores import (
    EXPERIMENT,
    LEVELS,
    OBJECTIVES,
    SEEDS,
    batch_id,
)


ROOT = renderer.ROOT
EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
WORKER = "run_mp_jul_pilot_mil_sweep_1_scores"
SOURCE = "af4e1c6923ae1b028680527abbb63ceb4276b079"
SCORE_NAME = f"mammaprint-{EXPERIMENT.lower()}-score"
SCORE_OUTPUT = f"/mnt/projects/mammaprint/{EXPERIMENT.lower()}-scores"
EXPERIMENTS = {
    "bce": "ml/train_mil_embeddings",
    "joint": "ml/train_mil_embeddings_joint",
    "regression": "ml/train_mil_embeddings_regression",
}
OVERRIDES = (
    "test_after_fit=false",
    "~datamodule.test",
    # Mean pooling has no parameters, so each bag is read and averaged only once.
    "datamodule.cache_bag_means=true",
)
SIGN_AUROC = "+ml.metrics.sign_auroc._target_=ml.metrics.regression.IndexSignAUROC"


def training_job(level, objective):
    name = batch_id(level, objective)
    overrides = [f"data/embedded=tissue_only/l{level}", *OVERRIDES]
    if objective == "regression":
        overrides.append(SIGN_AUROC)
    argv = [
        *("--context", CONTEXT, "--namespace", NAMESPACE),
        *("--job-name", f"mammaprint-{name}", "--batch-id", name),
        *("--source-commit", SOURCE, "--image", IMAGE, "--gpu", MIG10),
        *("--cpu", "8", "--memory", "48Gi", "--shm", "8Gi"),
        *("--output-root", "/mnt/projects/mammaprint/training-batches"),
        *("--experiment", EXPERIMENTS[objective]),
        *("--seeds", *map(str, SEEDS), "--max-parallel", "3"),
        *("--threads-per-fit", "2", "--stage-embeddings", str(level)),
        *(part for value in overrides for part in ("--override", value)),
    ]
    rendered = io.StringIO()
    with contextlib.redirect_stdout(rendered):
        renderer.main(argv)
    job = json.loads(rendered.getvalue())
    for volume in job["spec"]["template"]["spec"]["volumes"]:
        if volume["name"] == "scratch":
            volume["emptyDir"] = {}
    return job


def training_jobs():
    return {
        "apiVersion": "v1",
        "kind": "List",
        "items": [training_job(level, name) for level in LEVELS for name in OBJECTIVES],
    }


def score_job():
    """Reuse the pod of the earlier validation replay with this experiment's worker."""
    args = argparse.Namespace(
        job_name=SCORE_NAME,
        namespace=NAMESPACE,
        output=SCORE_OUTPUT,
        source_commit=SOURCE,
        cpu=8,
        memory="32Gi",
        deadline_hours=1,
    )
    source = (ROOT / f"scripts/ml/{WORKER}.py").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    payload = base64.b64encode(gzip.compress(source, mtime=0)).decode("ascii")
    job = export.job(args)
    del job["spec"]["activeDeadlineSeconds"]
    job["metadata"]["annotations"]["mammaprint/worker-sha256"] = digest
    container = job["spec"]["template"]["spec"]["containers"][0]
    container["command"][2] = export._script(args, payload, digest).replace(
        Path(export.WORKER).stem, WORKER
    )
    return job


def require_published(commit):
    branches = subprocess.check_output(
        ["git", "branch", "-r", "--contains", commit], cwd=ROOT, text=True
    )
    if not branches.strip():
        raise ValueError(f"{commit} is not on any remote branch")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EVIDENCE)
    args = parser.parse_args(argv)
    require_published(SOURCE)
    for stage, manifest in (("training", training_jobs()), ("score", score_job())):
        path = args.output_dir / f"{EXPERIMENT.lower()}-{stage}.job.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
