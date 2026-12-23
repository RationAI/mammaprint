"""Render the LayerNorm-mean Jobs of MP-H1-L1-MIL-1 and MP-L1-ENCODER-MASK-MIL-1.

Each Job trains seeds 0-2 of the missing control at the commit of the original arms,
with the original Hydra overrides. The only source change is a patch that adds
``LayerNormMeanPool`` and its config, so the finished attention and mean runs remain
the other two arms. This renders offline and submits nothing.
"""

import argparse
import base64
import contextlib
import difflib
import gzip
import hashlib
import io
import json
from pathlib import Path
from typing import Any

from scripts.ml import render_training_batch_job as renderer
from scripts.ml.render_data_ready_mil_jobs import (
    CONTEXT,
    IMAGE,
    MIG10,
    MIG20,
    NAMESPACE,
    SOURCE,
    VALIDATION_ONLY,
)


ROOT = renderer.ROOT
EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
CONTROL_FILES = (
    "ml/models/aggregators/mean_layernorm.py",
    "configs/ml/aggregator/mean_layernorm.yaml",
)
OVERLAY_ARGUMENT = 5
H1_SOURCE = "e7b1827ce5c8b2e52173baacdd161ba0c72ad6ba"
H1_SPLITS = (
    "mlflow-artifacts:/3/859fac2062e84837b3c2cbe66d4c165a/artifacts/"
    "l1_cancer_mask_5_h_optimus_1_embed"
)
POOLING = "ml/aggregator=mean"
METRICS = (
    "+ml.metrics.spearman._target_=ml.metrics.regression.IndexSpearman",
    "+ml.metrics.sign_auroc._target_=ml.metrics.regression.IndexSignAUROC",
)


def encoder_job(card: str, width: int) -> dict[str, Any]:
    return {
        "source": SOURCE,
        "gpu": MIG20,
        "cpu": "16",
        "memory": "96Gi",
        "stage": True,
        "overrides": (
            f"data/embedded={card}/l1",
            *VALIDATION_ONLY,
            f"feature_dim={width}",
            POOLING,
            *METRICS,
        ),
    }


# Overrides are those logged by the original mean-pooling runs in MLflow.
JOBS: dict[str, dict[str, Any]] = {
    # The first version asked for a mig-2g.24gb slice and 16 CPU and was never scheduled.
    # The two finished Jobs below peaked at 1.1 GB of GPU memory and 3.2 cores.
    "mp-h1-l1-mil-1-layernorm-mean-r2": {
        "source": H1_SOURCE,
        "gpu": MIG10,
        "cpu": "8",
        "memory": "64Gi",
        # This commit has no embedding stager. The original fits also downloaded
        # their own bags.
        "stage": False,
        "overrides": (
            "data/embedded=cancer_mask_5/l1",
            "dataset.levels.1.name=l1_cancer_mask_5_h_optimus_1_embed",
            'dataset.levels.1.uris.all="mlflow-artifacts:/3/82ac4250c48a47dd936bafc836f30bb4/artifacts/embeddings"',
            *(
                f'dataset.levels.1.uris.{split}="{H1_SPLITS}_{split}"'
                for split in ("train", "val", "test")
            ),
            POOLING,
            "feature_dim=1536",
            "test_after_fit=false",
            *METRICS,
        ),
    },
    "mp-l1-encoder-mask-mil-1-v2-layernorm-mean": encoder_job("cancer_mask_5", 2560),
    "mp-l1-encoder-mask-mil-1-h0-layernorm-mean": encoder_job(
        "cancer_mask_5_h_optimus_0", 1536
    ),
}


def control_patch() -> bytes:
    """Diff that adds the two control files, neither of which the sources contain."""
    return "".join(
        line
        for path in CONTROL_FILES
        for line in difflib.unified_diff(
            [],
            (ROOT / path).read_text(encoding="utf-8").splitlines(keepends=True),
            "/dev/null",
            f"b/{path}",
        )
    ).encode()


def render(name: str) -> dict[str, Any]:
    spec = JOBS[name]
    patch = control_patch()
    digest = hashlib.sha256(patch).hexdigest()
    overrides = (
        *(
            "ml/aggregator=mean_layernorm" if value == POOLING else value
            for value in spec["overrides"]
        ),
        f"+logger.tags.training_patch_sha256={digest}",
    )
    argv = [
        *("--context", CONTEXT, "--namespace", NAMESPACE),
        *("--job-name", f"mammaprint-{name}", "--batch-id", name),
        *("--source-commit", spec["source"], "--image", IMAGE),
        *("--gpu", spec["gpu"], "--cpu", spec["cpu"]),
        *("--memory", spec["memory"], "--shm", "8Gi"),
        *("--output-root", "/mnt/projects/mammaprint/training-batches"),
        *("--experiment", "ml/train_mil_embeddings_regression"),
        *("--seeds", "0", "1", "2", "--max-parallel", "3", "--threads-per-fit", "2"),
        *(("--stage-embeddings", "1") if spec["stage"] else ()),
        *(part for value in overrides for part in ("--override", value)),
    ]
    rendered = io.StringIO()
    with contextlib.redirect_stdout(rendered):
        renderer.main(argv)
    if "<run_id>" in rendered.getvalue():
        raise ValueError(f"{name} uses an unpublished embedding split")
    job = json.loads(rendered.getvalue())

    job["metadata"]["annotations"][renderer.ANNOTATION + "control-patch-sha256"] = (
        digest
    )
    pod = job["spec"]["template"]["spec"]
    container = pod["containers"][0]
    if container["args"][OVERLAY_ARGUMENT]:
        raise ValueError("The training renderer already filled the patch argument")
    container["args"][OVERLAY_ARGUMENT] = base64.b64encode(
        gzip.compress(patch, mtime=0)
    ).decode("ascii")
    for volume in pod["volumes"]:
        if volume["name"] == "scratch":
            volume["emptyDir"] = {}
    return job


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EVIDENCE)
    args = parser.parse_args(argv)
    for name in JOBS:
        path = args.output_dir / f"{name}.job.json"
        path.write_text(json.dumps(render(name), indent=2) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
