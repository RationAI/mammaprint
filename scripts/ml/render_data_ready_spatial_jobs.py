"""Render validation-only L3 positional and L2 pyramid control Jobs locally."""

import argparse
import base64
import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path, PurePosixPath

from scripts.ml import render_training_batch_job as training
from scripts.ml.render_data_ready_mil_jobs import MIG10, MIG24, MIG_PROFILES
from scripts.ml.render_magnification_mask_screen_jobs import CONTEXT, NAMESPACE


L3_SOURCE = "212a1cf5ceb3f1e76d4f232103e6edbaf37172cc"
PYRAMID_SOURCE = "7f3e58d2134283a445f7ac3518d4638348c2ce0d"
PYRAMID_HEAD = Path("scripts/ml/l2_pyramid_head.py")
OUTPUT_ROOT = PurePosixPath("/mnt/projects/mammaprint/training-batches")
SPATIAL_EXPERIMENTS = {
    "mse": "ml/train_mil_embeddings_spatial_transformer_regression",
    "bce": "ml/train_mil_embeddings_spatial_transformer",
    "joint": "ml/train_mil_embeddings_spatial_transformer_joint",
}
SPATIAL_METRICS = {
    "mse": (
        "mae",
        "mse",
        "spearman",
        "thresholded_f1",
        "thresholded_precision",
        "thresholded_recall",
        "thresholded_specificity",
    ),
    "bce": (
        "binary_accuracy",
        "binary_auroc",
        "binary_f1",
        "binary_precision",
        "binary_recall",
        "binary_specificity",
    ),
    "joint": ("joint_auroc", "joint_f1", "joint_mse"),
}
PYRAMID_HEAD_OVERRIDE = "ml.head._target_=scripts.ml.l2_pyramid_head.L2PyramidHead"


def new_head_patch():
    patch = subprocess.run(
        ["git", "diff", "--no-index", "--binary", "--", "/dev/null", str(PYRAMID_HEAD)],
        cwd=training.ROOT,
        capture_output=True,
        check=False,
    )
    if patch.returncode != 1 or not patch.stdout:
        raise ValueError("Could not package the local L2 pyramid head")
    return patch.stdout


def make_job(
    name,
    source,
    experiment,
    overrides,
    *,
    cpu,
    memory,
    scratch_gib,
    gpu=MIG24,
    stage_level=None,
):
    training.dns_label(name)
    return training.render_job(
        argparse.Namespace(
            context=CONTEXT,
            namespace=NAMESPACE,
            job_name=name,
            batch_id=name,
            source_commit=source,
            overlay_base=None,
            overlay_embedding_loader=False,
            image="cerit.io/rationai/base:2.0.6",
            gpu=gpu,
            cpu=cpu,
            memory=memory,
            shm="8Gi",
            scratch_size=f"{scratch_gib}Gi",
            ephemeral_storage=f"{scratch_gib + 16}Gi",
            output_root=OUTPUT_ROOT,
            username="kissmi",
            experiment=experiment,
            seeds=[0, 1, 2],
            max_parallel=1,
            stage_embeddings=stage_level,
            threads_per_fit=4,
            active_deadline_seconds=None,
            override=["test_after_fit=false", *overrides],
        )
    )


def l3_jobs(loss, head, scratch_gib, gpu=MIG24):
    experiment = SPATIAL_EXPERIMENTS[loss]
    metrics = f"ml/metrics=[{','.join(SPATIAL_METRICS[loss])}]"
    return [
        make_job(
            f"mp-l3-transformer-{loss}-{head}-{arm}-20261207",
            L3_SOURCE,
            experiment,
            [
                "data/embedded=tissue_only/l3",
                f"ml/head={head}",
                f"ml.aggregator.pe_scale={scale}",
                metrics,
            ],
            cpu="16",
            memory="64Gi",
            scratch_gib=scratch_gib,
            gpu=gpu,
            stage_level=3,
        )
        for arm, scale in (("plain", 0.0), ("position", 0.1))
    ]


def pyramid_jobs(gpu=MIG24):
    patch = new_head_patch()
    overlay = base64.b64encode(gzip.compress(patch, mtime=0)).decode("ascii")
    if len(overlay) >= 96 * 1024:
        raise ValueError("The pyramid head overlay exceeds the worker argument limit")
    jobs = []
    for mask, scratch_gib in (("cm5", 242), ("ean5", 207)):
        job = make_job(
            f"mp-l2-same-pyramid-{mask}-20261207",
            PYRAMID_SOURCE,
            f"ml/multiscale/screen/{mask}_mean_regression",
            [PYRAMID_HEAD_OVERRIDE],
            cpu="8",
            memory="48Gi",
            scratch_gib=scratch_gib,
            gpu=gpu,
        )
        container = job["spec"]["template"]["spec"]["containers"][0]
        # The standard worker's fourth positional argument is its Git patch.
        container["args"][5] = overlay
        job["metadata"]["annotations"][training.ANNOTATION + "overlay-sha256"] = (
            hashlib.sha256(patch).hexdigest()
        )
        jobs.append(job)
    return jobs


L3_PROBE = """import json
import torch
from torch import nn
from ml.models.aggregators.spatial_transformer import SpatialTransformerMIL

torch.manual_seed(0)
torch.set_default_dtype(torch.float32)
free, total = torch.cuda.mem_get_info()
reserved_before = torch.cuda.memory_reserved()
pool = SpatialTransformerMIL(2560, 224, 1.94).cuda()
head = nn.Linear(2560, 1).cuda()
optimizer = torch.optim.Adam([*pool.parameters(), *head.parameters()])
train = torch.randn(10766, 2562, device="cuda")
for _ in range(2):
    optimizer.zero_grad(set_to_none=True)
    prediction = head(pool(train)[0])
    prediction.square().mean().backward()
    optimizer.step()
del train
optimizer.zero_grad(set_to_none=True)
pool.eval()
with torch.no_grad():
    head(pool(torch.randn(7617, 2562, device="cuda"))[0])
torch.cuda.synchronize()
peak = total - free - reserved_before + torch.cuda.max_memory_reserved()
print(json.dumps({"train_tiles": 10766, "val_tiles": 7617, "peak_bytes": peak,
                  "visible_bytes": total, "sufficient_headroom": peak <= 0.8 * total}),
      flush=True)
raise SystemExit(0 if peak <= 0.8 * total else 1)
"""


def l3_probe_job():
    name = "mp-l3-transformer-mig10-memory-probe-20261207"
    job = make_job(
        name,
        L3_SOURCE,
        SPATIAL_EXPERIMENTS["mse"],
        [],
        cpu="8",
        memory="24Gi",
        scratch_gib=24,
        gpu=MIG10,
    )
    container = job["spec"]["template"]["spec"]["containers"][0]
    container["args"][3] = json.dumps(
        {
            "version": 1,
            "batch_id": name,
            "max_parallel": 1,
            "runs": [
                {"id": "full-bag-memory", "argv": [".venv/bin/python", "-c", L3_PROBE]}
            ],
        }
    ).replace("$", "$$")
    job["spec"]["activeDeadlineSeconds"] = 1800
    return job


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    comparison = parser.add_subparsers(dest="comparison", required=True)
    l3 = comparison.add_parser("l3-position")
    l3.add_argument("--loss", choices=tuple(SPATIAL_EXPERIMENTS), default="mse")
    l3.add_argument("--head", choices=("linear", "mlp"), default="linear")
    l3.add_argument("--scratch-gib", type=training.positive_int, default=320)
    l3.add_argument("--gpu", choices=MIG_PROFILES, default=MIG24)
    l3.add_argument("--output-dir", type=Path, required=True)
    pyramid = comparison.add_parser("l2-pyramid")
    pyramid.add_argument("--gpu", choices=MIG_PROFILES, default=MIG24)
    pyramid.add_argument("--output-dir", type=Path, required=True)
    probe = comparison.add_parser("l3-mig10-probe")
    probe.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.comparison == "l3-position":
        jobs = l3_jobs(args.loss, args.head, args.scratch_gib, args.gpu)
    elif args.comparison == "l2-pyramid":
        jobs = pyramid_jobs(args.gpu)
    else:
        jobs = [l3_probe_job()]
    os.umask(0o077)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.output_dir / (job["metadata"]["name"] + ".json") for job in jobs]
    if any(path.exists() or path.is_symlink() for path in paths):
        parser.error("A manifest already exists. Choose a new output directory.")
    for path, job in zip(paths, jobs, strict=True):
        with path.open("x", encoding="utf-8") as output:
            json.dump(job, output, indent=2)
            output.write("\n")
        print(path)


if __name__ == "__main__":
    main()
