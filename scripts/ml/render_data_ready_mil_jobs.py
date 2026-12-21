"""Prepare the missing L2 augmentation and L1 encoder MIL job manifests offline."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONTEXT = "kubas-cluster"
NAMESPACE = "rationai-jobs-ns"
SOURCE = "212a1cf5ceb3f1e76d4f232103e6edbaf37172cc"
IMAGE = "cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef"
OUTPUT = "/mnt/projects/mammaprint/training-batches/data-ready-20261207"
MIG10 = "mig-1g.10gb"
MIG20 = "mig-2g.20gb"
MIG24 = "mig-2g.24gb"
MIG_PROFILES = (MIG10, MIG20, MIG24)
SEEDS = ("0", "1", "2")
VALIDATION_ONLY = (
    "test_after_fit=false",
    "~datamodule.test",
    "++datamodule.train.validate_index_split=true",
    "++datamodule.val.validate_index_split=true",
)


def training_jobs(l1_gpu: str = MIG24, l2_gpu: str = MIG20) -> dict[str, list[str]]:
    jobs = {}

    def add(
        name: str, experiment: str, card: str, overrides: tuple[str, ...], *, level: int
    ) -> None:
        jobs[name] = [
            sys.executable,
            "-m",
            "scripts.ml.render_training_batch_job",
            "--context",
            CONTEXT,
            "--namespace",
            NAMESPACE,
            "--job-name",
            name,
            "--batch-id",
            name,
            "--source-commit",
            SOURCE,
            "--image",
            IMAGE,
            "--gpu",
            l2_gpu if level == 2 else l1_gpu,
            "--cpu",
            "16",
            "--memory",
            "80Gi" if level == 2 else "96Gi",
            "--shm",
            "8Gi",
            "--scratch-size",
            "176Gi" if level == 2 else "96Gi",
            "--ephemeral-storage",
            "192Gi" if level == 2 else "112Gi",
            "--output-root",
            OUTPUT,
            "--experiment",
            f"ml/{experiment}",
            "--seeds",
            *SEEDS,
            "--max-parallel",
            "2" if level == 2 or l1_gpu == MIG10 else "3",
            "--stage-embeddings",
            str(level),
            "--threads-per-fit",
            "2",
            "--active-deadline-seconds",
            "172800",
        ]
        for value in (f"data/embedded={card}", *VALIDATION_ONLY, *overrides):
            jobs[name].extend(("--override", value))

    for arm, card_suffix in (
        ("clean", ""),
        ("stain", "_stain"),
        ("rotation", "_rotation"),
        ("stain-rotation", "_stain_rotation"),
    ):
        add(
            f"mp-l2-cm5-mil-aug-{arm}-20261207",
            "train_mil_embeddings_l2_augmentation",
            f"cancer_mask_5/l2{card_suffix}",
            (
                "datamodule.num_workers=0",
                "+logger.tags.augmentation_encoder_parity=sample_only",
            ),
            level=2,
        )

    for encoder, suffix, width in (
        ("v2", "", 2560),
        ("h0", "_h_optimus_0", 1536),
        ("h1", "_h_optimus_1", 1536),
    ):
        for mask, family in (("cm5", "cancer_mask_5"), ("tissue", "tissue_only")):
            for pool in ("mean", "attention"):
                if encoder == "h1" and (mask, pool) != ("tissue", "mean"):
                    continue
                add(
                    f"mp-l1-{encoder}-{mask}-{pool}-20261207",
                    "train_mil_embeddings_regression",
                    f"{family}{suffix}/l1",
                    (
                        f"feature_dim={width}",
                        f"ml/aggregator={pool}",
                        "+ml.metrics.spearman._target_=ml.metrics.regression.IndexSpearman",
                        "+ml.metrics.sign_auroc._target_=ml.metrics.regression.IndexSignAUROC",
                    ),
                    level=1,
                )
    return jobs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l1-gpu", choices=MIG_PROFILES, default=MIG24)
    parser.add_argument("--l2-gpu", choices=MIG_PROFILES, default=MIG20)
    parser.add_argument(
        "--group", choices=("l1", "l2", "all"), default="all", help="Jobs to include."
    )
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--plan-only", action="store_true", help="Print renderer argv.")
    output.add_argument("--output-dir", type=Path, help="Write offline Job JSON files.")
    args = parser.parse_args(argv)
    jobs = {
        name: command
        for name, command in training_jobs(args.l1_gpu, args.l2_gpu).items()
        if args.group == "all" or name.startswith(f"mp-{args.group}-")
    }
    if args.plan_only:
        print(json.dumps(jobs, indent=2))
        return
    try:
        payloads = {
            name: json.loads(subprocess.check_output(command, cwd=ROOT, text=True))
            for name, command in jobs.items()
        }
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, payload in payloads.items():
            path = args.output_dir / f"{name}.json"
            with path.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2)
                stream.write("\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Could not render MIL job manifests: {error}\n")


if __name__ == "__main__":
    main()
