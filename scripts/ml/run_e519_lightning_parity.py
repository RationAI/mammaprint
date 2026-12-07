"""Run the E519 CPU parity pair through the production Hydra entry point."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml
from hydra.utils import instantiate
from lightning.pytorch import Callback

from scripts.ml.benchmark_l2_cached_means import (
    ATOL,
    COUNTS,
    FEATURES,
    MAX_INPUT_BYTES,
    SELECTION_SEED,
    remote_bag,
    source_size,
    stage_bag,
    verify_pin,
    verify_view_coordinates,
)


ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
BAGS_SHA256 = "2b0613334c084c377585a4c3b24fee31dc12c1df60a854528dbe2f3a5ac108bb"
STAGED_BYTES = 18_442_700_325
CACHE_COMMIT = "95df11e64bb3de878544b41194b5b40d9e9c2c80"
VIEWS = (("train", "clean"), ("train", "augmented"), ("val", "clean"))
EPOCHS = 2
SEED = 0
SANITY_STEPS = 2
EXPECTED_AUGMENTED = [44, 52]
VALIDATION_METRICS = {
    "valid/loss",
    "valid/mae",
    "valid/mse",
    "valid/spearman",
    "valid/sign_auroc",
    "valid/thresholded_f1",
    "valid/thresholded_precision",
    "valid/thresholded_recall",
    "valid/thresholded_specificity",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def synthetic_target(rank, count):
    """Interleave signs of the centered grid (2*k + 1 - count) / count."""
    return (-1) ** (rank % 2) * (2 * (rank // 2) + 1) / count


def scheduler_state(state):
    result = state.copy()
    require(result.pop("mode_worse") == math.inf, "Unexpected scheduler sentinel")
    if result["last_epoch"] == 0:
        require(result["best"] == math.inf, "Unexpected initial scheduler best")
        result["best"] = "+inf"
    return result


def early_stopping_state(state):
    return {**state, "best_score": state["best_score"].item()}


def verify_monitors(losses, reported_scheduler, reported_early_stopping, ml_config):
    optimizer = instantiate(ml_config["optimizer"])(
        [torch.zeros((), requires_grad=True)]
    )
    scheduler = instantiate(ml_config["lr_scheduler"]["scheduler"])(optimizer)
    for loss in losses:
        scheduler.step(loss)
    require(
        max_delta(scheduler_state(scheduler.state_dict()), reported_scheduler) == 0.0,
        "Plateau scheduler state differs from replay of the monitored losses",
    )
    best_epoch = min(range(len(losses)), key=losses.__getitem__)
    require(
        reported_early_stopping["best_score"] == losses[best_epoch]
        and reported_early_stopping["wait_count"] == len(losses) - 1 - best_epoch
        and reported_early_stopping["stopped_epoch"] == 0,
        "Early stopping did not observe minimum validation loss",
    )
    return best_epoch


def select_slides(roster):
    verify_pin(roster, ROSTER_SHA256)
    pools = {split: [] for split in COUNTS}
    with roster.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            split, slide = row["split"], row["slide_id"]
            if split in pools:
                require(
                    slide and slide == Path(slide).name, "Invalid roster slide stem"
                )
                pools[split].append(slide)
    union = pools["train"] + pools["val"]
    require(len(set(union)) == len(union), "Duplicate development roster identity")
    require(
        [len(rows) for rows in pools.values()] == [1428, 304], "Roster counts changed"
    )
    return {
        split: sorted(
            rows,
            key=lambda slide: (
                hashlib.sha256(SELECTION_SEED + slide.encode()).digest(),
                slide,
            ),
        )[: COUNTS[split]]
        for split, rows in pools.items()
    }


def fixture_sources(root, selected):
    """Produce generated bags with distinct views and matching ordered coordinates."""
    rng = np.random.default_rng(519)
    for split, view in VIEWS:
        directory = root / f"{split}-{view}"
        directory.mkdir(parents=True)
        for index, slide in enumerate(selected[split]):
            count = 2 + index % 3
            features = rng.normal(0, 0.1, (count, FEATURES)).astype(np.float32)
            pd.DataFrame(
                {
                    "x": np.arange(count),
                    "y": np.full(count, index),
                    "embedding": list(features),
                }
            ).to_parquet(directory / f"{slide}.parquet", index=False)


def stage(selected, source_for, root, *, fixture):
    started = perf_counter()
    directories = {(split, view): root / f"{split}-{view}" for split, view in VIEWS}
    for path in directories.values():
        path.mkdir()
    paths = {}
    objects = []
    mapping = root / "synthetic-index.csv"
    with mapping.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path", "split", "mammaprint_index"))
        for split, slides in selected.items():
            for rank, slide in enumerate(slides):
                alias = f"{split}-{rank:03d}"
                target = synthetic_target(rank, len(slides))
                writer.writerow((f"{alias}.parquet", split, target))
                for view in ("clean", "augmented") if split == "train" else ("clean",):
                    path = directories[split, view] / f"{alias}.parquet"
                    paths[slide, view] = path
                    objects.append((source_for(split, view, slide), path))
    with ThreadPoolExecutor(max_workers=4) as executor:
        sizes = list(executor.map(source_size, (source for source, _ in objects)))
        size = sum(sizes)
        require(
            size <= min(MAX_INPUT_BYTES, shutil.disk_usage(root).free),
            "Input size exceeds scratch",
        )
        require(fixture or size == STAGED_BYTES, "E517 input byte count changed")
        hashes = executor.map(
            stage_bag, (row[0] for row in objects), (row[1] for row in objects), sizes
        )
        digest = hashlib.sha256("".join(hashes).encode()).hexdigest()
    require(fixture or digest == BAGS_SHA256, "E517 ordered bag digest changed")
    verify_view_coordinates(selected, paths)
    for path in paths.values():
        with pq.ParquetFile(path) as parquet:
            require(parquet.metadata.num_rows > 0, "Empty staged bag")
            require(
                "embedding" in parquet.schema_arrow.names,
                "Missing staged embedding column",
            )
    return (
        directories,
        mapping,
        {
            "bags": len(objects),
            "bytes": size,
            "ordered_bag_hashes_sha256": digest,
            "staging_and_verification_seconds": perf_counter() - started,
        },
    )


class E519Trace(Callback):
    """Observe the unmodified model, loss, sampling, and Lightning callbacks."""

    def __init__(self, trace_path, cached):
        self.trace_path = Path(trace_path)
        self.cached = cached
        self.rows = {"train": [], "val": [], "sanity": []}
        self.epochs = []
        self.start = {}
        self.seconds = {"train": [], "val": [], "sanity": []}
        self.cache_seconds = {}
        self.reads = {"train": 0, "val": 0}
        self.views = {}
        self.loss_call = None

    def on_fit_start(self, trainer, module):
        data = trainer.datamodule
        require(
            data.num_workers == 0 and data.batch_size == data.eval_batch_size == 1,
            "Unexpected loader configuration",
        )
        require(
            data.cache_bag_means == self.cached and "test" not in data._dataset_cfgs,
            "Unexpected cache or test configuration",
        )
        require(
            module.device.type == "cpu" and trainer.precision == "32-true",
            "Expected CPU float32",
        )
        require(
            trainer.lr_scheduler_configs[0].monitor
            == trainer.early_stopping_callback.monitor
            == trainer.checkpoint_callback.monitor
            == "valid/loss",
            "Unexpected callback monitor",
        )
        for split, count in COUNTS.items():
            dataset = data._datasets[split]
            require(
                len(dataset) == count and dataset.train_tile_cap is None,
                "Unexpected dataset scope",
            )
            self.observe_dataset(split, dataset)
        module.loss.register_forward_hook(self.observe_loss)

    def observe_dataset(self, split, dataset):
        choose = dataset._choose_embedding_directory
        read = dataset._read_frame
        build = dataset.prepare_mean_cache

        def choose_view():
            directory = choose()
            self.views[split] = (
                "augmented"
                if directory == dataset.augmented_embeddings_dir
                else "clean"
            )
            return directory

        def read_frame(path):
            self.reads[split] += 1
            return read(path)

        def prepare_cache():
            started = perf_counter()
            build()
            if split not in self.cache_seconds:
                self.cache_seconds[split] = perf_counter() - started
                _, means = dataset._mean_cache
                count = COUNTS[split] * (2 if split == "train" else 1)
                require(
                    means.shape == (count, FEATURES) and means.dtype == torch.float32,
                    "Unexpected cache shape or dtype",
                )
                require(
                    torch.isfinite(means).all().item(), "Nonfinite cached embeddings"
                )

        dataset._choose_embedding_directory = choose_view
        dataset._read_frame = read_frame
        dataset.prepare_mean_cache = prepare_cache

    def observe_loss(self, _module, arguments, loss):
        require(self.loss_call is None, "Unexpected extra loss call")
        prediction, target = arguments
        self.loss_call = [
            prediction.detach().item(),
            target.detach().item(),
            loss.detach().item(),
        ]

    def observe_batch(self, trainer, batch, stage):
        require(
            len(batch) == 1 and self.loss_call is not None, "Missing loss observation"
        )
        bag, label, metadata = batch[0]
        require(
            bag.ndim == 2 and bag.shape[1] == FEATURES and bag.dtype == torch.float32,
            "Unexpected input tensor",
        )
        require(
            not self.cached or bag.shape[0] == 1, "Cached loader returned a full bag"
        )
        prediction, target, loss = self.loss_call
        self.loss_call = None
        require(
            target == label.item(), "The observed loss target differs from the batch"
        )
        split = "train" if stage == "train" else "val"
        self.rows[stage].append(
            [
                trainer.current_epoch,
                metadata["slide_id"],
                self.views.pop(split),
                target,
                prediction,
                loss,
            ]
        )

    def on_train_batch_end(self, trainer, _module, _outputs, batch, _batch_idx):
        self.observe_batch(trainer, batch, "train")

    def on_validation_batch_end(
        self, trainer, _module, _outputs, batch, _batch_idx, dataloader_idx=0
    ):
        require(dataloader_idx == 0, "Unexpected validation loader")
        self.observe_batch(
            trainer, batch, "sanity" if trainer.sanity_checking else "val"
        )

    def on_train_epoch_start(self, _trainer, _module):
        self.start["train"] = perf_counter()

    def on_validation_start(self, trainer, _module):
        started = perf_counter()
        stage = "sanity" if trainer.sanity_checking else "val"
        self.start[stage] = started
        if stage == "val":
            self.seconds["train"].append(started - self.start.pop("train"))

    def on_validation_end(self, trainer, _module):
        stage = "sanity" if trainer.sanity_checking else "val"
        self.seconds[stage].append(perf_counter() - self.start.pop(stage))
        if stage == "val":
            metrics = {
                key: value.item()
                for key, value in trainer.callback_metrics.items()
                if key.startswith("valid/")
            }
            require(set(metrics) == VALIDATION_METRICS, "Missing validation metrics")
            self.epochs.append(metrics)

    def on_train_epoch_end(self, trainer, _module):
        self.epochs[-1]["lr"] = trainer.optimizers[0].param_groups[0]["lr"]

    def on_fit_end(self, trainer, _module):
        checkpoint = trainer.checkpoint_callback
        require(
            checkpoint.best_model_path and checkpoint.best_model_score is not None,
            "Missing best checkpoint",
        )
        write_json(
            self.trace_path,
            {
                "rows": self.rows,
                "epochs": self.epochs,
                "reads": self.reads,
                "loop_seconds": self.seconds,
                "cache_build_seconds": self.cache_seconds,
                "optimizer_updates": trainer.global_step,
                "best_path": checkpoint.best_model_path,
                "best_score": checkpoint.best_model_score.item(),
                "final_lr": trainer.optimizers[0].param_groups[0]["lr"],
                "final_scheduler": scheduler_state(
                    trainer.lr_scheduler_configs[0].scheduler.state_dict()
                ),
                "early_stopping_key": trainer.early_stopping_callback.state_key,
                "final_early_stopping": early_stopping_state(
                    trainer.early_stopping_callback.state_dict()
                ),
            },
        )


def prepare_fit(root, directories, mapping, *, cached):
    root.mkdir()
    fit_dir = root / "lightning"
    artifacts = root / "artifacts"
    artifacts.mkdir()
    uri = f"sqlite:///{root / 'mlflow.db'}"
    env = os.environ.copy()
    for name in ("MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME"):
        env.pop(name, None)
    env.update(
        MLFLOW_TRACKING_URI=uri,
        MLFLOW_REGISTRY_URI=uri,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        PYTHONHASHSEED="0",
        MLFLOW_DISABLE_TELEMETRY="true",
        MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR="false",
    )
    import mlflow

    mlflow.MlflowClient(tracking_uri=uri).create_experiment(
        "E519", artifact_location=artifacts.as_uri()
    )
    trace = root / "trace.json"
    flag = str(cached).lower()
    args = [
        sys.executable,
        "-m",
        "ml.train",
        "+experiment=ml/train_mil_embeddings_l2_augmentation",
        "data/embedded=cancer_mask_5/l2_stain_rotation",
        f"seed={SEED}",
        "mode=fit",
        "checkpoint=null",
        "test_after_fit=false",
        "~datamodule.test",
        "~dataset.levels.2.uris.test",
        f"dataset.data_mapping={mapping}",
        f"datamodule.cache_bag_means={flag}",
        "trainer.accelerator=cpu",
        "trainer.devices=1",
        "++trainer.precision=32-true",
        f"trainer.max_epochs={EPOCHS}",
        f"++trainer.num_sanity_val_steps={SANITY_STEPS}",
        "++trainer.accumulate_grad_batches=1",
        "++trainer.enable_progress_bar=false",
        "++trainer.enable_model_summary=false",
        f"hydra.run.dir={fit_dir}",
        "hydra.job.chdir=true",
        f"++trainer.default_root_dir={fit_dir}",
        "metadata.experiment_name=E519",
        f"+logger.tracking_uri={uri}",
        "++trainer.callbacks.e519_trace._target_=scripts.ml.run_e519_lightning_parity.E519Trace",
        f"++trainer.callbacks.e519_trace.trace_path={trace}",
        f"++trainer.callbacks.e519_trace.cached={flag}",
    ]
    for (split, view), path in directories.items():
        key = f"{split}_augmented" if view == "augmented" else split
        args.append(f"dataset.levels.2.uris.{key}={path}")
    return args, env


def resolve_fit(root, args, env, *, cached):
    with (root / "hydra-resolve.log").open("x") as logfile:
        result = subprocess.run(
            [*args, "--cfg", "job", "--resolve"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=logfile,
        )
    require(result.returncode == 0, "Hydra config resolution failed")
    (root / "resolved.yaml").write_bytes(result.stdout)
    config = yaml.safe_load(result.stdout)
    require(
        config["mode"] == "fit" and not config["test_after_fit"], "Unexpected fit stage"
    )
    uris = config["dataset"]["levels"]["2"]["uris"]
    require(
        "test" not in config["datamodule"]
        and uris
        == {
            "train": str(root.parent / "train-clean"),
            "train_augmented": str(root.parent / "train-augmented"),
            "val": str(root.parent / "val-clean"),
        },
        "Unexpected embedding input route",
    )
    require(
        config["dataset"]["data_mapping"] == str(root.parent / "synthetic-index.csv"),
        "Unexpected target route",
    )
    require(
        config["datamodule"].pop("cache_bag_means") is cached, "Unexpected cache flag"
    )
    trainer = config["trainer"]
    require(
        trainer.pop("default_root_dir") == str(root / "lightning"),
        "Unexpected fit output path",
    )
    trace = trainer["callbacks"]["e519_trace"]
    require(
        trace.pop("trace_path") == str(root / "trace.json")
        and trace.pop("cached") is cached,
        "Unexpected trace scope",
    )
    require(
        config["logger"].pop("tracking_uri") == env["MLFLOW_TRACKING_URI"],
        "Unexpected tracking location",
    )
    return config


def fit(root, args, env):
    started = perf_counter()
    with (root / "console.log").open("x") as logfile:
        result = subprocess.run(args, env=env, stdout=logfile, stderr=subprocess.STDOUT)
    trace = root / "trace.json"
    require(
        result.returncode == 0 and trace.is_file(), "The Lightning fit or trace failed"
    )
    return json.loads(trace.read_bytes()), perf_counter() - started


def max_delta(reference, candidate):
    if isinstance(reference, dict):
        require(reference.keys() == candidate.keys(), "Numeric evidence keys differ")
        return max(
            (max_delta(value, candidate[key]) for key, value in reference.items()),
            default=0.0,
        )
    if isinstance(reference, (list, tuple)):
        require(len(reference) == len(candidate), "Numeric evidence lengths differ")
        return max(
            (max_delta(a, b) for a, b in zip(reference, candidate, strict=True)),
            default=0.0,
        )
    if isinstance(reference, torch.Tensor):
        require(
            reference.shape == candidate.shape and reference.dtype == candidate.dtype,
            "Checkpoint tensor contract differs",
        )
        require(
            torch.isfinite(reference).all() and torch.isfinite(candidate).all(),
            "Nonfinite checkpoint tensor",
        )
        return (reference.double() - candidate.double()).abs().max().item()
    if isinstance(reference, float):
        require(
            math.isfinite(reference) and math.isfinite(candidate),
            "Nonfinite scalar evidence",
        )
        return abs(reference - candidate)
    require(reference == candidate, "Discrete checkpoint metadata differ")
    return 0.0


def compare(raw, cached, ml_config):
    for arm, expected_reads in (
        (raw, {"train": 192, "val": 66}),
        (cached, {"train": 192, "val": 32}),
    ):
        require(
            arm["optimizer_updates"] == 192 and arm["reads"] == expected_reads,
            "Unexpected step or embedding read count",
        )
        require(len(arm["epochs"]) == EPOCHS, "Unexpected epoch evidence")
    require(
        not raw["cache_build_seconds"]
        and set(cached["cache_build_seconds"]) == set(COUNTS),
        "Unexpected cache preparation",
    )
    deltas = {}
    for stage, count in (("train", 192), ("val", 64), ("sanity", 2)):
        a, b = raw["rows"][stage], cached["rows"][stage]
        require(len(a) == len(b) == count, "Unexpected observed batch count")
        require(
            [row[:4] for row in a] == [row[:4] for row in b],
            "Slide, view or target trace differs",
        )
        for epoch in range(EPOCHS if stage != "sanity" else 1):
            prefix = "train" if stage == "train" else "val"
            visits = [row for row in a if row[0] == epoch]
            size = SANITY_STEPS if stage == "sanity" else COUNTS[prefix]
            require(
                sorted(row[1] for row in visits)
                == [f"{prefix}-{i:03d}" for i in range(size)],
                "Unexpected slide visits within epoch",
            )
            require(
                all(
                    row[3]
                    == float(
                        np.float32(synthetic_target(int(row[1][-3:]), COUNTS[prefix]))
                    )
                    for row in visits
                ),
                "Unexpected generated target",
            )
            if stage != "train":
                require(all(row[2] == "clean" for row in visits), "Nonclean validation")
        for name, index in (("prediction", 4), ("loss", 5)):
            deltas[f"{stage}_{name}"] = max_delta(
                [row[index] for row in a], [row[index] for row in b]
            )
    augmented = [
        sum(row[0] == epoch and row[2] == "augmented" for row in raw["rows"]["train"])
        for epoch in range(EPOCHS)
    ]
    require(augmented == EXPECTED_AUGMENTED, "The production mixed-view stream differs")
    for arm in (raw, cached):
        require(
            arm["final_lr"] == 1e-3
            and all(epoch["lr"] == 1e-3 for epoch in arm["epochs"]),
            "Unexpected learning rate decision",
        )
        require(
            arm["final_scheduler"]["last_epoch"] == EPOCHS
            and arm["final_scheduler"]["_last_lr"] == [1e-3],
            "Unexpected scheduler step count or learning rate",
        )
    a, b = (
        torch.load(arm["best_path"], map_location="cpu", weights_only=True)
        for arm in (raw, cached)
    )
    require(
        a["epoch"] == b["epoch"] and a["global_step"] == b["global_step"],
        "Best checkpoint selection differs",
    )
    for arm, state in ((raw, a), (cached, b)):
        losses = [epoch["valid/loss"] for epoch in arm["epochs"]]
        best_epoch = verify_monitors(
            losses, arm["final_scheduler"], arm["final_early_stopping"], ml_config
        )
        require(
            state["epoch"] == best_epoch
            and state["global_step"] == (best_epoch + 1) * COUNTS["train"]
            and arm["best_score"] == losses[best_epoch],
            "Checkpoint did not select minimum validation loss",
        )
    deltas.update(
        validation_metrics=max_delta(raw["epochs"], cached["epochs"]),
        checkpoint_monitor=max_delta(raw["best_score"], cached["best_score"]),
        checkpoint_model=max_delta(a["state_dict"], b["state_dict"]),
        checkpoint_optimizer=max_delta(a["optimizer_states"], b["optimizer_states"]),
        final_scheduler=max_delta(raw["final_scheduler"], cached["final_scheduler"]),
        final_early_stopping=max_delta(
            raw["final_early_stopping"], cached["final_early_stopping"]
        ),
        checkpoint_scheduler=max_delta(
            scheduler_state(a["lr_schedulers"][0]),
            scheduler_state(b["lr_schedulers"][0]),
        ),
        checkpoint_early_stopping=max_delta(
            early_stopping_state(a["callbacks"][raw["early_stopping_key"]]),
            early_stopping_state(b["callbacks"][cached["early_stopping_key"]]),
        ),
    )
    require(
        max(deltas.values()) <= ATOL,
        "The prediction, loss, metric or checkpoint parity gate failed",
    )
    return {
        "max_absolute_deltas": deltas,
        "augmented_steps_by_epoch": augmented,
        "best_epoch_zero_based": a["epoch"],
        "best_global_step": a["global_step"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--augmented", type=Path)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    if (args.fixture and (args.roster or args.augmented)) or (
        not args.fixture and not (args.roster and args.augmented)
    ):
        parser.error("Use --fixture alone or pass both frozen input paths")
    os.umask(0o077)
    root = args.scratch.resolve()
    root.mkdir(mode=0o700)
    try:
        if args.fixture:
            selected = {
                split: [f"fixture-{split}-{i:03d}" for i in range(count)]
                for split, count in COUNTS.items()
            }
            fixture = root / "fixture"
            fixture_sources(fixture, selected)

            def source_for(split, view, slide):
                return fixture / f"{split}-{view}" / f"{slide}.parquet"
        else:
            selected = select_slides(args.roster)

            def source_for(split, view, slide):
                return (
                    args.augmented / f"{slide}.parquet"
                    if view == "augmented"
                    else remote_bag(split, slide)
                )

        directories, mapping, input_report = stage(
            selected, source_for, root, fixture=args.fixture
        )
        raw_root, cached_root = root / "full-bag", root / "cached-mean"
        raw_command = prepare_fit(raw_root, directories, mapping, cached=False)
        cached_command = prepare_fit(cached_root, directories, mapping, cached=True)
        baseline = resolve_fit(raw_root, *raw_command, cached=False)
        candidate = resolve_fit(cached_root, *cached_command, cached=True)
        require(
            baseline == candidate,
            "Resolved arm configs differ outside the allowed switches and paths",
        )
        raw, raw_seconds = fit(raw_root, *raw_command)
        cached, cached_seconds = fit(cached_root, *cached_command)
        report = {
            "experiment": "E519",
            "status": "passed",
            "fixture": args.fixture,
            "source_commit": os.environ.get("E519_SOURCE_COMMIT"),
            "cache_ancestor": CACHE_COMMIT,
            "seed": SEED,
            "epochs_per_arm": EPOCHS,
            "slides": COUNTS,
            "target_source": "generated",
            "test_inputs": [],
            "runtime": {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                **{name: version(name) for name in ("lightning", "mlflow", "numpy")},
            },
            "resolved_configuration_parity": True,
            "max_absolute_tolerance": ATOL,
            "inputs": input_report,
            "optimizer_updates_per_arm": raw["optimizer_updates"],
            "scheduled_validation_steps_per_arm": len(raw["rows"]["val"]),
            "sanity_validation_steps_per_arm": len(raw["rows"]["sanity"]),
            "timings": {
                name: {
                    "fit_process_seconds": seconds,
                    "embedding_reads": arm["reads"],
                    "loops_seconds": arm["loop_seconds"],
                    "cache_build_seconds_in_fit": arm["cache_build_seconds"],
                }
                for name, arm, seconds in (
                    ("full_bag", raw, raw_seconds),
                    ("cached_mean", cached, cached_seconds),
                )
            },
            **compare(raw, cached, baseline["ml"]),
        }
        write_json(root / "aggregate.json", report)
        print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)
    except Exception as error:
        # Child logs and exceptions from input readers may include private identities.
        detail = f": {error}" if args.fixture else ""
        parser.exit(1, f"E519 failed ({type(error).__name__}){detail}\n")


if __name__ == "__main__":
    main()
