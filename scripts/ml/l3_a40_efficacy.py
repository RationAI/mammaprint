"""Run the fixed six-fit L3 positional encoding comparison on one A40."""

import json
import math
import os
import runpy
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path

import yaml
from lightning.pytorch.callbacks import EarlyStopping

from scripts.ml import e529_l3_readiness as inventory
from scripts.ml import l3_a40_pilot_configs as pilot_config
from scripts.ml import l3_a40_pilot_stage as pilot_stage
from scripts.ml import l3_a40_pilot_telemetry as telemetry
from scripts.ml.l3_a40_pilot_inputs import PilotInputError, require
from scripts.ml.l3_a40_pilot_run import DATA, WORK
from scripts.ml.run_training_batch import run_batch, validate_spec


EXPERIMENT = "MP-L3-SPATIAL-TRANSFORMER-MIL"
JOB = "mammaprint-l3-a40-spatial-pe-comparison"
MODULE = "scripts.ml.l3_a40_efficacy"
MAX_EPOCHS = 30
INIT_TIMEOUT_SECONDS = 7_200
FIT_TIMEOUT_SECONDS = 17_100
JOB_DEADLINE_SECONDS = 115_200
KILL_GRACE_SECONDS = 30
FINGERPRINT = "ed267dc7a8a060b47aab713a179bcecb5a898a778b47603860375b63c1d0b41d"
ARTIFACT_ROOT = (WORK / "mlflow-artifacts").as_uri()
FIT_ORDER = (
    (0, "pe-zero"),
    (0, "pe-point-one"),
    (1, "pe-point-one"),
    (1, "pe-zero"),
    (2, "pe-zero"),
    (2, "pe-point-one"),
)
STAGE_FIELDS = (
    "staged_bytes",
    "whole_file_fingerprints_sha256",
    "checkout_install_seconds",
    "stage_worker_seconds",
    "listing_seconds",
    "download_seconds",
    "projection_footer_seconds",
    "init_host_cpu_seconds",
    "init_cgroup_memory_peak_bytes",
)


def verified_stage(receipt):
    require(
        receipt.get("status") == "verified_staged_metadata"
        and receipt.get("staged_bytes") == pilot_stage.EXPECTED_BYTES
        and receipt.get("whole_file_fingerprints_sha256") == FINGERPRINT,
        "staged L3 bytes differ from E530",
    )
    return receipt


def read_stage():
    return verified_stage(json.loads((DATA / "stage-receipt.json").read_bytes()))


def fit_id(seed, arm):
    return f"seed-{seed}-{arm}"


def launch_overrides(paths, seed, arm):
    stage, admitted, digest, output = paths
    before = pilot_config.arm_overrides(stage, admitted, digest, output, arm)
    old_dir = output / arm
    run_dir = output / fit_id(seed, arm)
    name = f"l3-a40-efficacy-{fit_id(seed, arm)}"
    replacements = {
        "seed=0": f"seed={seed}",
        "+datamodule.train_seed=0": f"+datamodule.train_seed={seed}",
        "trainer.max_epochs=1": f"trainer.max_epochs={MAX_EPOCHS}",
        f"+trainer.callbacks.pilot._target_={pilot_config.TELEMETRY}": f"+trainer.callbacks.pilot._target_={MODULE}.ComparisonCallback",
        f"metadata.run_name=l3-a40-{arm}-seed-0": f"metadata.run_name={name}",
        f"+trainer.default_root_dir={old_dir}": f"+trainer.default_root_dir={run_dir}",
        f"+trainer.callbacks.model_checkpoint.dirpath={old_dir / 'checkpoints'}": f"+trainer.callbacks.model_checkpoint.dirpath={run_dir / 'checkpoints'}",
        f"hydra.run.dir={old_dir}": f"hydra.run.dir={run_dir}",
    }
    require(replacements.keys() <= set(before), "E530 launch overrides changed")
    return [
        *(replacements.get(override, override) for override in before),
        f"+logger.artifact_location={ARTIFACT_ROOT}",
    ]


def expected_config(resolved, paths, seed, arm):
    # Validate the unmodified pilot config first, then permit only these edits.
    pilot_config.comparable(resolved, arm, *paths)
    output = paths[-1] / fit_id(seed, arm)
    name = f"l3-a40-efficacy-{fit_id(seed, arm)}"
    trainer, logger, metadata = (
        resolved[key] for key in ("trainer", "logger", "metadata")
    )
    require(
        trainer["callbacks"]["early_stopping"]
        == {
            "_target_": "lightning.pytorch.callbacks.EarlyStopping",
            "monitor": "valid/loss",
            "mode": "min",
            "patience": 10,
        }
        and resolved["ml"]["lr_scheduler"]
        == {
            "monitor": "valid/loss",
            "scheduler": {
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "_partial_": True,
                "mode": "min",
                "factor": 0.5,
                "patience": 3,
            },
        },
        "E530 stopping or scheduling recipe changed",
    )
    resolved["seed"] = resolved["datamodule"]["train_seed"] = seed
    trainer["max_epochs"] = metadata["hyperparameters"]["max_epochs"] = MAX_EPOCHS
    trainer["callbacks"]["pilot"]["_target_"] = f"{MODULE}.ComparisonCallback"
    logger["run_name"] = metadata["run_name"] = name
    logger["artifact_location"] = ARTIFACT_ROOT
    trainer["default_root_dir"] = str(output)
    trainer["callbacks"]["model_checkpoint"]["dirpath"] = str(output / "checkpoints")
    return resolved


def commands_for(config_dir, paths, resolve_cli):
    # This proves that the underlying PE controls differ only by PE.
    historical = pilot_config.resolved_pair(config_dir, *paths)
    commands = {}
    for seed, arm in FIT_ORDER:
        before = pilot_config.resolve(config_dir, historical[arm][2:])
        argv = ("-m", "ml.train", *launch_overrides(paths, seed, arm))
        require(
            resolve_cli(argv) == expected_config(before, paths, seed, arm),
            "resolved efficacy fit differs from its fixed E530 recipe",
        )
        commands[fit_id(seed, arm)] = argv
    return commands


def resolve_cli(argv):
    proc = subprocess.run(
        [sys.executable, *argv, "--cfg", "job", "--resolve"],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return yaml.safe_load(proc.stdout)


class ComparisonCallback(telemetry.PilotCallback):
    """Audit the original fit hooks over complete training and validation epochs."""

    def __init__(self):
        super().__init__()
        self.epochs = []

    def on_train_epoch_start(self, trainer, pl_module):
        self.check_precision("train_start", trainer, pl_module)
        require(trainer.current_epoch == len(self.epochs), "noncontiguous L3 epochs")
        self.train_steps = self.val_batches = 0
        self.last_train = self.started_val = self.last_val = None
        self.started_train = telemetry.CLOCK()
        telemetry.ACTIVE.set_phase("train")

    def on_validation_epoch_start(self, trainer, pl_module):
        self.check_precision("validation_start", trainer, pl_module)
        require(
            not trainer.sanity_checking
            and self.started_val is None
            and self.train_steps == inventory.SPLITS["train"][1],
            "unexpected L3 validation start",
        )
        self.started_val = telemetry.CLOCK()
        telemetry.ACTIVE.set_phase("val")

    def on_validation_end(self, trainer, pl_module):
        epoch = len(self.epochs) + 1
        require(
            trainer.current_epoch + 1 == epoch
            and self.train_steps == inventory.SPLITS["train"][1]
            and self.val_batches == inventory.SPLITS["val"][1]
            and trainer.global_step == epoch * self.train_steps
            and self.started_train
            <= self.last_train
            <= self.started_val
            <= self.last_val,
            "L3 epoch did not complete the exact train and validation counts",
        )
        metrics = trainer.callback_metrics
        loss, mse, mae, spearman = (
            float(metrics[name])
            for name in ("valid/loss", "valid/mse", "valid/mae", "valid/spearman")
        )
        require(
            all(math.isfinite(value) for value in (loss, mse, mae)),
            "nonfinite L3 loss, MSE or MAE",
        )
        self.epochs.append(
            {
                "epoch": epoch,
                "global_step": trainer.global_step,
                "optimizer_updates": self.train_steps,
                "validation_batches": self.val_batches,
                "validation_loss": loss,
                "validation_mse": mse,
                "validation_mae": mae,
                "validation_spearman": spearman if math.isfinite(spearman) else None,
                "training_epoch_seconds": self.last_train - self.started_train,
                "validation_epoch_seconds": self.last_val - self.started_val,
            }
        )

    def on_fit_end(self, trainer, pl_module):
        self.check_precision("fit_end", trainer, pl_module)
        epochs = len(self.epochs)
        boundaries = (
            ["fit_start"]
            + ["train_start", "validation_start", "validation_end", "train_end"]
            * epochs
            + ["fit_end"]
        )
        require(
            1 <= epochs <= MAX_EPOCHS
            and trainer.current_epoch == epochs
            and self.precision_boundaries == boundaries,
            "L3 fit did not finish its audited epochs",
        )
        (stopper,) = (c for c in trainer.callbacks if isinstance(c, EarlyStopping))
        patience_exhausted = (
            stopper.stopped_epoch == epochs - 1
            and stopper.wait_count == stopper.patience
        )
        at_cap = epochs == MAX_EPOCHS
        require(
            at_cap or patience_exhausted, "L3 fit stopped without reaching its bound"
        )
        best = min(self.epochs, key=lambda row: row["validation_loss"])
        checkpoint = trainer.checkpoint_callback
        stored = Path(checkpoint.best_model_path)
        run_dir = Path(os.environ["TRAIN_RUN_DIR"])
        # This is set only when the pinned Lightning ModelCheckpoint saves.
        require(
            checkpoint.monitor == "valid/loss"
            and checkpoint.mode == "min"
            and checkpoint.save_top_k == 1
            and checkpoint._last_global_step_saved == best["global_step"]
            and float(checkpoint.best_model_score) == best["validation_loss"]
            and stored.resolve() == run_dir / "checkpoints/best.ckpt"
            and stored.is_file()
            and not stored.is_symlink(),
            "checkpoint disagrees with the first minimum valid/loss",
        )
        started = telemetry.CLOCK()
        with stored.open("rb") as stream:
            checkpoint_sha = file_digest(stream, "sha256").hexdigest()
        receipt = {
            "epochs": self.epochs,
            "selected": best,
            "completed_epochs": epochs,
            "reached_epoch_cap": at_cap,
            "selected_epoch_at_cap": best["epoch"] == MAX_EPOCHS,
            "patience_exhausted": patience_exhausted,
            "checkpoint_bytes": stored.stat().st_size,
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_verification_seconds": telemetry.CLOCK() - started,
            "precision_boundary_checks": sorted(set(self.precision_boundaries)),
        }
        with (run_dir / "epoch-receipt.json").open("x", encoding="utf-8") as file:
            json.dump(receipt, file, allow_nan=False, sort_keys=True)


def child(argv):
    require(argv[:2] == ["-m", "ml.train"], "unexpected L3 fit command")
    probe = telemetry.FitTelemetry()
    telemetry.ACTIVE = probe
    try:
        probe.thread.start()
        sys.argv = ["ml.train", *argv[2:]]
        runpy.run_module("ml.train", run_name="__main__")
        run_dir = Path(os.environ["TRAIN_RUN_DIR"])
        receipt = json.loads((run_dir / "epoch-receipt.json").read_bytes())
        receipt.update(probe.completed())
        with (run_dir / "efficacy-fit-receipt.json").open(
            "x", encoding="utf-8"
        ) as file:
            json.dump(receipt, file, allow_nan=False, sort_keys=True)
        return int(not receipt["within_80_percent"])
    finally:
        telemetry.ACTIVE = None
        probe.close()


def batch_spec(commands):
    return validate_spec(
        {
            "version": 1,
            "batch_id": JOB,
            "max_parallel": 1,
            "runs": [
                {
                    "id": run_id,
                    "argv": [
                        "timeout",
                        "--signal=TERM",
                        f"--kill-after={KILL_GRACE_SECONDS}s",
                        f"{FIT_TIMEOUT_SECONDS}s",
                        sys.executable,
                        "-B",
                        "-m",
                        MODULE,
                        "child",
                        *argv,
                    ],
                }
                for run_id, argv in commands.items()
            ],
        }
    )


def paired_results(receipts, exit_code):
    runtimes = [value.get("runtime") for value in receipts.values()]
    complete = (
        exit_code == 0
        and set(receipts) == {fit_id(*fit) for fit in FIT_ORDER}
        and all(isinstance(runtime, dict) for runtime in runtimes)
        and all(runtime == runtimes[0] for runtime in runtimes)
        and runtimes[0].keys() == telemetry.RUNTIME_FIELDS
        and runtimes[0]["fp32_policy"] == telemetry.FP32_POLICY
        and bool(runtimes[0]["device_uuid_sha256"])
        and all(
            value.get("within_80_percent") is True
            and value.get("precision_boundary_checks")
            == sorted(telemetry.PRECISION_BOUNDARIES)
            and "selected" in value
            for value in receipts.values()
        )
    )
    if not complete:
        return None
    changes = {}
    for metric in ("validation_mae", "validation_mse"):
        differences = [
            receipts[fit_id(seed, "pe-point-one")]["selected"][metric]
            - receipts[fit_id(seed, "pe-zero")]["selected"][metric]
            for seed in range(3)
        ]
        changes[metric] = {
            "by_seed": differences,
            "mean": sum(differences) / len(differences),
            "range": [min(differences), max(differences)],
        }
    return changes


def launch():
    stage = read_stage()
    output = WORK / "results"
    paths = (DATA / "embeddings", DATA / "admitted", stage["input_lock_sha256"], output)
    commands = commands_for(Path("configs"), paths, resolve_cli)
    exit_code = run_batch(batch_spec(commands), output, WORK / "fits", "efficacy", JOB)
    receipts = {}
    for run_id in commands:
        path = output / run_id / "efficacy-fit-receipt.json"
        receipts[run_id] = (
            json.loads(path.read_bytes())
            if path.is_file()
            else {"status": "incomplete"}
        )
        print(
            "l3_efficacy_fit="
            + json.dumps(
                {"id": run_id, **receipts[run_id]},
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ),
            flush=True,
        )
    changes = paired_results(receipts, exit_code)
    print(
        "l3_efficacy_result="
        + json.dumps(
            {
                "experiment": EXPERIMENT,
                "stage": {name: stage[name] for name in STAGE_FIELDS},
                "selected": {
                    run_id: receipt.get("selected")
                    for run_id, receipt in receipts.items()
                },
                "complete": changes is not None,
                "paired_pe_on_minus_off": changes,
            },
            allow_nan=False,
            sort_keys=True,
        ),
        flush=True,
    )
    return int(changes is None)


def main():
    os.umask(0o077)
    try:
        match sys.argv[1:]:
            case ["stage"]:
                pilot_stage.main()
                read_stage()
                return 0
            case ["child", *argv]:
                return child(argv)
            case []:
                return launch()
            case _:
                raise PilotInputError("unexpected efficacy invocation")
    except PilotInputError as error:
        print(f"L3 efficacy gate failed: {error}", file=sys.stderr)
    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        subprocess.SubprocessError,
    ):
        print(
            "L3 efficacy gate failed before producing a complete receipt",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
