"""Fit-boundary receipts for the serial, full-A40 spatial pilot."""

import json
import math
import os
from hashlib import file_digest, sha256
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

import torch
from lightning.pytorch.callbacks import Callback

from scripts.ml import e529_l3_readiness as e529
from scripts.ml import probe_l3_final_cls_a40 as a40
from scripts.ml import training_batch_resources as host
from scripts.ml.l3_a40_pilot_inputs import require


WORK = Path("/training-scratch/pilot-work")
CLOCK = monotonic
ACTIVE = None

FP32_POLICY = {
    "trainer_precision": "32-true",
    "float32_matmul_precision": "highest",
    "cuda_matmul_allow_tf32": False,
    "cudnn_allow_tf32": False,
    "default_dtype": "torch.float32",
    "cuda_autocast": False,
    "cpu_autocast": False,
    "nvidia_tf32_override": "0",
    "torch_cublas_tf32_override": None,
}
PRECISION_BOUNDARIES = {
    "fit_start",
    "train_start",
    "train_end",
    "validation_start",
    "validation_end",
    "fit_end",
}
RUNTIME_FIELDS = (set(a40.PAIR_RUNTIME_KEYS) - {"cuda_gpu_uuid", "nvml_gpu_uuid"}) | {
    "device_uuid_sha256",
    "fp32_policy",
}


def configure_pure_fp32():
    # Keep these in the legacy PyTorch API family used by the pinned A40 probe.
    # Do not combine them with the newer backend fp32_precision properties.
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def verify_pure_fp32(trainer_precision):
    observed = {
        "trainer_precision": trainer_precision,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "default_dtype": str(torch.get_default_dtype()),
        "cuda_autocast": torch.is_autocast_enabled("cuda"),
        "cpu_autocast": torch.is_autocast_enabled("cpu"),
        "nvidia_tf32_override": os.getenv("NVIDIA_TF32_OVERRIDE"),
        "torch_cublas_tf32_override": os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
    }
    require(observed == FP32_POLICY, "pilot FP32 policy differs")
    return observed


def sanitized_runtime(runtime, precision):
    a40.sane_runtime(runtime)
    require(
        runtime["float32_matmul_precision"] == precision["float32_matmul_precision"]
        and precision == FP32_POLICY,
        "pilot runtime differs from its fixed FP32 settings",
    )
    redacted = {
        key: value
        for key, value in runtime.items()
        if key not in {"cuda_gpu_uuid", "nvml_gpu_uuid"}
    }
    return redacted | {
        "device_uuid_sha256": sha256(runtime["cuda_gpu_uuid"].encode()).hexdigest(),
        "fp32_policy": precision,
    }


class FitTelemetry:
    def __init__(self):
        configure_pure_fp32()
        self.precision = verify_pure_fp32("32-true")
        self.info = host.probe_cuda()
        self.uuid = a40.a40_cuda_uuid(self.info)
        self.device = a40.FullA40Memory(self.uuid)
        self.runtime = a40.runtime_metadata(self.info, self.device, self.uuid)
        torch.cuda.reset_peak_memory_stats()
        self.baseline = a40.snapshot(self.device, self.runtime)
        self.started = CLOCK()
        self.finish = None
        self.phase = "setup"
        self.stop = Event()
        self.lock = Lock()
        self.counts = dict.fromkeys(("setup", "train", "val", "finalize"), 0)
        self.error = False
        self.peak_nvml = 0
        self.peak_ram = 0
        self.cpu_start = host.cpu_usage_usec()
        self.thread = Thread(target=self.observe, daemon=True)

    def sample(self):
        memory = self.device.read()
        a40.sane_nvml(memory, self.runtime["nvml_total_bytes"])
        ram = host.read_int(
            "/sys/fs/cgroup/memory.current",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        )
        require(ram is not None, "host cgroup memory counter unavailable")
        self.counts[self.phase] += 1
        self.peak_nvml = max(self.peak_nvml, memory["used_bytes"])
        self.peak_ram = max(self.peak_ram, ram)

    def observe(self):
        try:
            while not self.stop.is_set():
                with self.lock:
                    self.sample()
                self.stop.wait(0.25)
        except (ValueError, RuntimeError, OSError):
            self.error = True

    def set_phase(self, phase):
        with self.lock:
            self.phase = phase
            self.sample()

    def completed(self):
        require(
            verify_pure_fp32("32-true") == self.precision
            and a40.runtime_metadata(self.info, self.device, self.uuid) == self.runtime,
            "A40 fit runtime changed before completion",
        )
        self.finish = a40.snapshot(self.device, self.runtime)
        self.stop.set()
        self.thread.join()
        elapsed = CLOCK() - self.started
        require(
            not self.error and self.counts["train"] > 0 and self.counts["val"] > 0,
            "incomplete train or validation NVML telemetry",
        )
        initial = self.baseline["cuda"]
        end = self.finish["cuda"]
        visible = self.runtime["cuda_total_bytes"]
        corrected = (
            visible
            - initial["free_bytes"]
            - initial["reserved_bytes"]
            + end["peak_reserved_bytes"]
        )
        peak_nvml = max(
            self.peak_nvml,
            self.baseline["nvml"]["used_bytes"],
            self.finish["nvml"]["used_bytes"],
        )
        require(0 < corrected <= visible, "impossible corrected CUDA peak")
        cpu_end = host.cpu_usage_usec()
        require(
            self.cpu_start is not None
            and cpu_end is not None
            and cpu_end >= self.cpu_start,
            "host cgroup CPU counters unavailable",
        )
        return {
            "fit_process_seconds": elapsed,
            "runtime": sanitized_runtime(self.runtime, self.precision),
            "cuda_peak_allocated_bytes": end["peak_allocated_bytes"],
            "cuda_corrected_reserved_peak_bytes": corrected,
            "nvml_peak_bytes": peak_nvml,
            "nvml_and_host_samples": self.counts,
            "sampled_host_memory_peak_bytes": self.peak_ram,
            "host_cpu_seconds": (cpu_end - self.cpu_start) / 1e6,
            "within_80_percent": corrected * 5 <= visible * 4
            and peak_nvml * 5 <= visible * 4,
        }

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=5)
        if not self.thread.is_alive():
            self.device.close()


class PilotCallback(Callback):
    def __init__(self):
        super().__init__()
        require(ACTIVE is not None, "operational telemetry was not initialized")
        self.started_train = self.last_train = self.started_val = self.last_val = None
        self.train_steps = self.val_batches = self.validation_epochs = 0
        self.precision_boundaries = []

    def check_precision(self, boundary, trainer, pl_module):
        verify_pure_fp32(trainer.precision)
        require(
            all(
                parameter.dtype == torch.float32
                for parameter in pl_module.parameters()
                if parameter.is_floating_point()
            ),
            "pilot model parameters are not FP32",
        )
        self.precision_boundaries.append(boundary)

    def on_fit_start(self, trainer, pl_module):
        self.check_precision("fit_start", trainer, pl_module)

    def on_train_epoch_start(self, trainer, pl_module):
        self.check_precision("train_start", trainer, pl_module)
        require(self.started_train is None, "pilot started a second training epoch")
        self.started_train = CLOCK()
        ACTIVE.set_phase("train")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.train_steps += 1
        self.last_train = CLOCK()

    def on_train_epoch_end(self, trainer, pl_module):
        self.check_precision("train_end", trainer, pl_module)

    def on_validation_epoch_start(self, trainer, pl_module):
        self.check_precision("validation_start", trainer, pl_module)
        require(
            not trainer.sanity_checking and self.validation_epochs == 0,
            "unexpected validation pass",
        )
        self.validation_epochs += 1
        self.started_val = CLOCK()
        ACTIVE.set_phase("val")

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        self.val_batches += 1
        self.last_val = CLOCK()

    def on_validation_epoch_end(self, trainer, pl_module):
        self.check_precision("validation_end", trainer, pl_module)
        ACTIVE.set_phase("finalize")

    def on_fit_end(self, trainer, pl_module):
        self.check_precision("fit_end", trainer, pl_module)
        require(
            self.train_steps == trainer.global_step == e529.SPLITS["train"][1]
            and self.val_batches == e529.SPLITS["val"][1]
            and self.validation_epochs == 1
            and trainer.current_epoch == 1
            and set(self.precision_boundaries) == PRECISION_BOUNDARIES
            and len(self.precision_boundaries) == len(PRECISION_BOUNDARIES)
            and self.started_train
            <= self.last_train
            <= self.started_val
            <= self.last_val,
            "pilot did not complete exactly one full train and validation epoch",
        )
        callback = trainer.checkpoint_callback
        stored = Path(callback.best_model_path)
        run_dir = Path(os.environ["TRAIN_RUN_DIR"])
        require(
            callback.monitor == "valid/loss"
            and callback.mode == "min"
            and callback.save_top_k == 1
            and stored.resolve() == run_dir / "checkpoints/best.ckpt"
            and stored.is_file()
            and not stored.is_symlink(),
            "unexpected pilot checkpoint path or selection policy",
        )
        require(
            math.isfinite(float(callback.best_model_score))
            and math.isfinite(float(trainer.callback_metrics["valid/loss"])),
            "pilot validation loss is nonfinite",
        )
        check_start = CLOCK()
        with stored.open("rb") as stream:
            checkpoint_sha = file_digest(stream, "sha256").hexdigest()
        receipt = {
            "train_batches": self.train_steps,
            "validation_batches": self.val_batches,
            "training_epoch_seconds": self.last_train - self.started_train,
            "validation_epoch_seconds": self.last_val - self.started_val,
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_bytes": stored.stat().st_size,
            "checkpoint_verification_seconds": CLOCK() - check_start,
            "finite_validation_loss": True,
            "precision_boundary_checks": sorted(self.precision_boundaries),
            "test_evaluated": False,
        }
        with (run_dir / "epoch-receipt.json").open("x", encoding="utf-8") as file:
            json.dump(receipt, file, sort_keys=True, allow_nan=False)
