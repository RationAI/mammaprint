"""Measure matched synthetic L3 attention modes on one full A40."""

import argparse
import ctypes
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from uuid import UUID

import torch
from torch import nn

from ml.models.aggregators.spatial_transformer import SpatialTransformerMIL
from scripts.ml.training_batch_resources import MemoryInfo, probe_cuda


GIB = 2**30
MIN_A40_VISIBLE = 40 * GIB
MAX_A40_VISIBLE = 48 * GIB
N_TRAIN = 10_766
N_EVAL = 7_617
FEATURE_DIM = 2560
TRAIN_SEED = 0
EVAL_SEED = 1
PHASES = ("pre_train", "post_train", "pre_eval", "post_eval")
PAIR_RUNTIME_KEYS = (
    "device",
    "compute_capability",
    "sm_count",
    "torch",
    "cuda",
    "cudnn",
    "first_block_sdp_flags",
    "float32_matmul_precision",
    "allocator",
    "cuda_total_bytes",
    "cuda_property_total_bytes",
    "cuda_gpu_uuid",
    "nvml_gpu_uuid",
    "nvml_device",
    "nvml_full_device_proof",
    "nvml_total_bytes",
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def uuid_payload(value):
    text = str(value).strip().lower().removeprefix("mig-").removeprefix("gpu-")
    try:
        identifier = UUID(text)
    except (ValueError, AttributeError) as error:
        raise ValueError("Missing or unusable CUDA device UUID") from error
    require(identifier.int > 0, "Null CUDA device UUID")
    return str(identifier)


def a40_cuda_uuid(info):
    require(
        info["count"] == 1 and info["name"] == "NVIDIA A40",
        "Expected exactly one full CUDA A40",
    )
    reported = str(info["cuda_uuid"]).strip()
    require(
        not reported.upper().startswith("MIG-"),
        "CUDA reported a MIG UUID for the A40 probe",
    )
    resolved = "GPU-" + uuid_payload(reported)
    for key in ("nvidia_visible_devices", "cuda_visible_devices"):
        tokens = [value.strip() for value in str(info.get(key, "")).split(",")]
        require(
            not any(value.upper().startswith("MIG-") for value in tokens),
            "MIG visibility is incompatible with the A40 probe",
        )
        explicit = [value for value in tokens if value.upper().startswith("GPU-")]
        if explicit:
            require(
                len(tokens) == 1 and "GPU-" + uuid_payload(explicit[0]) == resolved,
                "CUDA UUID differs from explicit full-device assignment",
            )
    return resolved


class FullA40Memory:
    def __init__(self, expected):
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        self.lib = lib
        self.handle = ctypes.c_void_p()
        lib.nvmlInit_v2.argtypes = []
        lib.nvmlShutdown.argtypes = []
        lib.nvmlDeviceGetHandleByUUID.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.nvmlDeviceIsMigDeviceHandle.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint),
        ]
        lib.nvmlDeviceGetUUID.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_char),
            ctypes.c_uint,
        ]
        lib.nvmlDeviceGetName.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_char),
            ctypes.c_uint,
        ]
        lib.nvmlDeviceGetMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(MemoryInfo),
        ]
        self.check(lib.nvmlInit_v2(), "NVML init")
        try:
            self.check(
                lib.nvmlDeviceGetHandleByUUID(
                    expected.encode(), ctypes.byref(self.handle)
                ),
                "Exact NVML GPU UUID lookup",
            )
            mig = ctypes.c_uint()
            mig_status = lib.nvmlDeviceIsMigDeviceHandle(self.handle, ctypes.byref(mig))
            if mig_status != 3:  # NVML_ERROR_NOT_SUPPORTED is valid for A40.
                self.check(mig_status, "NVML full GPU verification")
                require(mig.value == 0, "NVML handle is not a full GPU")
            actual_uuid = self.read_text(lib.nvmlDeviceGetUUID, "NVML UUID read")
            require(
                actual_uuid.upper().startswith("GPU-")
                and "GPU-" + uuid_payload(actual_uuid) == expected,
                "NVML handle belongs to a different CUDA GPU",
            )
            self.uuid = "GPU-" + uuid_payload(actual_uuid)
            self.name = self.read_text(lib.nvmlDeviceGetName, "NVML GPU product read")
            require(self.name == "NVIDIA A40", "NVML GPU product is not an NVIDIA A40")
            self.full_device_proof = (
                "nvml_non_mig" if mig_status == 0 else "nvml_full_uuid_and_a40_product"
            )
        except (OSError, RuntimeError, ValueError, AttributeError):
            self.close()
            raise

    @staticmethod
    def check(code, name):
        if code != 0:
            raise RuntimeError(f"{name} failed ({code})")

    def read_text(self, getter, stage):
        buffer = ctypes.create_string_buffer(96)
        self.check(getter(self.handle, buffer, len(buffer)), stage)
        return buffer.value.decode("ascii")

    def read(self):
        info = MemoryInfo()
        self.check(
            self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(info)),
            "NVML memory query",
        )
        return {
            "total_bytes": int(info.total),
            "free_bytes": int(info.free),
            "used_bytes": int(info.used),
        }

    def close(self):
        self.check(self.lib.nvmlShutdown(), "NVML shutdown")


def count(value):
    return type(value) is int and value >= 0


def sane_nvml(memory, expected_total):
    free, total, used = (memory[k] for k in ("free_bytes", "total_bytes", "used_bytes"))
    require(
        all(count(x) for x in (free, total, used)) and free + used == total,
        "Inconsistent NVML capacity accounting",
    )
    require(
        total == expected_total and MIN_A40_VISIBLE <= total <= MAX_A40_VISIBLE,
        "NVML capacity changed or falls outside the A40 profile",
    )


def sane_snapshot(row, runtime):
    cuda, nvml = row["cuda"], row["nvml"]
    visible = runtime["cuda_total_bytes"]
    keys = (
        "free_bytes",
        "total_bytes",
        "allocated_bytes",
        "reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    )
    require(
        all(count(cuda[k]) for k in keys), "Missing or invalid CUDA allocator counters"
    )
    require(
        cuda["total_bytes"] == visible and cuda["free_bytes"] <= visible,
        "Inconsistent CUDA capacity accounting",
    )
    require(
        cuda["allocated_bytes"]
        <= cuda["reserved_bytes"]
        <= visible - cuda["free_bytes"],
        "CUDA free, allocated and reserved bytes disagree",
    )
    require(
        cuda["allocated_bytes"]
        <= cuda["peak_allocated_bytes"]
        <= cuda["peak_reserved_bytes"]
        <= visible
        and cuda["reserved_bytes"] <= cuda["peak_reserved_bytes"],
        "Inconsistent CUDA peak accounting",
    )
    sane_nvml(nvml, runtime["nvml_total_bytes"])


def snapshot(device, runtime):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    row = {
        "cuda": {
            "free_bytes": free,
            "total_bytes": total,
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        "nvml": device.read(),
    }
    sane_snapshot(row, runtime)
    return row


def observe_device(device, stop, monitor, runtime):
    try:
        while not stop.is_set():
            sample = device.read()
            sane_nvml(sample, runtime["nvml_total_bytes"])
            monitor["peak_used_bytes"] = max(
                monitor["peak_used_bytes"], sample["used_bytes"]
            )
            monitor["count"] += 1
            stop.wait(0.1)
    except (OSError, RuntimeError, ValueError) as error:
        monitor["error"] = str(error)


def fixture_spec():
    return {
        "dtype": "float32",
        "training": {"shape": [N_TRAIN, FEATURE_DIM + 2], "seed": TRAIN_SEED},
        "evaluation": {"shape": [N_EVAL, FEATURE_DIM + 2], "seed": EVAL_SEED},
    }


def fixture(tiles, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(
        tiles, FEATURE_DIM + 2, generator=generator, dtype=torch.float32, device="cuda"
    )


def runtime_metadata(info, device, cuda_uuid):
    prop = torch.cuda.get_device_properties(0)
    _, total = torch.cuda.mem_get_info()
    allocator = torch.cuda.get_allocator_backend()
    require(allocator == "native", f"Unsupported allocator statistics: {allocator}")
    metadata = {
        "device": info["name"],
        "compute_capability": list(torch.cuda.get_device_capability()),
        "sm_count": prop.multi_processor_count,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "first_block_sdp_flags": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        },
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "allocator": allocator,
        "cuda_total_bytes": total,
        "cuda_property_total_bytes": info["cuda_total_bytes"],
        "nvml_total_bytes": device.read()["total_bytes"],
        "cuda_gpu_uuid": cuda_uuid,
        "nvml_gpu_uuid": device.uuid,
        "nvml_device": device.name,
        "nvml_full_device_proof": device.full_device_proof,
    }
    sane_runtime(metadata)
    return metadata


def sane_runtime(value):
    require(set(value) == set(PAIR_RUNTIME_KEYS), "Runtime metadata incomplete")
    require(
        value["device"] == value["nvml_device"] == "NVIDIA A40",
        "Wrong CUDA or NVML product",
    )
    require(
        value["nvml_full_device_proof"]
        in ("nvml_non_mig", "nvml_full_uuid_and_a40_product"),
        "No full A40 handle proof",
    )
    require(
        value["compute_capability"] == [8, 6]
        and count(value["sm_count"])
        and value["sm_count"] > 0,
        "Unexpected A40 CUDA architecture or SM count",
    )
    require(
        isinstance(value["torch"], str)
        and value["torch"]
        and isinstance(value["cuda"], str)
        and value["cuda"]
        and count(value["cudnn"])
        and value["cudnn"] > 0,
        "Missing runtime versions",
    )
    require(value["allocator"] == "native", "Non-native CUDA allocator")
    flags = value["first_block_sdp_flags"]
    require(
        set(flags) == {"flash", "efficient", "math", "cudnn"}
        and all(type(flag) is bool for flag in flags.values())
        and any(flags.values())
        and value["float32_matmul_precision"] in ("highest", "high", "medium"),
        "Missing first-block dispatch or float32 precision diagnostics",
    )
    require(
        value["cuda_gpu_uuid"]
        == value["nvml_gpu_uuid"]
        == "GPU-" + uuid_payload(value["cuda_gpu_uuid"]),
        "CUDA and NVML physical GPU identity disagree",
    )
    visible, props, nvml = (
        value[k]
        for k in ("cuda_total_bytes", "cuda_property_total_bytes", "nvml_total_bytes")
    )
    require(
        all(
            count(x) and MIN_A40_VISIBLE <= x <= MAX_A40_VISIBLE
            for x in (visible, props, nvml)
        ),
        "Implausible CUDA or NVML A40 capacities",
    )


def measure(mode, report):
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    info = probe_cuda()
    cuda_uuid = a40_cuda_uuid(info)
    device = FullA40Memory(cuda_uuid)
    stop = Event()
    monitor = {"peak_used_bytes": 0, "count": 0, "error": None}
    sampler = None
    try:
        runtime = runtime_metadata(info, device, cuda_uuid)
        report["runtime"] = runtime
        torch.cuda.reset_peak_memory_stats()
        phases = report["phases"]
        phases["pre_train"] = snapshot(device, runtime)
        sampler = Thread(
            target=observe_device, args=(device, stop, monitor, runtime), daemon=True
        )
        sampler.start()
        pool = SpatialTransformerMIL(
            2560, 224, 1.94, final_cls_query_only=(mode == "cls")
        ).cuda()
        head = nn.Linear(2560, 1).cuda()
        parameters = list(pool.parameters()) + list(head.parameters())
        optimizer = torch.optim.Adam(parameters)
        train = fixture(N_TRAIN, TRAIN_SEED)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            prediction = head(pool(train)[0])
            require(
                torch.isfinite(prediction).all().item(), "Nonfinite training output"
            )
            prediction.square().mean().backward()
            require(
                all(
                    p.grad is not None
                    and torch.linalg.vector_norm(p.grad).isfinite().item()
                    for p in parameters
                ),
                "Missing or nonfinite training gradient",
            )
            optimizer.step()
            report["completed_updates"] += 1
        phases["post_train"] = snapshot(device, runtime)
        del train, prediction
        optimizer.zero_grad(set_to_none=True)
        pool.eval()
        phases["pre_eval"] = snapshot(device, runtime)
        with torch.no_grad():
            prediction = head(pool(fixture(N_EVAL, EVAL_SEED))[0])
            require(
                torch.isfinite(prediction).all().item(), "Nonfinite evaluation output"
            )
        phases["post_eval"] = snapshot(device, runtime)
        report["completed_eval"] = True
    finally:
        stop.set()
        if sampler is not None:
            sampler.join()
        report["periodic_nvml"] = monitor
        device.close()


def corrected_measurements(report):
    runtime = report["runtime"]
    sane_runtime(runtime)
    require(
        report["fixtures"] == fixture_spec()
        and type(report["completed_updates"]) is int
        and report["completed_updates"] == 2
        and report["completed_eval"] is True,
        "Fixture lock or completion counters differ",
    )
    require(
        set(report["phases"]) == set(PHASES), "Missing or extra phase memory samples"
    )
    phases = [report["phases"][name] for name in PHASES]
    for phase in phases:
        sane_snapshot(phase, runtime)
    cuda_peaks = [phase["cuda"]["peak_reserved_bytes"] for phase in phases]
    alloc_peaks = [phase["cuda"]["peak_allocated_bytes"] for phase in phases]
    require(
        cuda_peaks == sorted(cuda_peaks) and alloc_peaks == sorted(alloc_peaks),
        "CUDA peak counters decreased between phases",
    )
    initial = phases[0]["cuda"]
    visible = runtime["cuda_total_bytes"]
    require(
        initial["allocated_bytes"]
        == initial["reserved_bytes"]
        == cuda_peaks[0]
        == alloc_peaks[0]
        == 0,
        "CUDA allocator was not fresh before the paired mode",
    )
    corrected = (
        visible - initial["free_bytes"] - initial["reserved_bytes"] + cuda_peaks[-1]
    )
    require(0 < corrected <= visible, "Corrected allocator peak is impossible")
    periodic = report["periodic_nvml"]
    require(
        periodic["error"] is None
        and count(periodic["count"])
        and periodic["count"] > 0
        and count(periodic["peak_used_bytes"])
        and 0 < periodic["peak_used_bytes"] <= runtime["nvml_total_bytes"],
        "Invalid or missing periodic NVML samples",
    )
    nvml_peak = max(
        periodic["peak_used_bytes"], *(phase["nvml"]["used_bytes"] for phase in phases)
    )
    return {
        "visible_cuda_bytes": visible,
        "corrected_allocator_peak_bytes": corrected,
        "nvml_device_peak_bytes": nvml_peak,
        "within_80_percent": corrected * 5 <= visible * 4
        and nvml_peak * 5 <= visible * 4,
    }


def run_mode(mode):
    report = {
        "mode": mode,
        "fixtures": fixture_spec(),
        "completed_updates": 0,
        "completed_eval": False,
        "phases": {},
    }
    start = perf_counter()
    try:
        measure(mode, report)
        report["measurement"] = corrected_measurements(report)
        report["status"] = "measured"
    except (
        OSError,
        RuntimeError,
        ValueError,
        AttributeError,
    ) as error:
        report["status"] = (
            "cuda_oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "invalid"
        )
        report["error_class"] = type(error).__name__
        report["diagnostic"] = (
            str(error).splitlines()[0][:400] if str(error).splitlines() else ""
        )
    report["wall_seconds"] = perf_counter() - start
    return report


def read_mode_receipt(path, mode, exit_code):
    require(exit_code == 0, f"{mode} child exited {exit_code}")
    report = json.loads(path.read_bytes())
    require(
        report["mode"] == mode and report["status"] == "measured",
        f"{mode} mode or measured status invalid",
    )
    measurement = corrected_measurements(report)
    require(
        report["measurement"] == measurement,
        f"{mode} stored and recomputed gate differ",
    )
    return report, measurement


def settle_pair(dense_path, dense_exit, cls_path, cls_exit):
    pair = {
        "mode": "pair",
        "dense_child_exit": dense_exit,
        "cls_child_exit": cls_exit,
        "passes_pair_gate": False,
    }
    try:
        dense, dense_measurement = read_mode_receipt(dense_path, "dense", dense_exit)
        cls, cls_measurement = read_mode_receipt(cls_path, "cls", cls_exit)
        require(
            dense["runtime"] == cls["runtime"],
            "Dense and CLS CUDA/NVML runtime or physical device differ",
        )
        pair.update(
            {
                "status": "measured_pair",
                "dense_measurement": dense_measurement,
                "cls_measurement": cls_measurement,
                "passes_pair_gate": cls_measurement["within_80_percent"],
                "cls_minus_dense_corrected_peak_bytes": (
                    cls_measurement["corrected_allocator_peak_bytes"]
                    - dense_measurement["corrected_allocator_peak_bytes"]
                ),
                "cls_minus_dense_nvml_peak_bytes": (
                    cls_measurement["nvml_device_peak_bytes"]
                    - dense_measurement["nvml_device_peak_bytes"]
                ),
            }
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        pair.update(
            {
                "status": "invalid_pair",
                "diagnostic": str(error)
                if type(error) is ValueError
                else type(error).__name__,
            }
        )
    return pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("dense")
    sub.add_parser("cls")
    pair = sub.add_parser("pair")
    pair.add_argument("dense_path", type=Path)
    pair.add_argument("dense_exit", type=int)
    pair.add_argument("cls_path", type=Path)
    pair.add_argument("cls_exit", type=int)
    args = parser.parse_args()
    if args.mode == "pair":
        report = settle_pair(
            args.dense_path, args.dense_exit, args.cls_path, args.cls_exit
        )
        success = report["passes_pair_gate"]
    else:
        report = run_mode(args.mode)
        success = report["status"] == "measured"
    print(json.dumps(report, sort_keys=True), flush=True)
    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()
