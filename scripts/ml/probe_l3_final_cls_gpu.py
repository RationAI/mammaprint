"""Measure matched synthetic L3 attention modes with per-instance CUDA/NVML validation."""

import argparse
import ctypes
import json
import subprocess
from itertools import takewhile
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from uuid import UUID

import torch
from torch import nn

from ml.models.aggregators.spatial_transformer import SpatialTransformerMIL
from scripts.ml.training_batch_resources import MemoryInfo, mig_child_uuid, probe_cuda


GIB = 2**30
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
    "cuda_reported_uuid",
    "explicit_mig_uuid",
    "identity_route",
    "cuda_instance_uuid",
    "nvml_instance_uuid",
    "nvml_parent_uuid",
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


def explicit_mig_assignment(info):
    assignments = set()
    for key in ("nvidia_visible_devices", "cuda_visible_devices"):
        tokens = [value.strip() for value in str(info.get(key, "")).split(",")]
        mig_tokens = [value for value in tokens if value.upper().startswith("MIG-")]
        if mig_tokens:
            require(len(tokens) == 1, "Ambiguous explicit MIG visibility assignment")
            assignments.add("MIG-" + uuid_payload(mig_tokens[0]))
    require(len(assignments) <= 1, "Explicit MIG visibility assignments disagree")
    return next(iter(assignments), None)


def unique_listed_child(reported_uuid):
    listing = subprocess.check_output(
        ["nvidia-smi", "-L"], timeout=5, stderr=subprocess.DEVNULL
    )
    require(len(listing) <= 65_536, "MIG device listing exceeds the lookup bound")
    text = listing.decode("ascii")
    parent = "GPU-" + reported_uuid
    lines = text.splitlines()
    headers = [
        i
        for i, line in enumerate(lines)
        if line.startswith("GPU ") and line.rstrip().endswith(f"(UUID: {parent})")
    ]
    require(len(headers) == 1, "CUDA parent is missing or ambiguous in MIG listing")
    section = takewhile(
        lambda line: not line.startswith("GPU "), lines[headers[0] + 1 :]
    )
    listed_children = [
        line.lstrip() for line in section if line.lstrip().startswith("MIG ")
    ]
    require(
        len(listed_children) == 1 and listed_children[0].startswith("MIG 2g.24gb "),
        "CUDA parent does not have one listed MIG 2g.24gb child",
    )
    child = mig_child_uuid(text, parent)
    require(child is not None, "CUDA parent has no uniquely listed MIG child")
    return "MIG-" + uuid_payload(child)


class MissingMigIdentityError(RuntimeError):
    pass


class StrictMigMemory:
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
        lib.nvmlDeviceGetMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(MemoryInfo),
        ]
        self.check(lib.nvmlInit_v2(), "NVML init")
        try:
            status = lib.nvmlDeviceGetHandleByUUID(
                expected.encode(), ctypes.byref(self.handle)
            )
            if status == 6:  # NVML_ERROR_NOT_FOUND
                raise MissingMigIdentityError("Exact candidate MIG UUID was not found")
            self.check(status, "Exact NVML MIG UUID lookup")
            mig = ctypes.c_uint()
            self.check(
                lib.nvmlDeviceIsMigDeviceHandle(self.handle, ctypes.byref(mig)),
                "NVML MIG handle verification",
            )
            require(mig.value == 1, "NVML handle is not a MIG instance")
            actual_uuid = self.read_uuid(self.handle)
            require(
                actual_uuid.upper().startswith("MIG-")
                and uuid_payload(actual_uuid) == uuid_payload(expected),
                "NVML handle belongs to a different CUDA instance",
            )
            self.uuid = expected
        except (OSError, RuntimeError, ValueError):
            self.close()
            raise

    @staticmethod
    def check(code, name):
        if code != 0:
            raise RuntimeError(f"{name} failed ({code})")

    def read_uuid(self, handle):
        buffer = ctypes.create_string_buffer(96)
        self.check(
            self.lib.nvmlDeviceGetUUID(handle, buffer, len(buffer)), "NVML UUID read"
        )
        return buffer.value.decode("ascii")

    def parent_uuid(self):
        lookup = self.lib.nvmlDeviceGetDeviceHandleFromMigDeviceHandle
        lookup.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        parent = ctypes.c_void_p()
        self.check(
            lookup(self.handle, ctypes.byref(parent)), "NVML MIG parent relation"
        )
        raw_uuid = self.read_uuid(parent)
        require(raw_uuid.upper().startswith("GPU-"), "NVML parent is not a GPU UUID")
        return "GPU-" + uuid_payload(raw_uuid)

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


def resolve_mig(info):
    reported = uuid_payload(info["cuda_uuid"])
    assignment = explicit_mig_assignment(info)
    direct = "MIG-" + reported
    expected = assignment or direct
    route = "direct_cuda_uuid"
    if assignment is not None and assignment != direct:
        route = "explicit_mig_parent_verified"
    try:
        device = StrictMigMemory(expected)
    except MissingMigIdentityError:
        if assignment is not None:
            raise
        expected = unique_listed_child(reported)
        route = "unique_listed_mig_parent_verified"
        device = StrictMigMemory(expected)
    parent = None
    try:
        if route != "direct_cuda_uuid":
            parent = device.parent_uuid()
            require(
                parent == "GPU-" + reported,
                "NVML MIG child belongs to a different CUDA parent",
            )
    except (OSError, RuntimeError, ValueError, AttributeError):
        device.close()
        raise
    return device, {
        "cuda_reported_uuid": reported,
        "explicit_mig_uuid": assignment,
        "identity_route": route,
        "cuda_instance_uuid": expected,
        "nvml_instance_uuid": device.uuid,
        "nvml_parent_uuid": parent,
    }


def count(value):
    return type(value) is int and value >= 0


def sane_nvml(memory, expected_total):
    free, total, used = (memory[k] for k in ("free_bytes", "total_bytes", "used_bytes"))
    require(
        all(count(x) for x in (free, total, used)) and free + used == total,
        "Inconsistent NVML capacity accounting",
    )
    require(
        total == expected_total and 20 * GIB <= total <= 24 * GIB,
        "NVML MIG capacity changed or falls outside the profile",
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


def runtime_metadata(info, device, identity):
    require(
        info["count"] == 1
        and "H100 NVL" in info["name"]
        and "MIG 2g.24gb" in info["name"],
        "CUDA device is not one H100 NVL MIG 2g.24gb",
    )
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
        **identity,
    }
    sane_runtime(metadata)
    return metadata


def sane_runtime(value):
    require(set(value) == set(PAIR_RUNTIME_KEYS), "Runtime metadata incomplete")
    require(
        isinstance(value["device"], str)
        and "H100 NVL" in value["device"]
        and "MIG 2g.24gb" in value["device"],
        "Wrong GPU product or MIG profile",
    )
    require(
        value["compute_capability"] == [9, 0]
        and count(value["sm_count"])
        and value["sm_count"] > 0,
        "Unexpected CUDA architecture or SM count",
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
        value["cuda_instance_uuid"] == value["nvml_instance_uuid"]
        and value["cuda_instance_uuid"]
        == "MIG-" + uuid_payload(value["cuda_instance_uuid"]),
        "CUDA and NVML identities disagree",
    )
    report_uuid = value["cuda_reported_uuid"]
    instance = value["cuda_instance_uuid"]
    assignment = value["explicit_mig_uuid"]
    route = value["identity_route"]
    parent = value["nvml_parent_uuid"]
    require(report_uuid == uuid_payload(report_uuid), "Unusable reported CUDA UUID")
    if route == "direct_cuda_uuid":
        require(
            instance == "MIG-" + report_uuid
            and assignment in (None, instance)
            and parent is None,
            "Missing direct CUDA child proof",
        )
    else:
        require(
            parent == "GPU-" + report_uuid and instance != "MIG-" + report_uuid,
            "Missing NVML child-to-CUDA-parent proof",
        )
        require(
            (route == "explicit_mig_parent_verified" and assignment == instance)
            or (route == "unique_listed_mig_parent_verified" and assignment is None),
            "Missing explicit or unambiguous listed MIG child proof",
        )
    visible, props, nvml = (
        value[k]
        for k in ("cuda_total_bytes", "cuda_property_total_bytes", "nvml_total_bytes")
    )
    require(
        all(count(x) and 20 * GIB <= x <= 24 * GIB for x in (visible, props, nvml)),
        "Implausible CUDA or NVML profile capacities",
    )


def measure(mode, report):
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    info = probe_cuda()
    device, identity = resolve_mig(info)
    stop = Event()
    monitor = {"peak_used_bytes": 0, "count": 0, "error": None}
    sampler = None
    try:
        runtime = runtime_metadata(info, device, identity)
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
        "nvml_instance_peak_bytes": nvml_peak,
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
        subprocess.SubprocessError,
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
            "Dense and CLS CUDA/NVML runtime or instance differ",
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
                    cls_measurement["nvml_instance_peak_bytes"]
                    - dense_measurement["nvml_instance_peak_bytes"]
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
