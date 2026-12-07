import copy
import ctypes
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from scripts.ml import probe_l3_final_cls_gpu as worker


MIB = 2**20
GIB = 2**30
INSTANCE = "MIG-44a063d3-326d-4c64-bd92-a7efbbbe77ef"
OTHER = "MIG-1980d83a-309a-420a-af41-8de6bd1b310d"
PARENT = "GPU-e28e48b9-fe0c-4809-8a3c-ee4c4a8f3d9b"


def valid_runtime():
    return {
        "device": "NVIDIA H100 NVL MIG 2g.24gb",
        "compute_capability": [9, 0],
        "sm_count": 32,
        "torch": "2.11.0+cu130",
        "cuda": "13.0",
        "cudnn": 91200,
        "allocator": "native",
        "first_block_sdp_flags": {
            "flash": True,
            "efficient": True,
            "math": True,
            "cudnn": True,
        },
        "float32_matmul_precision": "highest",
        "cuda_total_bytes": 23_219_666_944,
        "cuda_property_total_bytes": 24 * GIB,
        "cuda_reported_uuid": INSTANCE.removeprefix("MIG-"),
        "explicit_mig_uuid": None,
        "identity_route": "direct_cuda_uuid",
        "cuda_instance_uuid": INSTANCE,
        "nvml_instance_uuid": INSTANCE,
        "nvml_parent_uuid": None,
        "nvml_total_bytes": 24 * GIB,
    }


def phases(peak_mb, nvml_peak_mb):
    runtime = valid_runtime()
    state = []
    for i, current in enumerate((0, peak_mb, peak_mb, peak_mb)):
        peak = current * MIB
        nvml_used = (500 if i == 0 else nvml_peak_mb) * MIB
        state.append(
            {
                "cuda": {
                    "free_bytes": runtime["cuda_total_bytes"] - peak - 384 * MIB,
                    "total_bytes": runtime["cuda_total_bytes"],
                    "allocated_bytes": peak // 2,
                    "reserved_bytes": peak,
                    "peak_allocated_bytes": peak // 2,
                    "peak_reserved_bytes": peak,
                },
                "nvml": {
                    "total_bytes": runtime["nvml_total_bytes"],
                    "free_bytes": runtime["nvml_total_bytes"] - nvml_used,
                    "used_bytes": nvml_used,
                },
            }
        )
    return dict(zip(worker.PHASES, state, strict=True))


def measured(mode, peak_mb, nvml_peak_mb):
    data = {
        "mode": mode,
        "fixtures": worker.fixture_spec(),
        "status": "measured",
        "completed_updates": 2,
        "completed_eval": True,
        "runtime": valid_runtime(),
        "phases": phases(peak_mb, nvml_peak_mb),
        "periodic_nvml": {
            "count": 15,
            "error": None,
            "peak_used_bytes": (nvml_peak_mb - 100) * MIB,
        },
    }
    data["measurement"] = worker.corrected_measurements(data)
    return data


class StrictPairTests(unittest.TestCase):
    def enter(self, dense, cls, dense_exit=0, cls_exit=0):
        with TemporaryDirectory() as work:
            lp = Path(work) / "dense.json"
            rp = Path(work) / "cls.json"
            if dense is not None:
                lp.write_text(json.dumps(dense))
            if cls is not None:
                rp.write_text(json.dumps(cls))
            return worker.settle_pair(lp, dense_exit, rp, cls_exit)

    def setUp(self):
        self.dense = measured("dense", 21_000, 21_350)
        self.cls = measured("cls", 17_200, 17_480)

    def test_dense_can_exceed_gate_while_pair_passes(self):
        result = self.enter(self.dense, self.cls)
        self.assertTrue(result["passes_pair_gate"])
        self.assertFalse(result["dense_measurement"]["within_80_percent"])
        self.assertEqual(result["cls_minus_dense_corrected_peak_bytes"], -3800 * MIB)

    def test_invalid_or_timed_out_dense_cannot_promote_candidate(self):
        self.assertEqual(
            self.enter(self.dense, self.cls, dense_exit=124)["status"], "invalid_pair"
        )
        self.assertEqual(self.enter(None, self.cls)["status"], "invalid_pair")
        self.dense["status"] = "cuda_oom"
        self.assertEqual(self.enter(self.dense, self.cls)["status"], "invalid_pair")

    def test_either_candidate_peak_can_fail_gate(self):
        for reserved, nvml in ((18_100, 17_480), (17_200, 18_100)):
            with self.subTest(reserved=reserved, nvml=nvml):
                result = self.enter(self.dense, measured("cls", reserved, nvml))
                self.assertEqual(result["status"], "measured_pair")
                self.assertFalse(result["passes_pair_gate"])

    def test_periodic_peak_enforced_even_when_boundaries_fit(self):
        self.cls["periodic_nvml"]["peak_used_bytes"] = 18_100 * MIB
        self.cls["measurement"] = worker.corrected_measurements(self.cls)
        self.assertFalse(self.enter(self.dense, self.cls)["passes_pair_gate"])

    def test_missing_invalid_or_negative_telemetry_fails_closed(self):
        examples = [
            ("periodic_nvml", "count", 0),
            ("periodic_nvml", "error", "NVML error"),
            ("periodic_nvml", "peak_used_bytes", -1),
            ("runtime", "allocator", "cudaMallocAsync"),
            ("runtime", "device", "NVIDIA H100"),
            ("runtime", "cuda_total_bytes", 90 * GIB),
            ("runtime", "float32_matmul_precision", "unknown"),
            ("runtime", "nvml_instance_uuid", OTHER),
        ]
        for group, key, value in examples:
            with self.subTest(group=group, key=key):
                invalid = copy.deepcopy(self.cls)
                invalid[group][key] = value
                self.assertEqual(
                    self.enter(self.dense, invalid)["status"], "invalid_pair"
                )
        self.cls["phases"]["pre_train"]["cuda"]["free_bytes"] = 30 * GIB
        self.assertEqual(self.enter(self.dense, self.cls)["status"], "invalid_pair")

    def test_mismatch_between_otherwise_valid_receipts_fails_closed(self):
        for changes in (
            {"torch": "2.12"},
            {"cuda": "13.1"},
            {"cudnn": 91000},
            {"sm_count": 30},
            {
                "first_block_sdp_flags": {
                    "flash": False,
                    "efficient": True,
                    "math": True,
                    "cudnn": True,
                }
            },
            {
                "cuda_reported_uuid": OTHER.removeprefix("MIG-"),
                "cuda_instance_uuid": OTHER,
                "nvml_instance_uuid": OTHER,
            },
        ):
            with self.subTest(changes=changes):
                changed = copy.deepcopy(self.cls)
                changed["runtime"].update(changes)
                changed["measurement"] = worker.corrected_measurements(changed)
                result = self.enter(self.dense, changed)
                self.assertEqual(result["status"], "invalid_pair")
                self.assertIn("runtime or instance differ", result["diagnostic"])

    def test_runtime_shape_seed_completion_and_phase_requirements_rechecked(self):
        for defect in (
            "shape",
            "seed",
            "updates",
            "eval",
            "phase",
            "decreasing_peak",
            "stored_gate",
        ):
            with self.subTest(defect=defect):
                bad = copy.deepcopy(self.cls)
                if defect == "shape":
                    bad["fixtures"]["training"]["shape"][0] -= 1
                if defect == "seed":
                    bad["fixtures"]["evaluation"]["seed"] += 1
                if defect == "updates":
                    bad["completed_updates"] = True
                if defect == "eval":
                    bad["completed_eval"] = False
                if defect == "phase":
                    del bad["phases"]["pre_eval"]
                if defect == "decreasing_peak":
                    bad["phases"]["post_train"]["cuda"]["peak_reserved_bytes"] += (
                        100 * MIB
                    )
                if defect == "stored_gate":
                    bad["measurement"]["within_80_percent"] = False
                self.assertEqual(self.enter(self.dense, bad)["status"], "invalid_pair")

    def test_exact_gate_boundary(self):
        runtime = self.cls["runtime"]
        exact = runtime["cuda_total_bytes"] * 4 // 5
        profile_total = runtime["nvml_total_bytes"]
        self.cls["phases"]["post_eval"]["nvml"] = {
            "total_bytes": profile_total,
            "free_bytes": profile_total - exact,
            "used_bytes": exact,
        }
        self.assertTrue(worker.corrected_measurements(self.cls)["within_80_percent"])
        sample = self.cls["phases"]["post_eval"]["nvml"]
        sample["used_bytes"] += 1
        sample["free_bytes"] -= 1
        self.assertFalse(worker.corrected_measurements(self.cls)["within_80_percent"])

    def test_fixture_calls_use_independent_cuda_generators(self):
        generated = []

        class FakeGenerator:
            def __init__(self, *, device):
                self.device = device
                generated.append(self)

            def manual_seed(self, seed):
                self.seed = seed
                return self

        with (
            patch.object(worker.torch, "Generator", FakeGenerator),
            patch.object(worker.torch, "randn") as random,
        ):
            worker.fixture(worker.N_TRAIN, worker.TRAIN_SEED)
            worker.fixture(worker.N_EVAL, worker.EVAL_SEED)
            self.assertEqual(
                [(g.device, g.seed) for g in generated], [("cuda", 0), ("cuda", 1)]
            )
            self.assertEqual(
                [call.args for call in random.call_args_list],
                [(10766, 2562), (7617, 2562)],
            )
            self.assertIs(random.call_args_list[0].kwargs["generator"], generated[0])
            self.assertIs(random.call_args_list[1].kwargs["generator"], generated[1])

    def test_cuda_uuid_visibility_and_mig_handle_are_strict(self):
        with self.assertRaises(ValueError):
            worker.explicit_mig_assignment(
                {"cuda_visible_devices": INSTANCE, "nvidia_visible_devices": OTHER}
            )
        with self.assertRaises(ValueError):
            worker.resolve_mig({"cuda_uuid": ""})
        for mig, actual, success in (
            (1, INSTANCE, True),
            (0, INSTANCE, False),
            (1, OTHER, False),
            (1, INSTANCE.replace("MIG-", "GPU-"), False),
        ):
            with self.subTest(mig=mig, actual=actual):
                lib = Mock()
                lib.nvmlInit_v2.return_value = lib.nvmlShutdown.return_value = 0

                def handle(identifier, result):
                    self.assertEqual(identifier, INSTANCE.encode())
                    result._obj.value = 73
                    return 0

                def mig_identity(_handle, result, mig=mig):
                    result._obj.value = mig
                    return 0

                def identity(_handle, result, size, actual=actual):
                    ctypes.memmove(result, actual.encode() + b"\0", len(actual) + 1)
                    return 0

                lib.nvmlDeviceGetHandleByUUID.side_effect = handle
                lib.nvmlDeviceIsMigDeviceHandle.side_effect = mig_identity
                lib.nvmlDeviceGetUUID.side_effect = identity
                with patch.object(worker.ctypes, "CDLL", return_value=lib):
                    if success:
                        device = worker.StrictMigMemory(INSTANCE)
                        self.assertEqual(device.uuid, INSTANCE)
                        device.close()
                    else:
                        with self.assertRaises(ValueError):
                            worker.StrictMigMemory(INSTANCE)
                    self.assertEqual(lib.nvmlDeviceGetHandleByUUID.call_count, 1)
                    lib.nvmlShutdown.assert_called_once()

    def test_explicit_parent_proof_and_conflicts(self):
        device = Mock(uuid=INSTANCE, **{"parent_uuid.return_value": PARENT})
        with patch.object(
            worker, "StrictMigMemory", return_value=device
        ) as open_device:
            _, evidence = worker.resolve_mig(
                {"cuda_uuid": PARENT, "nvidia_visible_devices": INSTANCE}
            )
            open_device.assert_called_once_with(INSTANCE)
            device.parent_uuid.assert_called_once()
            self.assertEqual(evidence["identity_route"], "explicit_mig_parent_verified")
            self.assertEqual(evidence["nvml_parent_uuid"], PARENT)
            runtime = valid_runtime() | evidence
            worker.sane_runtime(runtime)
            runtime["nvml_parent_uuid"] = "GPU-" + OTHER.removeprefix("MIG-")
            with self.assertRaises(ValueError):
                worker.sane_runtime(runtime)
        for invalid_parent in ("GPU-" + OTHER.removeprefix("MIG-"), None):
            with self.subTest(invalid_parent=invalid_parent):
                device = Mock(
                    uuid=INSTANCE, **{"parent_uuid.return_value": invalid_parent}
                )
                with (
                    patch.object(worker, "StrictMigMemory", return_value=device),
                    self.assertRaises(ValueError),
                ):
                    worker.resolve_mig(
                        {"cuda_uuid": PARENT, "nvidia_visible_devices": INSTANCE}
                    )
                device.close.assert_called_once()

    def test_direct_and_unique_listed_child_routes(self):
        device = Mock(uuid=INSTANCE, **{"parent_uuid.return_value": PARENT})
        with patch.object(
            worker, "StrictMigMemory", return_value=device
        ) as open_device:
            _, evidence = worker.resolve_mig(
                {"cuda_uuid": INSTANCE.removeprefix("MIG-")}
            )
            open_device.assert_called_once_with(INSTANCE)
            self.assertEqual(evidence["identity_route"], "direct_cuda_uuid")
            device.parent_uuid.assert_not_called()
        one = f"GPU 0: NVIDIA H100 NVL (UUID: {PARENT})\n  MIG 2g.24gb Device 0: (UUID: {INSTANCE})\n"
        two = one + f"  MIG 2g.24gb Device 1: (UUID: {OTHER})\n"
        with (
            patch.object(
                worker,
                "StrictMigMemory",
                side_effect=[worker.MissingMigIdentityError(), device],
            ),
            patch.object(
                worker.subprocess, "check_output", return_value=one.encode()
            ) as listing,
        ):
            _, evidence = worker.resolve_mig({"cuda_uuid": PARENT})
            self.assertEqual(
                evidence["identity_route"], "unique_listed_mig_parent_verified"
            )
            self.assertEqual(listing.call_args.kwargs["timeout"], 5)
            device.parent_uuid.assert_called_once()
        for ambiguous in (
            two,
            "",
            one + ("x" * 65_537),
            one + "  MIG 2g.24gb Device 1\n",
        ):
            with (
                self.subTest(ambiguous_size=len(ambiguous)),
                patch.object(
                    worker,
                    "StrictMigMemory",
                    side_effect=worker.MissingMigIdentityError(),
                ),
                patch.object(
                    worker.subprocess,
                    "check_output",
                    return_value=ambiguous.encode(),
                ),
                self.assertRaises(ValueError),
            ):
                worker.resolve_mig({"cuda_uuid": PARENT})

    def test_nvml_parent_lookup_uses_the_verified_mig_handle(self):
        device = worker.StrictMigMemory.__new__(worker.StrictMigMemory)
        device.handle = ctypes.c_void_p(73)
        device.lib = Mock()

        def parent_lookup(handle, result):
            self.assertEqual(handle.value, 73)
            result._obj.value = 74
            return 0

        def parent_identity(handle, result, _size):
            self.assertEqual(handle.value, 74)
            ctypes.memmove(result, PARENT.encode() + b"\0", len(PARENT) + 1)
            return 0

        device.lib.nvmlDeviceGetDeviceHandleFromMigDeviceHandle.side_effect = (
            parent_lookup
        )
        device.lib.nvmlDeviceGetUUID.side_effect = parent_identity
        self.assertEqual(device.parent_uuid(), PARENT)

    def test_prior_cuda_visibility_with_nominal_nvml_capacity(self):
        self.assertEqual(self.cls["runtime"]["cuda_total_bytes"], 23_219_666_944)
        self.assertEqual(self.cls["runtime"]["nvml_total_bytes"], 24 * GIB)
        self.assertTrue(self.enter(self.dense, self.cls)["passes_pair_gate"])


if __name__ == "__main__":
    unittest.main()
