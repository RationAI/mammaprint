import copy
import ctypes
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from scripts.ml import probe_l3_final_cls_a40 as worker
from scripts.ml import render_l3_final_cls_a40_probe as renderer


GIB = 2**30
GPU = "GPU-00000000-0000-0000-0000-000000000001"
OTHER = "GPU-00000000-0000-0000-0000-000000000002"


def receipt(mode, reserved, used):
    runtime = {
        "device": "NVIDIA A40",
        "compute_capability": [8, 6],
        "sm_count": 84,
        "torch": "2.11.0+cu130",
        "cuda": "13.0",
        "cudnn": 91200,
        "allocator": "native",
        "first_block_sdp_flags": dict.fromkeys(
            ("flash", "efficient", "math", "cudnn"), True
        ),
        "float32_matmul_precision": "highest",
        "cuda_total_bytes": 45 * GIB,
        "cuda_property_total_bytes": 46 * GIB,
        "nvml_total_bytes": 48 * GIB,
        "cuda_gpu_uuid": GPU,
        "nvml_gpu_uuid": GPU,
        "nvml_device": "NVIDIA A40",
        "nvml_full_device_proof": "nvml_non_mig",
    }
    phases = {}
    for i, phase in enumerate(worker.PHASES):
        current = reserved * GIB if i else 0
        used_bytes = used * GIB if i else GIB
        phases[phase] = {
            "cuda": {
                "free_bytes": 45 * GIB - GIB // 4 - current,
                "total_bytes": 45 * GIB,
                "allocated_bytes": current // 2,
                "reserved_bytes": current,
                "peak_allocated_bytes": current // 2,
                "peak_reserved_bytes": current,
            },
            "nvml": {
                "total_bytes": 48 * GIB,
                "free_bytes": 48 * GIB - used_bytes,
                "used_bytes": used_bytes,
            },
        }
    result = {
        "mode": mode,
        "status": "measured",
        "fixtures": worker.fixture_spec(),
        "completed_updates": 2,
        "completed_eval": True,
        "runtime": runtime,
        "phases": phases,
        "periodic_nvml": {"count": 10, "error": None, "peak_used_bytes": used * GIB},
    }
    result["measurement"] = worker.corrected_measurements(result)
    return result


class A40Tests(unittest.TestCase):
    def test_exact_single_cuda_a40(self):
        info = {
            "count": 1,
            "name": "NVIDIA A40",
            "cuda_uuid": GPU.removeprefix("GPU-"),
            "nvidia_visible_devices": GPU,
            "cuda_visible_devices": "0",
        }
        self.assertEqual(worker.a40_cuda_uuid(info), GPU)
        for changes in (
            {"count": 2},
            {"name": "NVIDIA A100"},
            {"cuda_uuid": None},
            {"cuda_uuid": "MIG-" + GPU.removeprefix("GPU-")},
            {"cuda_visible_devices": OTHER},
            {"nvidia_visible_devices": f"{GPU},{OTHER}"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                worker.a40_cuda_uuid(info | changes)

    def test_nvml_identity_rejects_mig_errors_or_mismatch(self):
        for status, mig, uuid, product, accepted in (
            (0, 0, GPU, "NVIDIA A40", "nvml_non_mig"),
            (3, 0, GPU, "NVIDIA A40", "nvml_full_uuid_and_a40_product"),
            (0, 1, GPU, "NVIDIA A40", None),
            (3, 0, OTHER, "NVIDIA A40", None),
            (3, 0, GPU, "NVIDIA A100", None),
            (4, 0, GPU, "NVIDIA A40", None),
        ):
            with self.subTest(status=status, mig=mig, uuid=uuid, product=product):
                nvml = Mock()
                nvml.nvmlInit_v2.return_value = nvml.nvmlShutdown.return_value = 0

                def handle(identifier, result):
                    self.assertEqual(identifier, GPU.encode())
                    result._obj.value = 73
                    return 0

                def is_mig(handle, result, mig=mig, status=status):
                    self.assertEqual(handle.value, 73)
                    result._obj.value = mig
                    return status

                def transmit(value):
                    def get(handle, buffer, _length):
                        self.assertEqual(handle.value, 73)
                        ctypes.memmove(buffer, value.encode() + b"\0", len(value) + 1)
                        return 0

                    return get

                nvml.nvmlDeviceGetHandleByUUID.side_effect = handle
                nvml.nvmlDeviceIsMigDeviceHandle.side_effect = is_mig
                nvml.nvmlDeviceGetUUID.side_effect = transmit(uuid)
                nvml.nvmlDeviceGetName.side_effect = transmit(product)
                with patch.object(worker.ctypes, "CDLL", return_value=nvml):
                    if accepted:
                        meter = worker.FullA40Memory(GPU)
                        self.assertEqual(meter.uuid, GPU)
                        self.assertEqual(meter.full_device_proof, accepted)
                        meter.close()
                    else:
                        with self.assertRaises((ValueError, RuntimeError)):
                            worker.FullA40Memory(GPU)
                nvml.nvmlShutdown.assert_called_once()

    def settle(self, dense, cls, *, dense_exit=0):
        with TemporaryDirectory() as work:
            dense_path = Path(work) / "dense.json"
            cls_path = Path(work) / "cls.json"
            dense_path.write_text(json.dumps(dense))
            cls_path.write_text(json.dumps(cls))
            return worker.settle_pair(dense_path, dense_exit, cls_path, 0)

    def test_pair_uses_two_counters_and_exact_cuda_denominator(self):
        dense = receipt("dense", 40, 42)
        cls = receipt("cls", 30, 36)
        result = self.settle(dense, cls)
        self.assertTrue(result["passes_pair_gate"])
        self.assertFalse(result["dense_measurement"]["within_80_percent"])
        self.assertEqual(result["cls_minus_dense_corrected_peak_bytes"], -10 * GIB)
        self.assertEqual(result["cls_minus_dense_nvml_peak_bytes"], -6 * GIB)
        cls["periodic_nvml"]["peak_used_bytes"] += 1
        cls["measurement"] = worker.corrected_measurements(cls)
        self.assertFalse(self.settle(dense, cls)["passes_pair_gate"])
        self.assertFalse(self.settle(dense, receipt("cls", 36, 35))["passes_pair_gate"])

    def test_pair_fails_closed_for_invalid_or_different_device(self):
        dense = receipt("dense", 40, 42)
        cls = receipt("cls", 30, 36)
        self.assertEqual(
            self.settle(dense, cls, dense_exit=124)["status"], "invalid_pair"
        )
        for changed in (
            {"cuda_gpu_uuid": OTHER, "nvml_gpu_uuid": OTHER},
            {"torch": "2.12.0"},
            {"allocator": "cudaMallocAsync"},
            {"nvml_total_bytes": 80 * GIB},
            {"nvml_full_device_proof": "unchecked"},
        ):
            invalid = copy.deepcopy(cls)
            invalid["runtime"].update(changed)
            self.assertEqual(self.settle(dense, invalid)["status"], "invalid_pair")

    def test_exact_manifest_preserves_every_other_field(self):
        original = renderer.TEMPLATE.read_bytes()
        manifest = renderer.render(original, renderer.WORKER.read_bytes())
        baseline = json.loads(original)
        self.assertEqual(manifest["metadata"]["name"], renderer.JOB_NAME)
        spec = manifest["spec"]["template"]["spec"]
        original_spec = baseline["spec"]["template"]["spec"]
        self.assertEqual(spec.pop("nodeSelector"), renderer.SELECTOR)
        self.assertNotIn("nodeSelector", original_spec)
        for key in ("requests", "limits"):
            self.assertEqual(
                spec["containers"][0]["resources"][key].pop("nvidia.com/gpu"), "1"
            )
            original_spec["containers"][0]["resources"][key].pop(
                "nvidia.com/mig-2g.24gb"
            )
        prefix = "mammaprint.rationai.org/"
        for job in (manifest, baseline):
            job["metadata"].pop("name")
            job["metadata"]["annotations"].pop(prefix + "e524-worker-sha256")
            job["metadata"]["annotations"].pop(prefix + "gpu-profile", None)
            job["spec"]["template"]["metadata"]["labels"].pop("app")
            del job["spec"]["template"]["spec"]["containers"][0]["args"][-2:]
        self.assertEqual(manifest, baseline)


if __name__ == "__main__":
    unittest.main()
