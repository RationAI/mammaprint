"""Frozen BEETLE fold-0 CPU inference of a registered central 448 px square."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


FORK = "nnUNet-for-pathology-92cf757fac30a0e73a7a5f7caa5cd58bd08a4660"
AUTHOR = "beetle-369da870702f5e3d47736ac37ce2879499bb0501/code/inference.py"
TRAINER = "nnUNetTrainer_WSD_wei_i0_nnunet_aug_json"
CHECKPOINT_SHA256 = "6c26c7302eb126f89ef5dcf7a0c8228305457e9e014d6fc9b3f318c38197838e"
RUNTIME_LABELS = {
    "background": 0,
    "other": 1,
    "non-invasive epithelium": 2,
    "invasive epithelium": 3,
    "necrosis": 4,
}
PATCH = (512, 512)
CONTEXTS = (1344, 2688)
CORE = 448
SPACING_UM = 0.5
PROBABILITY_ATOL = 1.2e-7


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(path: Path, expected: str) -> Path:
    if sha(path) != expected:
        raise ValueError(f"{path.name} differs from its fixed sha256")
    return path


def author_function(
    path: Path, name: str, namespace: dict[str, Any], owner: str | None = None
):
    """Reuse a pinned author function without running its top-level CLI."""
    parsed = ast.parse(path.read_bytes(), filename=str(path))
    target = parsed
    if owner is not None:
        (target,) = (
            node
            for node in parsed.body
            if isinstance(node, ast.ClassDef) and node.name == owner
        )
    (function,) = (
        node
        for node in target.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    function.decorator_list = []
    code = compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec")
    compiled_scope = dict(namespace)
    exec(code, compiled_scope)
    return compiled_scope[name]


def load_verified_checkpoint(path: Path):
    # Same narrow NumPy compatibility allowlist as the already verified CPU
    # adapter. No generic pickle fallback or arbitrary globals.
    numpy_symbols = {
        "numpy.core.multiarray.scalar": np._core.multiarray.scalar,
        "numpy._core.multiarray.scalar": np._core.multiarray.scalar,
        "numpy.core.multiarray._reconstruct": np._core.multiarray._reconstruct,
        "numpy._core.multiarray._reconstruct": np._core.multiarray._reconstruct,
        "numpy.dtype": np.dtype,
        "numpy.ndarray": np.ndarray,
    }
    numpy_dtypes = {
        "numpy.dtypes.Float64DType": type(np.dtype("float64")),
        "numpy.dtypes.Float32DType": type(np.dtype("float32")),
        "numpy.dtypes.Int64DType": type(np.dtype("int64")),
        "numpy.dtypes.Int32DType": type(np.dtype("int32")),
        "numpy.dtypes.BoolDType": type(np.dtype("bool")),
    }
    declared = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    symbols = numpy_symbols | numpy_dtypes
    if declared - symbols.keys():
        raise ValueError(
            "Frozen checkpoint contains an unrecognized serialization global"
        )
    safe = [(symbols[name], name) for name in sorted(declared)] + list(
        numpy_dtypes.values()
    )
    with torch.serialization.safe_globals(safe):
        return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


@dataclass(frozen=True)
class Prediction:
    logits: np.ndarray
    probabilities: np.ndarray
    labels: np.ndarray
    center_xyxy: tuple[int, int, int, int]
    windows: int
    full_windows: int
    seconds: float


class BeetleROI:
    """Load BEETLE fold 0 once and score independent contexts."""

    def __init__(self, preflight_root: Path, threads: int = 4):
        preflight = Path(preflight_root).resolve()
        fork = preflight / FORK
        author = verified(
            preflight / AUTHOR,
            "dee4631759b31403def2e8002ea4ca85f513e283ec53a3d1f83056dbf1b91db8",
        )
        verified(
            fork / "nnunetv2/inference/predict_from_raw_data.py",
            "0060a6e58423b1272dede36d16e90341d18510ad352bec6878403723a5044148",
        )
        verified(
            fork / "nnunetv2/inference/sliding_window_prediction.py",
            "934c10443a0ce77bfbfd0914c5d7e0179c0b6b9a399acd735b5bb0e5fbfaae28",
        )
        sys.path[:0] = [str(preflight / "vendor"), str(fork)]
        for key, path in (
            ("nnUNet_raw", "raw-unused"),
            ("nnUNet_preprocessed", "preprocessed-unused"),
            ("nnUNet_results", "results-unused"),
        ):
            os.environ.setdefault(key, str(preflight / path))
        if os.environ.get("nnUNet_compile", "").lower() in {"true", "1", "t"}:  # noqa: SIM112
            raise ValueError("Pinned CPU parity requires uncompiled BEETLE execution")
        if not (1 <= threads <= 4):
            raise ValueError("Use one to four CPU threads")
        torch.set_num_threads(threads)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)

        import nnunetv2
        from acvl_utils.cropping_and_padding.padding import pad_nd_image
        from dynamic_network_architectures.architectures.unet import (
            PlainConvUNet,
            ResidualEncoderUNet,
        )
        from dynamic_network_architectures.building_blocks.helper import (
            convert_dim_to_conv_op,
            get_matching_batchnorm,
        )
        from dynamic_network_architectures.initialization.weight_init import (
            init_last_bn_before_add_to_0,
        )
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        from nnunetv2.inference.sliding_window_prediction import compute_gaussian
        from nnunetv2.utilities.label_handling.label_handling import (
            determine_num_input_channels,
        )
        from nnunetv2.utilities.network_initialization import InitWeights_He
        from nnunetv2.utilities.plans_handling.plans_handler import (
            ConfigurationManager,
            PlansManager,
        )
        from torch import nn

        if not Path(nnunetv2.__file__).resolve().is_relative_to(fork):
            raise ValueError("A different nnUNet package is already imported")
        (model,) = (preflight / "model").iterdir()
        checkpoint_path = verified(
            model / "fold_0/checkpoint_best.pth", CHECKPOINT_SHA256
        )
        plans = json.loads(
            verified(
                model / "plans.json",
                "417da8bd558718e1dbe3bdb34efcfd8647735a09cb0fcb0abe3e4cfbe90b6288",
            ).read_bytes()
        )
        dataset = json.loads(
            verified(
                model / "dataset.json",
                "dd7baa74445cefba1ac66ccdef9059bbe1c5f8eff93f34cb49f49355a2f27d9b",
            ).read_bytes()
        )
        if dataset["spacing"] != SPACING_UM or dataset["labels"] != {
            "unannotated": 0,
            **{name: value for name, value in RUNTIME_LABELS.items() if value},
        }:
            raise ValueError("Released label or spacing metadata changed")
        checkpoint = load_verified_checkpoint(checkpoint_path)
        data = checkpoint["init_args"]["dataset_json"]
        if checkpoint["trainer_name"] != TRAINER or data["labels"] != RUNTIME_LABELS:
            raise ValueError("Unexpected frozen trainer or runtime label order")
        if (
            checkpoint["init_args"]["configuration"] != "2d"
            or checkpoint.get("inference_allowed_mirroring_axes") is not None
        ):
            raise ValueError("Unexpected frozen configuration or mirroring axes")
        weights = checkpoint["network_weights"]
        del checkpoint
        if any(
            value.dtype != torch.float32
            for value in weights.values()
            if value.is_floating_point()
        ):
            raise ValueError("Expected author FP32 floating parameters")
        manager = PlansManager(plans)
        config = manager.get_configuration("2d")
        if tuple(config.patch_size) != PATCH:
            raise ValueError("Unexpected frozen patch geometry")
        training = verified(
            fork
            / "nnunetv2/training/nnUNetTrainer/variants/pathology/nnUNetTrainer_WSD_undefined_dataloader.py",
            "fd6fdb36954ceaa8ead7d06cb3a52c50d434b32c38029435e1ae55335f9552e0",
        )
        scope = {
            "nn": nn,
            "PlainConvUNet": PlainConvUNet,
            "ResidualEncoderUNet": ResidualEncoderUNet,
            "get_matching_batchnorm": get_matching_batchnorm,
            "convert_dim_to_conv_op": convert_dim_to_conv_op,
            "init_last_bn_before_add_to_0": init_last_bn_before_add_to_0,
            "InitWeights_He": InitWeights_He,
            "PlansManager": PlansManager,
            "ConfigurationManager": ConfigurationManager,
        }
        build = author_function(
            training,
            "build_network_architecture",
            scope,
            "nnUNetTrainer_WSD_undefined_dataloader",
        )
        network = build(
            manager,
            data,
            config,
            determine_num_input_channels(manager, config, data),
            enable_deep_supervision=False,
        ).to(device=torch.device("cpu"), dtype=torch.float32)
        network.load_state_dict(weights, strict=True)
        network.eval()
        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_gpu=False,
            device=torch.device("cpu"),
            allow_tqdm=False,
        )
        predictor.manual_initialization(
            network, manager, config, [weights], data, TRAINER, None
        )
        if predictor.label_manager.num_segmentation_heads != len(RUNTIME_LABELS):
            raise ValueError("Unexpected frozen number of segmentation heads")
        self.predictor = predictor
        self.norm_01 = author_function(author, "norm_01", {"np": np})
        self.pad_nd_image = pad_nd_image
        self.gaussian = compute_gaussian(
            PATCH,
            sigma_scale=1.0 / 8,
            value_scaling_factor=10,
            dtype=torch.float16,
            device=torch.device("cpu"),
        )
        self.preflight = preflight

    def _input(self, rgb: np.ndarray, spacing_um: float):
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.shape[0] != rgb.shape[1]
            or rgb.shape[0] not in CONTEXTS
        ):
            raise ValueError("Expected native 1344² or 2688² RGB uint8 context")
        if spacing_um != SPACING_UM:
            raise ValueError("Inputs must be registered at 0.5 micrometers per pixel")
        start = (rgb.shape[0] - CORE) // 2
        end = start + CORE
        # The full author's channels-last striding is important even when we
        # only accumulate the center. A CHW contiguous crop can dispatch a
        # different CPU convolution kernel.
        x = self.norm_01(np.expand_dims(rgb, axis=0))
        data = torch.tensor(x, dtype=torch.float32, device="cpu")
        return data, (start, start, end, end)

    def _predict_array(
        self, logits: torch.Tensor, coords, windows, full_windows, started
    ):
        probabilities = self.predictor.label_manager.apply_inference_nonlin(
            logits
        ).numpy()[:, 0]
        labels = probabilities.argmax(axis=0).astype(np.uint8)
        return Prediction(
            logits.numpy()[:, 0],
            probabilities,
            labels,
            coords,
            windows,
            full_windows,
            time.perf_counter() - started,
        )

    @torch.no_grad()
    def predict_center(
        self,
        rgb: np.ndarray,
        spacing_um: float = SPACING_UM,
        *,
        center_xyxy: tuple[int, int, int, int] | None = None,
        center_pixels: int = CORE,
    ) -> Prediction:
        """Score the canonical center of a fixed native input context."""
        started = time.perf_counter()
        if center_pixels not in (CORE, 512):
            raise ValueError("The supported center sizes are 448 and 512 pixels")
        data, _ = self._input(rgb, spacing_um)
        x0 = y0 = (rgb.shape[0] - center_pixels) // 2
        x1 = y1 = x0 + center_pixels
        if center_xyxy is not None and tuple(center_xyxy) != (x0, y0, x1, y1):
            raise ValueError("Provided center does not match the fixed footprint")
        padded, _ = self.pad_nd_image(data, PATCH, "constant", {"value": 0}, True, None)
        if padded.shape != data.shape:
            raise ValueError("Fixed context recipe must require no author padding")
        slicers = self.predictor._internal_get_sliding_window_slicers(padded.shape[1:])
        predicted = torch.zeros(
            (len(RUNTIME_LABELS), 1, center_pixels, center_pixels), dtype=torch.float16
        )
        counts = torch.zeros((1, center_pixels, center_pixels), dtype=torch.float16)
        windows = 0
        for sl in slicers:
            _, z, py, px = sl
            oy0, oy1 = max(py.start, y0), min(py.stop, y1)
            ox0, ox1 = max(px.start, x0), min(px.stop, x1)
            if oy1 <= oy0 or ox1 <= ox0:
                continue
            local_y = slice(oy0 - py.start, oy1 - py.start)
            local_x = slice(ox0 - px.start, ox1 - px.start)
            center_y = slice(oy0 - y0, oy1 - y0)
            center_x = slice(ox0 - x0, ox1 - x0)
            workon = padded[sl][None].to("cpu", non_blocking=False)
            scores = self.predictor._internal_maybe_mirror_and_predict(workon)[0].to(
                "cpu"
            )
            # Full-sized patch multiplication preserves the author's FP32
            # promotion before its FP16 in-place sums; keep original window order.
            weighted = scores * self.gaussian
            predicted[:, z, center_y, center_x] += weighted[:, local_y, local_x]
            counts[z, center_y, center_x] += self.gaussian[local_y, local_x]
            windows += 1
        if not (counts > 0).all():
            raise ValueError(
                "At least one requested center pixel has no author coverage"
            )
        predicted /= counts
        if not torch.isfinite(predicted).all():
            raise ValueError("Nonfinite BEETLE center logits")
        return self._predict_array(
            predicted,
            (x0, y0, x1, y1),
            windows,
            len(slicers),
            started,
        )

    def full_reference(
        self, rgb: np.ndarray, spacing_um: float = SPACING_UM
    ) -> Prediction:
        """Run the exact checked-in CPU sliding-window reference, then slice the center."""
        started = time.perf_counter()
        data, (x0, y0, x1, y1) = self._input(rgb, spacing_um)
        (logits,) = self.predictor.get_logits_list_from_preprocessed_data(data)
        probabilities = self.predictor.label_manager.apply_inference_nonlin(
            logits
        ).numpy()
        labels = probabilities.argmax(axis=0).astype(np.uint8)
        windows = len(
            self.predictor._internal_get_sliding_window_slicers(data.shape[1:])
        )
        return Prediction(
            logits[:, 0, y0:y1, x0:x1].numpy().copy(),
            probabilities[:, 0, y0:y1, x0:x1].copy(),
            labels[0, y0:y1, x0:x1].copy(),
            (x0, y0, x1, y1),
            windows,
            windows,
            time.perf_counter() - started,
        )


def run_benchmark(preflight: Path, output: Path, threads: int) -> None:
    from PIL import Image

    started = time.perf_counter()
    model = BeetleROI(preflight, threads=threads)
    load_seconds = time.perf_counter() - started
    # Existing public author ROI is 2048²; test the exact 1344² geometry using
    # its center and use repeatable structured synthetic RGB for 2688².
    (filename,) = (model.preflight / "images/evaluation/rois").glob("*.png")
    verified(
        filename, "c29697f74ad051e2ffecaa50a9e92b6d579f87babbc3969e3cc6acbf04ef5308"
    )
    with Image.open(filename) as image:
        if image.width < CONTEXTS[0] or image.height < CONTEXTS[0]:
            raise ValueError("Public author artifact too small for 1344 px check")
        px = (image.width - CONTEXTS[0]) // 2
        py = (image.height - CONTEXTS[0]) // 2
        public = np.asarray(
            image.convert("RGB").crop((px, py, px + CONTEXTS[0], py + CONTEXTS[0]))
        )
    rng = np.random.default_rng(20261205)
    y, x = np.indices((CONTEXTS[1], CONTEXTS[1]), sparse=True, dtype=np.int16)
    synthetic = rng.integers(0, 40, size=(CONTEXTS[1], CONTEXTS[1], 3), dtype=np.uint8)
    for channel, frequency in enumerate((33, 47, 53)):
        synthetic[:, :, channel] += (
            (x // frequency + y // (frequency + 4)) % 3 * 70 + 15
        ).astype(np.uint8)

    rows = []
    for sample, rgb in (
        ("public_author_center", public),
        ("seeded_synthetic", synthetic),
    ):
        fast = model.predict_center(rgb)
        full = model.full_reference(rgb)
        logit_abs_max = float(
            np.max(
                np.abs(fast.logits.astype(np.float32) - full.logits.astype(np.float32))
            )
        )
        prob_abs_max = float(np.max(np.abs(fast.probabilities - full.probabilities)))
        label_differences = int(np.count_nonzero(fast.labels != full.labels))
        assert fast.center_xyxy == full.center_xyxy
        assert fast.logits.dtype == full.logits.dtype == np.float16
        assert fast.probabilities.dtype == full.probabilities.dtype == np.float32
        assert np.array_equal(fast.logits.view(np.uint16), full.logits.view(np.uint16))
        assert prob_abs_max <= PROBABILITY_ATOL
        assert label_differences == 0
        row = {
            "input": sample,
            "input_size": list(rgb.shape),
            "input_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "center_xyxy": list(fast.center_xyxy),
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "full_windows": full.full_windows,
            "center_windows": fast.windows,
            "center_seconds": fast.seconds,
            "full_seconds": full.seconds,
            "max_absolute_fp16_logit_difference": logit_abs_max,
            "binary_exact_fp16_logits": True,
            "max_absolute_fp32_probability_difference": prob_abs_max,
            "same_fp32_probability_bytes": np.array_equal(
                fast.probabilities.view(np.uint32), full.probabilities.view(np.uint32)
            ),
            "probability_acceptance_absolute_tolerance": PROBABILITY_ATOL,
            "label_disagreements": label_differences,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    payload = {
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "load_seconds": load_seconds,
        "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "author_fold": 0,
        "preflight_root": str(model.preflight),
        "benchmark": rows,
        "worker_sha256": sha(Path(__file__)),
    }
    with output.open("x") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run_benchmark(args.preflight, args.benchmark, args.threads)
