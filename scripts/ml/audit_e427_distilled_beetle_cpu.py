"""Probe the pinned BEETLE B5 release contract with synthetic-only local CPU inputs."""

import argparse
import hashlib
import json
import os
import resource
import sys
import time
import zipfile
from pathlib import Path

import numpy as np


NAME = "segformerb5_distilled_BEETLE_1.pth"
WEIGHT_SHA = "12c09250e9d9198b7d7174c42be07f64301bc01c15bb53449e9835335e302857"
WEIGHT_BYTES = 1_048_006_933
SIDE = 448
ORDER = [
    "Unknown",
    "Other",
    "Non_invasive_epithelium",
    "Invasive_epithelium",
    "Necrosis",
]
MIT_B5 = {
    "depths": [3, 6, 40, 3],
    "hidden_sizes": [64, 128, 320, 512],
    "num_attention_heads": [1, 2, 5, 8],
    "sr_ratios": [8, 4, 2, 1],
    "patch_sizes": [7, 3, 3, 3],
    "strides": [4, 2, 2, 2],
    "mlp_ratios": [4, 4, 4, 4],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def peak_rss_bytes():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw if sys.platform == "darwin" else raw * 1024


def synthetic_rgb():
    y, x = np.indices((SIDE, SIDE), dtype=np.uint16)
    return np.stack(
        ((7 * x) % 256, (11 * y) % 256, (3 * x + 5 * y) % 256), axis=-1
    ).astype(np.uint8)


def rgb_input(rgb):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    value = ((rgb / 255.0 - mean) / std).astype(np.float32)
    return np.ascontiguousarray(value[None].transpose(0, 3, 1, 2))


def torch_contract():
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    rng = torch.Generator(device="cpu").manual_seed(4272026)
    source = rgb_input(synthetic_rgb())
    require(
        source.shape == (1, 3, SIDE, SIDE)
        and source.dtype == np.float32
        and np.allclose(
            source[0, :, 0, 0], (-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225)
        ),
        "Normalization or axis contract changed",
    )
    logits = torch.randn((1, len(ORDER), SIDE // 4, SIDE // 4), generator=rng)
    resize = torch.nn.UpsamplingBilinear2d(scale_factor=4)

    def predict():
        return resize(logits).softmax(dim=1).permute(0, 2, 3, 1).contiguous().numpy()

    with torch.inference_mode():
        start = time.perf_counter()
        first = predict()
        seconds = time.perf_counter() - start
        repeat = predict()
    error = float(np.max(np.abs(first.sum(axis=-1) - 1)))
    require(
        first.shape == (1, SIDE, SIDE, len(ORDER))
        and np.array_equal(first, repeat)
        and np.isfinite(first).all()
        and error < 1e-6
        and np.all(first[..., 2] + first[..., 3] <= 1),
        "Published activation/output contract failed the synthetic fixture",
    )
    return {
        "mode": "torch_postprocessing_contract_synthetic_only",
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "author_transformers_package_available": False,
        "input_nchw": list(source.shape),
        "synthetic_low_resolution_logits_nchw": list(logits.shape),
        "probabilities_nhwc": list(first.shape),
        "distribution_sum_max_absolute_error": error,
        "bilinear_align_corners": resize.align_corners,
        "raw_output_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
        "local_replay_exact": True,
        "seconds_first_resize_softmax": seconds,
        "peak_rss_bytes": peak_rss_bytes(),
    }


def tensorflow_b5():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import tensorflow as tf
    import transformers
    from transformers import SegformerConfig, TFSegformerForSemanticSegmentation

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(4272026)
    config = SegformerConfig(
        num_labels=len(ORDER),
        num_channels=3,
        decoder_hidden_size=768,
        reshape_last_stage=True,
        **MIT_B5,
    )
    model = TFSegformerForSemanticSegmentation(config)
    source = tf.convert_to_tensor(rgb_input(synthetic_rgb()))
    start = time.perf_counter()
    first = model(pixel_values=source, training=False).logits.numpy()
    first_seconds = time.perf_counter() - start
    start = time.perf_counter()
    repeat = model(pixel_values=source, training=False).logits.numpy()
    repeat_seconds = time.perf_counter() - start
    trainable = sum(int(np.prod(t.shape)) for t in model.trainable_variables)
    require(
        84_500_000 <= trainable <= 84_700_000
        and first.shape == (1, len(ORDER), SIDE // 4, SIDE // 4)
        and np.array_equal(first, repeat)
        and np.isfinite(first).all(),
        "Same-shape Transformer fixture did not reproduce",
    )
    return {
        "mode": "tensorflow_same_shape_random_weight_b5_resource_fixture",
        "tensorflow_version": tf.__version__,
        "transformers_version": transformers.__version__,
        "threads": tf.config.threading.get_intra_op_parallelism_threads(),
        "trainable_parameters": trainable,
        "fp32_trainable_size_bytes": 4 * trainable,
        "parameters_including_normalization_buffers": model.count_params(),
        "input_nchw": list(source.shape),
        "output_logits_nchw": list(first.shape),
        "logits_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
        "local_replay_exact": True,
        "seconds_build_and_first_synthetic_forward": first_seconds,
        "seconds_warm_forward": repeat_seconds,
        "peak_rss_bytes": peak_rss_bytes(),
        "exact_author_pytorch_wrapper_reproduced": False,
    }


def static_checkpoint(path):
    import torch

    require(
        path.name == NAME
        and path.is_file()
        and not path.is_symlink()
        and path.stat().st_mode & 0o077 == 0
        and path.stat().st_uid == os.getuid()
        and path.stat().st_size == WEIGHT_BYTES
        and sha(path) == WEIGHT_SHA,
        "Expected the reviewed exact owner-private published checkpoint",
    )
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = [entry.filename for entry in members]
        pickles = [entry for entry in members if entry.filename.endswith("/data.pkl")]
        require(
            0 < len(members) <= 10_000
            and len(names) == len(set(names))
            and all(
                name
                and not name.startswith("/")
                and not {"..", "."} & set(name.split("/"))
                for name in names
            )
            and all(not entry.flag_bits & 1 for entry in members)
            and len(pickles) == 1
            and pickles[0].file_size <= 16_000_000,
            "Checkpoint ZIP structure exceeds the static inspection scope",
        )
    unknown = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    require(not unknown, "Checkpoint contains unapproved pickle globals")
    return {
        "mode": "reviewed_file_static_archive_and_global_inspection_only",
        "checkpoint_sha256": WEIGHT_SHA,
        "checkpoint_bytes": WEIGHT_BYTES,
        "zip_entries": len(members),
        "pickle_member_declared_bytes": pickles[0].file_size,
        "unapproved_pickle_globals": len(unknown),
        "checkpoint_deserialized": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("torch-contract", "tensorflow-b5", "checkpoint-static")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    require(
        (args.checkpoint is not None) == (args.mode == "checkpoint-static"),
        "Only static inspection accepts a separately reviewed checkpoint",
    )
    if args.mode == "checkpoint-static":
        result = static_checkpoint(args.checkpoint)
    else:
        result = {"torch-contract": torch_contract, "tensorflow-b5": tensorflow_b5}[
            args.mode
        ]()
    result["experiment"] = "E427"
    result["worker_sha256"] = sha(Path(__file__))
    result["declared_author_channel_order"] = ORDER
    with args.out.open("x") as stream:
        stream.write(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    os.umask(0o077)
    main()
