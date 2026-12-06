"""Replay the released NBT 512px checkpoint on pinned inputs, offline."""

import argparse
import hashlib
import json
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf


CHECKPOINT_BYTES = 19_437_872
CHECKPOINT_SHA256 = "34ca65b984dd679cebdee0acb7f101a6abcc12fb623fd31619acad3e71863346"
SIZE = 512
CLASSES = ("epithelium", "stroma", "adipocytes")


def build_classifier(checkpoint):
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if checkpoint.stat().st_size != CHECKPOINT_BYTES or digest != CHECKPOINT_SHA256:
        raise ValueError(
            "The classifier checkpoint differs from the public 512px weight pin"
        )

    backbone = tf.keras.applications.MobileNet(
        include_top=False, weights=None, input_shape=(SIZE, SIZE, 3)
    )
    layers = tf.keras.layers
    pooled = layers.GlobalAveragePooling2D()(backbone.output)
    projection = layers.Dense(
        1024, activation="relu", name="Dense_1", kernel_initializer="glorot_normal"
    )(pooled)
    projection = layers.Dropout(0.5)(projection)
    projection = layers.Dense(
        512, activation="relu", name="Dense_2", kernel_initializer="glorot_normal"
    )(projection)
    output = layers.Dense(len(CLASSES), activation="softmax", name="Predictions")(
        projection
    )
    model = tf.keras.Model(backbone.input, output)
    model.load_weights(str(checkpoint))
    return model


def fixtures():
    axis = np.arange(SIZE, dtype=np.uint16)
    x, y = np.meshgrid(axis, axis)
    rgb_ramp = np.stack((x // 2, y // 2, (x + y) // 4), axis=-1).astype(np.uint8)
    stripes = np.stack(
        ((x // 8 % 2) * 255, (y // 8 % 2) * 255, ((x + y) // 16 % 2) * 255),
        axis=-1,
    ).astype(np.uint8)
    gradient = ((x + y) // 4).astype(np.uint8)
    random = np.random.default_rng(261)
    return np.stack(
        [np.full((SIZE, SIZE, 3), value, dtype=np.uint8) for value in (0, 128, 255)]
        + [
            rgb_ramp,
            stripes,
            np.repeat(gradient[:, :, None], 3, axis=-1),
            random.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8),
            random.integers(100, 230, (SIZE, SIZE, 3), dtype=np.uint8),
        ]
    )


def run(checkpoint, threads, repeats, normalized_rgb, normalized_rgb_sha256):
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(261)
    tf.config.experimental.enable_op_determinism()

    with tf.device("/CPU:0"):
        start = time.perf_counter()
        model = build_classifier(checkpoint)
        cold_load_seconds = time.perf_counter() - start

        if normalized_rgb is None:
            fixture_type = "synthetic"
            rgb = fixtures()
        else:
            fixture_type = "public_he"
            with normalized_rgb.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != normalized_rgb_sha256:
                    raise ValueError(
                        "The normalized public crop array differs from its pin"
                    )
                stream.seek(0)
                rgb = np.load(stream, allow_pickle=False)
            if rgb.shape != (4, 516, 516, 3) or rgb.dtype != np.uint8:
                raise ValueError(
                    "Expected the four frozen E261 normalized public crops"
                )
        resized = tf.keras.layers.Resizing(SIZE, SIZE)(rgb)
        input_batch = tf.keras.applications.mobilenet.preprocess_input(
            tf.cast(resized, tf.float32)
        )
        if not np.allclose(input_batch.numpy(), resized.numpy() / 127.5 - 1):
            raise ValueError("The published MobileNet preprocessing contract changed")
        first = model(input_batch, training=False).numpy()
        if (
            first.shape != (len(rgb), len(CLASSES))
            or not np.isfinite(first).all()
            or not np.all((first >= 0) & (first <= 1))
            or not np.allclose(first.sum(axis=1), 1.0, atol=1e-6, rtol=0)
        ):
            raise ValueError(
                "The loaded model did not return valid class probabilities"
            )

        timings = []
        for _ in range(repeats):
            then = time.perf_counter()
            repeated = model(input_batch, training=False).numpy()
            timings.append(time.perf_counter() - then)
            if not np.array_equal(first, repeated):
                raise ValueError("Repeat calls did not produce identical outputs")
        singletons = np.concatenate(
            [
                model(input_batch[i : i + 1], training=False).numpy()
                for i in range(len(rgb))
            ]
        )
        singleton_max_difference = float(np.max(np.abs(first - singletons)))
        if singleton_max_difference > 1e-5:
            raise ValueError(
                "Singleton and batch scores differ beyond floating point tolerance"
            )

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = peak_rss if sys.platform == "darwin" else peak_rss * 1024
    return {
        "tensorflow_version": tf.__version__,
        "numpy_version": np.__version__,
        "visible_gpu_count": len(tf.config.get_visible_devices("GPU")),
        "cpu_intra_op_threads": threads,
        "cpu_inter_op_threads": 1,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "fixture_type": fixture_type,
        "pre_resize_batch_shape": list(rgb.shape),
        "input_batch_shape": list(input_batch.shape),
        "classes_in_output_order": list(CLASSES),
        "parameter_count": int(model.count_params()),
        f"{fixture_type}_probabilities": first.tolist(),
        f"{fixture_type}_probabilities_sha256": hashlib.sha256(
            first.astype("<f4", copy=False).tobytes()
        ).hexdigest(),
        "repeated_batch_outputs_bit_equal": True,
        "singleton_max_absolute_difference": singleton_max_difference,
        "cold_model_build_and_load_seconds": cold_load_seconds,
        "warm_batch_seconds": timings,
        "warm_seconds_per_tile_median": statistics.median(timings) / len(rgb),
        "peak_process_rss_bytes": int(rss_bytes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=(1, 4))
    parser.add_argument("--repeats", type=int, default=5, choices=range(1, 11))
    parser.add_argument("--normalized-rgb-npy", type=Path)
    parser.add_argument("--normalized-rgb-sha256")
    args = parser.parse_args()
    if (args.normalized_rgb_npy is None) != (args.normalized_rgb_sha256 is None):
        parser.error("Pass both normalized RGB arguments for the public H&E smoke")
    print(
        json.dumps(
            run(
                args.checkpoint,
                args.threads,
                args.repeats,
                args.normalized_rgb_npy,
                args.normalized_rgb_sha256,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
