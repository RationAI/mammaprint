"""Reproduce the TIAger patch contract and probe offline CPU/H5 compatibility."""

import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


LOCK_SHA = "69ba2909d6650d1c5a7c61b5a4daf8150da348d64256a1edccc5ed7a6d8fefc8"
SHAPE = (512, 512, 3)
CENTER = np.s_[128:384, 128:384]
PARAMETERS = 11280195


def original_function(path, name, bindings):
    source = ast.parse(path.read_bytes(), str(path))
    (function,) = [
        item
        for item in source.body
        if isinstance(item, ast.FunctionDef) and item.name == name
    ]
    code = ast.Module(body=[function], type_ignores=[])
    namespace = dict(bindings)
    exec(compile(code, str(path), "exec"), namespace)
    return namespace[name]


def verify_inputs(args, lock):
    require(
        all(
            hash_file(args.source / name) == digest
            for name, digest in lock["author_text_sha256"].items()
        ),
        "Author source text changed",
    )
    metadata = read(args.record_json, lock["zenodo_record_sha256"])
    m = {row["key"]: row for row in metadata["files"]}
    require(
        metadata["id"] == 8113085
        and all(
            (
                m[row["name"]]["size"],
                m[row["name"]]["checksum"],
                m[row["name"]]["links"]["self"],
            )
            == (row["bytes"], f"md5:{row['md5']}", row["url"])
            for row in lock["segmentation_members_in_author_order"]
        ),
        "Exact author release member metadata changed",
    )


def synthetic_rgb():
    yy, xx = np.indices(SHAPE[:2], dtype=np.uint16)
    return np.stack((xx % 256, yy % 256, (xx + 3 * yy) % 256), axis=-1).astype(np.uint8)


def cpu_graph(source):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(4002026)
    sys.path.insert(0, str(source))
    try:
        from efficientnet import init_keras_custom_objects, inject_keras_modules, model

        require(
            Path(model.__file__) == source / "efficientnet/model.py",
            "The pinned vendored TIAger architecture was not imported",
        )
        init_keras_custom_objects()
        efn = SimpleNamespace(
            EfficientNetB0=inject_keras_modules(model.EfficientNetB0),
            EfficiUNetB0=inject_keras_modules(model.EfficiUNetB0),
        )
        build = original_function(source / "utils.py", "get_model", {"efn": efn})
        network = build("segmentation")
    finally:
        sys.path.pop(0)
    require(
        tf.__version__ == "2.15.1"
        and not tf.config.get_visible_devices("GPU")
        and network.input_shape == network.output_shape == (None, None, None, 3)
        and network.count_params() == PARAMETERS
        and network.layers[-1].name == "semantic_out"
        and network.layers[-1].get_config()["activation"] == "softmax",
        "The CPU graph is not the verified author segmentation graph",
    )
    return tf, network


def author_normalization(tf, image):
    require(
        image.shape == SHAPE and image.dtype == np.uint8,
        "Expected complete uint8 RGB context",
    )
    actual = tf.compat.v1.keras.applications.imagenet_utils.preprocess_input(
        image, mode="torch"
    )
    expected = image.astype(np.float32) / np.float32(255)
    expected -= np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
    expected /= np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
    require(
        actual.dtype == np.float32 and np.array_equal(actual, expected),
        "RGB torch normalization changed",
    )
    return actual


def verify_output(array):
    require(
        array.shape == (1, *SHAPE)
        and array.dtype == np.float32
        and np.isfinite(array).all()
        and np.all((array >= 0) & (array <= 1))
        and float(np.max(np.abs(array.sum(axis=-1) - 1))) <= 2e-6,
        "Unexpected full-size author softmax output",
    )


def h5_summary(path):
    import h5py

    with h5py.File(path, "r") as handle:
        weights = handle.get("model_weights", handle)
        require(
            "layer_names" in weights.attrs, "Unrecognized legacy Keras weight layout"
        )
        from_model = "model_config" in handle.attrs
        extra = {}
        if from_model:
            config = json.loads(handle.attrs["model_config"])
            (final,) = [
                layer
                for layer in config["config"]["layers"]
                if layer["name"] == "semantic_out"
            ]
            extra["serialized_semantic_out_activation"] = final["config"]["activation"]
        version = weights.attrs.get("keras_version", "")
        if isinstance(version, bytes):
            version = version.decode()
        return {
            "has_model_config": from_model,
            "weights_group": weights.name,
            "has_optimizer_weights": "optimizer_weights" in handle,
            "keras_version_in_weight_metadata": str(version),
            "number_of_legacy_weight_layer_entries": len(weights.attrs["layer_names"]),
        } | extra


def graph_probe(args, lock):
    start = perf_counter()
    tf, model = cpu_graph(args.source)
    tick = perf_counter()
    image = author_normalization(tf, synthetic_rgb())
    # The published batch allocates a NumPy float64 buffer before Keras casts it.
    prepared = image[None, ...].astype(np.float64)
    full = model.predict_on_batch(prepared)
    verify_output(full)
    forward_elapsed = perf_counter() - tick
    ctx64 = image[None, 224:288, 224:288, :]
    expected = model(ctx64, training=False).numpy()
    files = (
        (args.scratch / "fabricated-legacy-weights.h5", model.save_weights),
        (
            args.scratch / "fabricated-full-model.h5",
            lambda p: model.save(p, include_optimizer=False),
        ),
    )
    for path, save in files:
        require(
            not path.exists(),
            "Use a fresh scratch directory for the fabricated H5 files",
        )
        save(path)
    restored = {}
    for path, _ in files:
        model.weights[-1].assign_add([0.75, -0.75, 0.25])
        require(
            not np.array_equal(expected, model(ctx64, training=False).numpy()),
            "H5 test perturbation was ineffective",
        )
        model.load_weights(path)
        require(
            np.array_equal(expected, model(ctx64, training=False).numpy()),
            "Legacy H5 load did not restore the predictions",
        )
        restored[path.name] = h5_summary(path) | {"bytes": path.stat().st_size}
    print(
        json.dumps(
            {
                "graph_and_runtime_s": tick - start,
                "first_512px_predict_on_batch_s": forward_elapsed,
                "total_including_two_synthetic_h5_checks_s": perf_counter() - start,
                "peak_rss_native_resource_units": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
            }
        )
    )
    return {
        "architecture_output": "semantic_out_3_class_softmax",
        "parameters": model.count_params(),
        "parameter_tensors": len(model.weights),
        "full_output_shape": list(full.shape),
        "central_output_shape": list(full[(0, *CENTER, slice(None))].shape),
        "author_rgb_normalization_matches_manual_float32": True,
        "synthetic_restore_exact_for_both_legacy_h5_layouts": True,
        "synthetic_h5": restored,
        "versions": {
            key: importlib.metadata.version(key)
            for key in ("tensorflow", "keras", "h5py", "numpy")
        },
        "official_checkpoint_bytes_read": 0,
    }


def layout_probe(args, lock):
    import cv2

    author_source = args.source / "segmentation_inference.py"
    center_crop = original_function(args.source / "utils.py", "cropping_center", {})
    yy, xx = np.indices(SHAPE[:2])
    img = np.stack((xx, yy), axis=-1)
    require(
        np.array_equal(
            center_crop(img[None, ...], (256, 256), batch=True)[0], img[CENTER]
        )
        and img[CENTER][0, 0].tolist() == [128, 128]
        and img[CENTER][-1, -1].tolist() == [383, 383],
        "Author center window no longer maps to the native context",
    )
    ensemble = original_function(
        author_source,
        "load_and_process_batch",
        {"np": np, "postprocess_batch": lambda t, s, _: np.stack((t, s), axis=-1)},
    )
    masks = np.ones((1, *SHAPE[:2]), dtype=np.uint8)
    head_maps = [
        np.broadcast_to(np.asarray(x, dtype=np.float32), (1, *SHAPE)).copy()
        for x in ((0.1, 0.6, 0.3), (0.25, 0.25, 0.5), (0.5, 0.1, 0.4))
    ]
    channels, _, _ = ensemble(([m[..., 1:] for m in head_maps], masks, [0], [0]), 3)
    expected = np.stack(head_maps).mean(axis=0)[..., 1:]
    require(
        np.array_equal(channels, expected),
        "Author equal-weight channel aggregation changed",
    )
    hard = original_function(
        author_source,
        "postprocess_batch",
        {"np": np, "cv2": cv2, "cropping_center": center_crop},
    )
    tum, stroma = (np.full(masks.shape, v, dtype=np.float32) for v in (0.20, 0.35))
    tum[0, 170:200, 160:193] = 0.75
    stroma[0, 162:205, 154:201] = 0.80
    masks[0, 175:177, 175:177] = 0
    (actual,) = hard(tum, stroma, masks)
    tumor_open = (
        cv2.morphologyEx(
            (tum[0] > 0.20).astype(np.uint8), cv2.MORPH_OPEN, np.ones((10, 10))
        )
        > 0
    )
    expected_hard = np.where(tumor_open, 1, np.where(stroma[0] > 0.35, 2, 0)) * masks[0]
    center_hard = expected_hard[CENTER].astype(np.uint8)
    require(
        np.array_equal(actual, np.repeat(np.repeat(center_hard, 2, axis=0), 2, axis=1))
        and int(actual[0, 0]) == 0
        and int(actual[2 * (167 - 128), 2 * (165 - 128)]) == 2
        and int(actual[2 * (180 - 128), 2 * (180 - 128)]) == 1
        and int(actual[2 * (175 - 128), 2 * (175 - 128)]) == 0,
        "Author threshold, tumor precedence, tissue or nearest resize differs",
    )
    return {
        "pre_crop_pixel_indices_xy_first_last": [[128, 128], [383, 383]],
        "nominal_1um_output_centers_from_input_corner_um_xy": [
            [128.5, 128.5],
            [383.5, 383.5],
        ],
        "frozen_full_output_channel_order": ["other", "tumor", "stroma"],
        "continuous_equal_float32_ensemble_verified": True,
        "strict_threshold_opening_tumor_precedence_tissue_and_nearest_repeat_verified": True,
        "opencv_runtime": cv2.__version__,
        "official_checkpoint_bytes_read": 0,
    }


def staged_weight_probe(args, lock):
    files = args.weights
    released = lock["segmentation_members_in_author_order"]
    require(
        files is not None
        and len(files) in (1, 3)
        and [p.name for p in files] == [r["name"] for r in released[: len(files)]],
        "Supply either only the first publisher member or the exact three in author order",
    )
    receipts = []
    for path, record in zip(files, released, strict=False):
        require(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == record["bytes"],
            "Expected the exact staged publisher H5",
        )
        with path.open("rb") as stream:
            md5 = hashlib.file_digest(
                stream, lambda: hashlib.md5(usedforsecurity=False)
            ).hexdigest()
        require(md5 == record["md5"], "Publisher H5 checksum changed")
        layout = h5_summary(path)
        require(
            layout.get("serialized_semantic_out_activation", "softmax") == "softmax",
            "Serialized segmentation activation disagrees with author constructor",
        )
        receipts.append(record | {"sha256": hash_file(path), "h5_layout": layout})
    tf, model = cpu_graph(args.source)
    prepared = author_normalization(tf, synthetic_rgb())[None, ...].astype(np.float64)
    predictions = []
    for path in files:
        model.load_weights(path)
        full = model.predict_on_batch(prepared)
        verify_output(full)
        predictions.append(full[..., 1:])
    average = np.zeros_like(predictions[0])
    for pred in predictions:
        average += pred
    average /= len(predictions)
    require(
        np.all(average.sum(axis=-1) <= 1 + 2e-6),
        "Invalid averaged softmax tumor/stroma support",
    )
    return {
        "publisher_files": receipts,
        "all_loaded_topologically_with_author_softmax_graph": True,
        "full_two_channel_shape": list(average.shape),
        "central_two_channel_shape": list(average[(0, *CENTER, slice(None))].shape),
        "official_checkpoint_bytes_read": sum(row["bytes"] for row in receipts),
        "input": "synthetic RGB only",
    }


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("graph", "layout", "staged-weight"))
    for name in ("lock", "source", "record-json", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--scratch", type=Path)
    p.add_argument("--weights", type=Path, nargs="+")
    args = p.parse_args()
    require(args.source.is_absolute(), "Use the absolute pinned source path")
    lock = read(args.lock, LOCK_SHA)
    verify_inputs(args, lock)
    if args.stage == "graph":
        require(
            args.scratch is not None and args.scratch.is_dir(),
            "Use owner-private fresh scratch",
        )
    probe = {
        "graph": graph_probe,
        "layout": layout_probe,
        "staged-weight": staged_weight_probe,
    }[args.stage]
    write(
        args.output,
        {
            "experiment": "E400",
            "lock_sha256": LOCK_SHA,
            "author_commit": lock["author_commit"],
            "stage": args.stage,
            "source_and_release_metadata_pins_verified": True,
            "model_input_contains_h_and_e": False,
        }
        | probe(args, lock),
    )


if __name__ == "__main__":
    main()
