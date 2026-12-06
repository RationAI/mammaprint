"""Verify TILseg 3CC published metadata and synthetic CPU-only compatibility."""

import argparse
import ast
import gc
import hashlib
import importlib.metadata
import json
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw


LOCK_SHA = "e77e6b1095d982e472873d6999d3dfafa8fb506e3c57510a174c9ab1f82fcf79"
MODEL_SHAPE = (48, 48, 3)
SOURCE_EDGE = 50


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def read_scoped_metadata(args):
    lock_body = args.lock.read_bytes()
    require(hashlib.sha256(lock_body).hexdigest() == LOCK_SHA, "E412 lock changed")
    lock = json.loads(lock_body)
    for name, sha in lock["source_git_blobs"].items():
        require(
            git_blob((args.source / name).read_bytes()) == sha,
            f"Scoped text changed: {name}",
        )
    model = lock["default_published_checkpoint"]
    directory = json.loads((args.source / "model-directory.json").read_bytes())
    (asset,) = [row for row in directory if row["path"] == model["repository_path"]]
    require(
        (asset["size"], asset["sha"], asset["download_url"], asset["type"])
        == (model["bytes"], model["git_blob_sha1"], model["commit_pinned_raw"], "file"),
        "Published model directory identity changed",
    )
    return lock


def build_and_probe(lock, directory):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import h5py
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    replay = lock["synthetic_replay"]
    tf.config.threading.set_intra_op_parallelism_threads(replay["cpu_threads"][0])
    tf.config.threading.set_inter_op_parallelism_threads(replay["cpu_threads"][1])
    tf.keras.utils.set_random_seed(replay["seed"])
    versions = {
        key: importlib.metadata.version(key)
        for key in ("tensorflow", "keras", "h5py", "pillow")
    }
    require(
        all(versions[k] == replay[k] for k in versions)
        and not tf.config.get_visible_devices("GPU"),
        "Existing CPU runtime changed",
    )

    def new_model():
        cnn = tf.keras.applications.VGG19(
            include_top=False, weights=None, input_shape=MODEL_SHAPE
        )
        return tf.keras.Sequential(
            [
                cnn,
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(1024, activation="relu"),
                tf.keras.layers.Dropout(0.2),
                tf.keras.layers.Dense(3, activation="softmax"),
            ]
        )

    yy, xx = np.indices(MODEL_SHAPE[:2], dtype=np.uint16)
    image = np.stack(
        ((7 * xx) % 256, (11 * yy) % 256, (3 * xx + 5 * yy) % 256), axis=-1
    )
    batch = np.stack((image, image[::-1, ::-1])).astype(np.float32) / np.float32(255)
    model = new_model()
    probability = model(batch, training=False).numpy()
    require(
        model.count_params() == replay["parameter_count"]
        and model.input_shape == (None, *MODEL_SHAPE)
        and model.output_shape == (None, 3)
        and probability.shape == (2, 3)
        and probability.dtype == np.float32
        and np.all(np.isfinite(probability) & (probability >= 0) & (probability <= 1))
        and np.max(np.abs(probability.sum(axis=1) - 1)) <= 2e-6,
        "Did not reproduce the expected VGG19 3CC graph and output contract",
    )
    files = {
        "weights_only": directory / "synthetic-weights.h5",
        "full_graph": directory / "synthetic-full.h5",
    }
    model.save_weights(files["weights_only"])
    model.save(files["full_graph"], include_optimizer=False)
    checks = {}
    for layout, path in files.items():
        with h5py.File(path, "r") as handle:
            is_full = "model_config" in handle.attrs
            group = handle["model_weights"] if is_full else handle
            require(
                is_full == (layout == "full_graph") and "layer_names" in group.attrs,
                "Unexpected generated legacy HDF5 layout",
            )
            group_name = group.name
        restored = new_model()
        restored.load_weights(path)
        require(
            all(
                np.array_equal(a.numpy(), b.numpy())
                for a, b in zip(model.weights, restored.weights, strict=True)
            )
            and np.array_equal(probability, restored(batch, training=False).numpy()),
            "Topology-only synthetic HDF5 restore changed weights or predictions",
        )
        checks[layout] = {
            "file_bytes": path.stat().st_size,
            "weight_group": group_name,
            "all_weights_and_predictions_exact": True,
        }
        del restored
    return tf.keras.utils, {
        "runtime": versions,
        "parameters": model.count_params(),
        "weight_tensors": len(model.weights),
        "model_input_shape": list(model.input_shape),
        "model_output_shape": list(model.output_shape),
        "synthetic_output_sha256": hashlib.sha256(probability.tobytes()).hexdigest(),
        "synthetic_float32_softmax": probability.tolist(),
        "serialized_fixtures": checks,
    }


def check_author_grid(args, directory, utils):
    # Only independently audited local functions from the pinned file are used.
    # No author imports, initialization, artifact resolution or WSI code runs.
    wanted = {
        "goodTile",
        "makeClassMatrixForOneFile",
        "mostCommon",
        "cleanMatrixClasses",
        "drawColoredRectangles",
    }
    path = args.source / "implement.py"
    tree = ast.parse(path.read_bytes(), str(path))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    require(
        {node.name for node in functions} == wanted, "Missing author grid functions"
    )
    yy, xx = np.indices((102, 101), dtype=np.uint16)
    rgb = np.stack((50 + (xx % 120), 90 + (yy % 130), 20 + (xx % 100)), axis=-1).astype(
        np.uint8
    )
    rgb[:50, :50] = 255
    image = Image.fromarray(rgb)
    fixture = directory / "synthetic.png"
    image.save(fixture)
    expected_cells = [(0, 50), (50, 0), (50, 50)]
    expected_rgb = np.stack(
        [
            np.asarray(
                image.crop((x, y, x + SOURCE_EDGE, y + SOURCE_EDGE)).resize(
                    MODEL_SHAPE[:2]
                )
            )
            for x, y in expected_cells
        ]
    ).astype(np.float32) / np.float32(255)
    offsets = []

    def fake_predict(batch, verbose):
        begin = sum(offsets)
        end = begin + len(batch)
        require(
            verbose == 0
            and batch.dtype == np.float32
            and np.array_equal(batch, expected_rgb[begin:end]),
            "Author tile orientation, quality exclusion, resize or RGB normalization changed",
        )
        offsets.append(len(batch))
        return np.eye(3, dtype=np.float32)[begin:end]

    namespace = {
        "np": np,
        "time": time,
        "gc": gc,
        "PIL": SimpleNamespace(Image=Image),
        "utils": utils,
        "dx": SOURCE_EDGE,
        "dy": SOURCE_EDGE,
        "model1": SimpleNamespace(predict=fake_predict),
    }
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"),
        namespace,
    )
    matrix, _ = namespace["makeClassMatrixForOneFile"](fixture, batch_size=2)
    expected = [[-1, 0, 0], [1, 2, 0], [0, 0, 0]]
    require(
        offsets == [2, 1] and np.array_equal(matrix, expected),
        "Unexpected author matrix",
    )
    isolated = np.ones((3, 4), dtype=int)
    isolated[0, 0] = 2
    isolated[1, 2] = 2
    cleaned = namespace["cleanMatrixClasses"](isolated)
    require(
        cleaned is isolated and cleaned[0, 0] == 1 and cleaned[1, 2] == 2,
        "Unexpected hard cleanup extent; recheck current author code",
    )
    colors = {}
    for category in (-1, 0, 1, 2):
        sample = Image.new("RGB", (1, 1))
        namespace["drawColoredRectangles"](ImageDraw.Draw(sample), 0, 0, 1, 1, category)
        colors[str(category)] = list(sample.getpixel((0, 0)))
    require(
        colors
        == {"-1": [0, 0, 0], "0": [0, 0, 255], "1": [0, 100, 0], "2": [255, 0, 0]},
        "Published class colors changed",
    )
    return {
        "publisher_synthetic_matrix_xy": expected,
        "accepted_rgb_cells": sum(offsets),
        "rgb_48_resize_and_divide255_exact": True,
        "partial_right_bottom_not_scored": True,
        "released_cleanup_in_place_only_first_matrix_row": True,
        "published_color_mapping_rgb": colors,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "source", "scratch", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    lock = read_scoped_metadata(args)
    with tempfile.TemporaryDirectory(dir=args.scratch) as root:
        directory = Path(root)
        utils, graph = build_and_probe(lock, directory)
        layout = check_author_grid(args, directory, utils)
    result = {
        "experiment": "E412",
        "lock_sha256": LOCK_SHA,
        "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "author_commit": lock["author_commit"],
        "official_checkpoint_body_bytes_read": 0,
        "learned_checkpoint_verified": False,
        "real_slide_or_annotation_opened": False,
        "runtime_check": graph,
        "author_spatial_preprocessing_check": layout,
    }
    with args.output.open("x") as stream:
        stream.write(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
