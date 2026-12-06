"""Verify the released stroma decoder and pixel contract on synthetic arrays."""

import argparse
import ast
import importlib.metadata
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


LOCK_SHA = "7c748dd196573b44e24960d15449f3d67416b50abbba355fe4f06638d810aceb"
SIZE = 256


def original_functions(path, names, context):
    source = ast.parse(path.read_bytes(), str(path))
    selected = [
        item
        for item in source.body
        if isinstance(item, ast.FunctionDef) and item.name in names
    ]
    require(len(selected) == len(names), "Exact source functions changed")
    namespace = dict(context)
    exec(
        compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace


def rgb_and_gate_contract(source):
    functions = original_functions(
        source, ("img_to_tiles", "predict_binary_batch"), {"np": np}
    )
    yy, xx = np.indices((520, 258), dtype=np.uint16)
    rgb = np.stack((xx % 256, yy % 256, (xx + 3 * yy) % 256), axis=-1).astype(np.uint8)
    tiles = list(functions["img_to_tiles"](rgb))
    require(
        [(y, x) for y, x, _ in tiles] == [(0, 0), (256, 0)]
        and all(
            np.array_equal(a, rgb[y : y + SIZE, x : x + SIZE]) for y, x, a in tiles
        ),
        "Author evaluation tile geometry changed",
    )
    raw = np.stack([a for _, _, a in tiles])
    expected = raw.astype(np.float32) / np.float32(255)

    def fixed_model(inp, *, verbose):
        require(
            verbose == 0 and inp.dtype == np.float32 and np.array_equal(inp, expected),
            "Author RGB float32 normalization changed",
        )
        result = np.zeros((*inp.shape[:3], 1), dtype=np.float32)
        result[:, 0, :3, 0] = [
            np.nextafter(np.float32(0.5), np.float32(0)),
            0.5,
            np.nextafter(np.float32(0.5), np.float32(1)),
        ]
        return result

    thresholded = functions["predict_binary_batch"](
        SimpleNamespace(predict=fixed_model), raw
    )
    require(
        thresholded.shape == (2, SIZE, SIZE)
        and thresholded.dtype == np.float32
        and thresholded[0, 0, :3].tolist() == [0, 1, 1]
        and thresholded.sum() == 4,
        "Published threshold equality or single-channel mapping changed",
    )
    return expected


def decoder_probe(args, prepared):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import h5py
    import keras
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    keras.utils.set_random_seed(4082026)
    layers = keras.layers

    # Fabricate only the encoder interface. The four author decoder functions are unchanged.
    def synthetic_backbone(*, pretrained, input_shape, num_classes):
        require(
            pretrained == "imagenet"
            and input_shape == (SIZE, SIZE, 3)
            and num_classes == 0,
            "The original encoder request changed",
        )
        inp = keras.Input(shape=input_shape)
        low = layers.Conv2D(64, 1, name="stack2_block3_deep_3_bn")(
            layers.AveragePooling2D(4)(inp)
        )
        high = layers.Conv2D(160, 1, name="stack5_block4_post_2_swish")(
            layers.AveragePooling2D(8)(low)
        )
        require(
            tuple(low.shape[1:]) == (64, 64, 64)
            and tuple(high.shape[1:]) == (8, 8, 160),
            "Synthetic feature interface changed",
        )
        return keras.Model(inp, high)

    functions = original_functions(
        args.source / "Scripts/MobileViT_DeepLabV3Plus.py",
        (
            "convolution_block",
            "SqueezeAndExcite",
            "DilatedSpatialPyramidPooling",
            "DeeplabV3Plus_MobileViT",
        ),
        {
            "keras": keras,
            "layers": layers,
            "l2": keras.regularizers.l2,
            "GlobalAveragePooling2D": tf.keras.layers.GlobalAveragePooling2D,
            "Reshape": tf.keras.layers.Reshape,
            "Dense": tf.keras.layers.Dense,
            "mobilevit": SimpleNamespace(MobileViT_S=synthetic_backbone),
        },
    )
    model = functions["DeeplabV3Plus_MobileViT"](SIZE)
    ready = prepared[:1]
    reference = model(ready, training=False).numpy()
    require(
        model.layers[-1].get_config()["activation"] == "sigmoid"
        and reference.shape == (1, SIZE, SIZE, 1)
        and np.isfinite(reference).all()
        and np.all((reference >= 0) & (reference <= 1))
        and not tf.config.get_visible_devices("GPU"),
        "Synthesized CPU decoder did not produce the released one-channel format",
    )
    files = (
        (args.scratch / "fabricated-legacy-weights.h5", model.save_weights),
        (
            args.scratch / "fabricated-full-model.h5",
            lambda p: model.save(p, include_optimizer=False),
        ),
    )
    for path, save in files:
        require(
            not path.exists(), "Use a fresh scratch directory for the fabricated H5"
        )
        save(path)
    receipts = {}
    for h5, _ in files:
        model.weights[-1].assign_add([0.75])
        require(
            not np.array_equal(reference, model(ready, training=False).numpy()),
            "Weight test perturbation was ineffective",
        )
        model.load_weights(h5)
        require(
            np.array_equal(reference, model(ready, training=False).numpy()),
            "Synthetic legacy topology did not restore",
        )
        with h5py.File(h5, "r") as handle:
            weights = handle.get("model_weights", handle)
            receipts[h5.name] = {
                "weight_group": weights.name,
                "has_config_metadata": "model_config" in handle.attrs,
                "legacy_weight_layer_entries": len(weights.attrs["layer_names"]),
            }
    return {
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "h5py": h5py.__version__,
        "exact_author_decoder_with_fabricated_encoder_features": True,
        "real_author_mobilevit_dependency_available": importlib.util.find_spec(
            "keras_cv_attention_models"
        )
        is not None,
        "real_author_mobilevit_graph_tested": False,
        "synthetic_backbone_and_decoder_params": model.count_params(),
        "synthetic_output_shape": list(reference.shape),
        "synthetic_h5_topology_restores_exactly": receipts,
        "serialized_model_config_executed": False,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "source", "record-json", "scratch", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    lock = read(args.lock, LOCK_SHA)
    require(
        all(
            hash_file(args.source / path) == digest
            for path, digest in lock["author_source_sha256"].items()
        ),
        "Exact author source changed",
    )
    record = read(args.record_json, lock["public_record"]["metadata_sha256"])
    asset = lock["single_proposed_asset"]
    (member,) = [row for row in record["files"] if row["key"] == asset["name"]]
    require(
        record["id"] == lock["public_record"]["id"]
        and record["metadata"]["access_right"] == lock["public_record"]["access"]
        and record["metadata"]["license"]["id"] == lock["public_record"]["license"]
        and member["size"] == asset["bytes"]
        and member["checksum"] == f"md5:{asset['md5']}"
        and member["links"]["self"] == asset["url"],
        "Exact public stroma asset identity changed",
    )
    prepared = rgb_and_gate_contract(args.source / "Scripts/evaluate_pipeline.py")
    output = decoder_probe(args, prepared)
    write(
        args.output,
        {
            "experiment": "E408",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": hash_file(Path(__file__)),
            "author_rgb_f32_divided_by_255_and_256px_tiling_match": True,
            "author_inclusive_sigmoid_gate_at_point_five_reproduced": True,
            "official_checkpoint_bytes_read": 0,
            "image_or_label_bytes_read": 0,
        }
        | output,
    )


if __name__ == "__main__":
    main()
