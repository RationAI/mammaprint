"""Run pinned MD Anderson TMEseg weights in an isolated TensorFlow CPU runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import tensorflow as tf
from PIL import Image
from transformers import TFSegformerForSemanticSegmentation


RECORDS = {
    "config.json": (
        1378,
        "c5289f992db1276925dfd65344b8df7233cd9444f3e179540a376991874c7a45",
    ),
    "tf_model.h5": (
        189771228,
        "5c07875e12316ab8abbeb5a15f1d16770d02e0d3bc9392fd3d418dcbc28f2e5a",
    ),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_hash(path, sha256):
    if digest(path) != sha256:
        raise ValueError(f"Pinned hash changed for {path.name}")


def configure(threads):
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)


def load_model(checkpoint):
    for name, (size, sha) in RECORDS.items():
        path = checkpoint / name
        if path.stat().st_size != size:
            raise ValueError(f"Wrong checkpoint size for {name}")
        require_hash(path, sha)
    model, load_info = TFSegformerForSemanticSegmentation.from_pretrained(
        str(checkpoint), local_files_only=True, output_loading_info=True
    )
    if any(load_info.values()):
        raise ValueError(f"Unexpected checkpoint load report: {load_info}")
    if (
        model.config.num_labels != 9
        or model.config.id2label[7] != "blood_vessel"
        or model.config.id2label[8] != "blood"
    ):
        raise ValueError("Pinned label channel map changed")
    return model, load_info


def predict(model, roi):
    x = np.moveaxis(roi.astype(np.float32) / 255.0, -1, 0)[None, ...]
    logits = model(pixel_values=tf.convert_to_tensor(x), training=False).logits
    if logits.shape != (1, 9, 128, 128):
        raise ValueError(f"Unexpected output shape: {logits.shape}")
    tf.debugging.assert_all_finite(logits, "Nonfinite SegFormer logits")
    area = tf.image.resize(
        tf.transpose(logits, [0, 2, 3, 1]), (512, 512), method="bilinear"
    )
    prob = tf.nn.softmax(area, axis=-1)[0, 32:480, 32:480].numpy().transpose(2, 0, 1)
    if (
        prob.shape != (9, 448, 448)
        or not np.isfinite(prob).all()
        or prob.min() < 0
        or prob.max() > 1
    ):
        raise ValueError("Invalid central softmax probabilities")
    np.testing.assert_allclose(prob.sum(axis=0), 1.0, atol=1e-6)
    return prob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "fields", "protocol", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fields", "protocol"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    started = perf_counter()
    if args.output.exists() or args.threads < 1:
        raise ValueError("Expected a new output directory and positive thread count")
    require_hash(args.fields, args.fields_sha256)
    require_hash(args.protocol, args.protocol_sha256)
    fields = json.loads(args.fields.read_bytes())["fields"]
    cases = [f["case"] for f in fields]
    if tuple(cases) != ("breast_s0", "breast_s1", "breast_s3", "breast_s6"):
        raise ValueError("The four E74 fields changed")
    configure(args.threads)
    model, load_info = load_model(args.checkpoint)
    predict(model, np.zeros((512, 512, 3), dtype=np.uint8))
    scores, timing = [], []
    for field in fields:
        path = Path(field["rgb_path"])
        require_hash(path, field["rgb_sha256"])
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (1344, 1344):
                raise ValueError("Expected exact 1344x1344 RGB source")
            roi = np.asarray(image.crop((416, 416, 928, 928)))
        tick = perf_counter()
        scores.append(predict(model, roi))
        timing.append({"case": field["case"], "seconds": perf_counter() - tick})
    with TemporaryDirectory(prefix=".e75-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        output = stage / "registered-posteriors.npz"
        np.savez_compressed(output, cases=cases, probabilities=np.stack(scores))
        manifest = {
            "fields_sha256": args.fields_sha256,
            "protocol_sha256": args.protocol_sha256,
            "checkpoints": RECORDS,
            "script_sha256": digest(Path(__file__)),
            "tf_version": tf.__version__,
            "label_map": model.config.id2label,
            "load_info": load_info,
            "threads": args.threads,
            "timing": timing,
            "elapsed_seconds": perf_counter() - started,
            "artifacts": {output.name: digest(output)},
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        stage.rename(args.output)


if __name__ == "__main__":
    main()
