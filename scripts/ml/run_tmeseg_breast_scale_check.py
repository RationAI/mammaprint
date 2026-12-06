"""Replay the frozen TMEseg checkpoint at the 0.44 µm companion input scale."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import tensorflow as tf
from PIL import Image

from scripts.ml.run_tmeseg_breast_cpu import configure, digest, load_model, require_hash


def align_logits(logits):
    # Match the 0.5 µm common grid to source pixel centers of the 0.44 µm raster.
    extent = 512 * 0.44
    shift = (extent - 224) / 2
    coord = ((np.arange(448) + 0.5) * 0.5 + shift) / 0.44 - 0.5
    before = np.floor(coord).astype(int)
    fraction = (coord - before).astype(np.float32)
    if before[0] < 0 or before[-1] >= 511:
        raise ValueError("The common measurement grid exceeds the adapter field")
    vertical = (
        logits[before] * (1 - fraction[:, None, None])
        + logits[before + 1] * fraction[:, None, None]
    )
    return (
        vertical[:, before] * (1 - fraction[None, :, None])
        + vertical[:, before + 1] * fraction[None, :, None]
    )


def main():
    parser = argparse.ArgumentParser(
        description="Apply the published TMEseg weights at the fixed 0.44-µm companion scale."
    )
    for name in ("adapter", "fields", "protocol", "model", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("adapter", "fields", "protocol"):
        parser.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Expected a new output directory")
    start = perf_counter()
    require_hash(args.adapter, args.adapter_sha256)
    require_hash(args.fields, args.fields_sha256)
    require_hash(args.protocol, args.protocol_sha256)
    original = json.loads(args.fields.read_bytes())["fields"]
    adapter = json.loads(args.adapter.read_bytes())
    if (
        (adapter["width_px"], adapter["height_px"]) != (512, 512)
        or adapter["mpp"] != 0.44
        or adapter["transform"]["e76_same_center_xy_e74_core_um"] != [112, 112]
    ):
        raise ValueError("The fixed companion input geometry changed")
    fields = adapter["fields"]
    cases = [f["case"] for f in original]
    if cases != [f["case"] for f in fields] or len(cases) != 4:
        raise ValueError("The second adapter changes the target roster")
    configure(4)
    model, load_info = load_model(args.model)
    scores, timing = [], []
    for field in fields:
        tick = perf_counter()
        path = Path(field["rgb_path"])
        require_hash(path, field["rgb_sha256"])
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (512, 512):
                raise ValueError("Wrong adapter raster")
            x = np.moveaxis(np.asarray(image, dtype=np.float32) / 255, -1, 0)[None, ...]
        scores_raw = model(pixel_values=tf.convert_to_tensor(x), training=False).logits
        if scores_raw.shape != (1, 9, 128, 128):
            raise ValueError("Wrong raw SegFormer output shape")
        tf.debugging.assert_all_finite(scores_raw, "Nonfinite raw SegFormer logits")
        native = tf.image.resize(
            tf.transpose(scores_raw, [0, 2, 3, 1]), (512, 512), method="bilinear"
        )[0].numpy()
        shared = align_logits(native)
        prob = tf.nn.softmax(shared, axis=-1).numpy().transpose(2, 0, 1)
        if prob.shape != (9, 448, 448) or not np.isfinite(prob).all():
            raise ValueError("Wrong projected grid")
        np.testing.assert_allclose(prob.sum(axis=0), 1.0, atol=1e-6)
        scores.append(prob)
        timing.append({"case": field["case"], "seconds": perf_counter() - tick})
    with TemporaryDirectory(prefix=".e76-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        path = stage / "registered-posteriors.npz"
        np.savez_compressed(path, cases=cases, probabilities=np.stack(scores))
        manifest = {
            "adapter_sha256": args.adapter_sha256,
            "fields_sha256": args.fields_sha256,
            "protocol_sha256": args.protocol_sha256,
            "script_sha256": digest(Path(__file__)),
            "label_map": model.config.id2label,
            "load_info": load_info,
            "tf_version": tf.__version__,
            "timing": timing,
            "input_um_per_pixel": 0.44,
            "common_output_um_per_pixel": 0.5,
            "threads": 4,
            "elapsed_seconds": perf_counter() - start,
            "artifacts": {path.name: digest(path)},
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        stage.rename(args.output)


if __name__ == "__main__":
    main()
