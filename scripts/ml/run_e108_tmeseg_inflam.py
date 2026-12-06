"""Score only the pinned TMEseg inflammation channel on the sealed E81 fields."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import tensorflow as tf
from PIL import Image

from scripts.ml.run_tmeseg_breast_cpu import (
    RECORDS,
    configure,
    digest,
    load_model,
    predict,
    require_hash,
)


FIELDS_SHA = "422859dca997950b866c2a62a46c5fcca082f3d7c61ced6dc934c2d1ff7a06bc"
E89_MANIFEST_SHA = "2b6254ee9ab7fbdec1500be41dff6d980cba185c83108cbb201df8c23cdf7d3e"
FIELD_IDS = tuple(f"F{i:02d}" for i in range(1, 13))
CHANNEL = 3


def run(args):
    begun = perf_counter()
    require_hash(args.protocol, args.protocol_sha256)
    require_hash(args.fields, FIELDS_SHA)
    require_hash(args.e89_inference, E89_MANIFEST_SHA)
    frozen = json.loads(args.fields.read_bytes())["fields"]
    prior = json.loads(args.e89_inference.read_bytes())["fields"][0]
    if (
        tuple(item["field"] for item in frozen) != FIELD_IDS
        or prior["field"] != FIELD_IDS[0]
    ):
        raise ValueError("The sealed E81 field roster or E89 parity field changed")
    parity_path = Path(prior["posterior_path"])
    require_hash(parity_path, prior["posterior_sha256"])
    with np.load(parity_path, allow_pickle=False) as reader:
        expected = reader["probabilities"]
    configure(4)
    model, load_report = load_model(args.checkpoint)
    if [model.config.id2label[i] for i in (CHANNEL, 2, 1)] != [
        "inflam",
        "stroma",
        "tumor",
    ]:
        raise ValueError("Unexpected pinned compartment channel map")
    parity = None
    receipts = []
    with TemporaryDirectory(prefix=".e108-inflam-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        for field in frozen:
            name, path = field["field"], Path(field["raster_path"])
            started = perf_counter()
            require_hash(path, field["raster_sha256"])
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (1408, 1408):
                    raise ValueError("Expected the locked 704 µm native-source raster")
                rgb = np.asarray(image)
            mosaic = np.empty((1, 1344, 1344), dtype=np.float32)
            first = name == FIELD_IDS[0]
            if first:
                parity = 0.0
            for y in range(0, 1344, 448):
                for x in range(0, 1344, 448):
                    output = predict(model, rgb[y : y + 512, x : x + 512])
                    mosaic[0, y : y + 448, x : x + 448] = output[CHANNEL]
                    if first:
                        current = expected[:, y : y + 448, x : x + 448]
                        parity = max(
                            parity, float(np.max(np.abs(current - output[[2, 1]])))
                        )
            if first and parity > 1e-6:
                raise ValueError(
                    "Same-forward first-field channels do not reproduce E89"
                )
            file = stage / f"{name}-inflam.npz"
            np.savez_compressed(file, probabilities=mosaic)
            elapsed = perf_counter() - started
            receipts.append(
                {
                    "field": name,
                    "posterior_file": file.name,
                    "posterior_sha256": digest(file),
                    "source_sha256": field["raster_sha256"],
                    "elapsed_seconds": elapsed,
                }
            )
            print(
                f"{name} scored on four CPU threads in {elapsed:.2f} seconds",
                flush=True,
            )
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        manifest = {
            "experiment": "E108",
            "fields_sha256": FIELDS_SHA,
            "protocol_sha256": args.protocol_sha256,
            "worker_sha256": digest(Path(__file__)),
            "checkpoint_identifiers": RECORDS,
            "checkpoint_load_report": load_report,
            "tf_version": tf.__version__,
            "tf_devices": [dev.device_type for dev in tf.config.get_visible_devices()],
            "threads": 4,
            "inferences": len(frozen) * 9,
            "channel": CHANNEL,
            "channel_name": "inflam",
            "posterior_spacing_um": 0.50,
            "elapsed_seconds": perf_counter() - begun,
            "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
            "e89_same_forward_first_field": {
                "source_manifest_sha256": E89_MANIFEST_SHA,
                "posterior_sha256": prior["posterior_sha256"],
                "checked_channels": [2, 1],
                "maximum_abs_delta": parity,
                "bit_exact": parity == 0,
                "prior_channels_not_saved": True,
            },
            "fields": receipts,
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        stage.rename(args.output)


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "fields", "e89-inference", "protocol", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--protocol-sha256", required=True)
    args = cli.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        cli.error("Expected new output under an existing protected directory")
    run(args)


if __name__ == "__main__":
    main()
