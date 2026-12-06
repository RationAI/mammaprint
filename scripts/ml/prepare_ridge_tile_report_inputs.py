"""Write the ridge checkpoint and the exact L2 CM5 training tile mean for the tile report.

CPU only, no MLflow. The training tile mean is the tile-count-weighted average of the
cached per-slide raw means over the mapping's training slides: it equals the mean of
every training tile without streaming the embeddings.

Usage: python -m scripts.ml.prepare_ridge_tile_report_inputs --config prep-config.json
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(entry: dict) -> Path:
    path = Path(entry["path"])
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    cfg = json.loads(parser.parse_args().config.read_text())
    output = Path(cfg["output_root"])
    output.mkdir(parents=True, exist_ok=True)

    mapping = pd.read_csv(checked(cfg["mapping"]), dtype=str)
    mapping["slide_id"] = mapping["path"].map(lambda value: Path(value).stem)
    train = set(mapping.loc[mapping["split"] == "train", "slide_id"])
    table = pq.read_table(checked(cfg["dev_stats"]), columns=["slide_id", "mean_raw", "tile_count"])
    total = np.zeros(int(cfg["feature_dim"]), dtype=np.float64)
    tiles = slides = 0
    for slide, vector, count in zip(
        table.column("slide_id").to_pylist(),
        table.column("mean_raw").to_pylist(),
        table.column("tile_count").to_pylist(),
        strict=True,
    ):
        if slide in train and count and vector is not None:
            total += np.asarray(vector, dtype=np.float64) * int(count)
            tiles += int(count)
            slides += 1
    if slides != int(cfg["expected_training_slides"]):
        raise SystemExit(f"Expected {cfg['expected_training_slides']} training slides, got {slides}")
    baseline = output / "training-tile-mean.npz"
    np.savez(baseline, mean=total / tiles, tile_count=np.int64(tiles), slides=np.int64(slides))

    checkpoint = output / "ridge-l2-cm5-e49.ckpt"
    checkpoint.write_bytes(base64.b64decode(Path(cfg["checkpoint_b64"]).read_text()))
    if sha256(checkpoint) != cfg["checkpoint_sha256"]:
        raise SystemExit("Checkpoint checksum mismatch after writing")

    manifest = {
        "checkpoint": {"path": str(checkpoint), "sha256": sha256(checkpoint)},
        "baseline": {"path": str(baseline), "sha256": sha256(baseline),
                     "training_slides": slides, "tile_count": tiles},
        "sources": {name: cfg[name] for name in ("mapping", "dev_stats")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
