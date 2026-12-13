"""Recompute sampled Midnight tiles on CPU, then publish the E549/E550 split archives.

Steps 4 and 5 of evidence/e549-e550-preregistration.md, run inside the E549 source
tree (commit b5d0fd1) on a CPU Kubas Job:

1. Read 12 frozen L1 CM5 tiles (first, middle and last tile of two training and two
   validation slides) from the source WSIs with the production tile reader, embed
   them on CPU in float32 with both pinned Midnight revisions, and compare them with
   the stored vectors. Every tile must have relative L2 error <= 1e-3.
2. Only if step 1 passes, check that data_mapping.csv assigns every inventoried slide
   to its inventory split, then copy each run's per-slide Parquets byte for byte into
   embeddings_train, embeddings_val and embeddings_test in the same run with
   preprocessing.recover_embedding_splits, and verify names and sizes afterwards.

Logs an aggregate receipt without slide identifiers to metadata/ in each run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from mlflow import MlflowClient

from preprocessing.filter_embeddings import _load_split_map
from preprocessing.reembed_l1_dataset import validate_selection
from preprocessing.resolution_embeddings import ResolutionTiles, _normalize
from preprocessing.tile_encoders import create_encoder, encoder_spec


SELECTION_RUN = "6d2c5bc4b2de4f2b9ef5987a163f2518"
SELECTION_DIGEST = "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
MAPPING = Path("/mnt/projects/mammaprint/data_mapping.csv")
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
RUNS = {
    "midnight_12k": ("d3147a0b31b44c2c9a61f40b96341343", "adc6b15679c981cce6f9b018bbad09d16eeeda9f"),
    "midnight_12k_spectra": ("7ef91c5d98b04701903c08cdcb29f630", "49d0fe82391949964e7248abc0596a50b57a9247"),
}
SPLITS = ("train", "val", "test")
MAX_RELATIVE_L2 = 1e-3
RECEIPT_NAME = "cpu_recompute_and_split_publication.json"


def sample_slides(manifest: dict) -> list[dict]:
    chosen = []
    for split in ("train", "val"):
        slides = sorted(
            (s for s in manifest["slides"] if s["split"] == split and s["tile_count"] > 0),
            key=lambda s: hashlib.sha256(f"e549-e550-cpu:{s['slide_id']}".encode()).hexdigest(),
        )
        chosen += slides[:2]
    return chosen


def read_tiles(selection: Path, slides: list[dict]) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    images, keys = [], []
    for index, slide in enumerate(slides):
        dataset = ResolutionTiles(selection, [slide], {})
        for offset in sorted({0, slide["tile_count"] // 2, slide["tile_count"] - 1}):
            image, _, _, error, _ = dataset[offset]
            if error is not None or image is None:
                raise RuntimeError(f"Tile read failed: {error}")
            images.append(torch.from_numpy(image))
            keys.append((index, offset))
    return torch.stack(images), keys


def recompute(client, images, keys, slides, scratch) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = {}
    for name, (run, revision) in RUNS.items():
        spec = encoder_spec(name)
        mean = torch.tensor(spec.mean) * 255
        scale = (torch.tensor(spec.std) * 255).reciprocal()
        model = create_encoder(name, revision=revision).eval()
        with torch.inference_mode():
            fresh = model(_normalize(images.clone(), mean, scale)).numpy()
        del model
        errors, cosines = [], []
        stored_tables = {}
        for row, (index, offset) in enumerate(keys):
            slide = slides[index]
            if index not in stored_tables:
                (scratch / name).mkdir(exist_ok=True)
                path = client.download_artifacts(
                    run, f"embeddings/{slide['slide_id']}.parquet", str(scratch / name)
                )
                stored_tables[index] = pq.read_table(path, columns=["x", "y", "embedding"])
            table = stored_tables[index]
            selection = pq.read_table(
                scratch / "input" / "selection" / "tiles" / f"{slide['slide_id']}.parquet",
                columns=["x", "y"],
            )
            if (
                table.column("x")[offset].as_py() != selection.column("x")[offset].as_py()
                or table.column("y")[offset].as_py() != selection.column("y")[offset].as_py()
            ):
                raise RuntimeError("Stored tile order differs from the frozen selection")
            stored = np.asarray(table.column("embedding")[offset].as_py(), dtype=np.float32)
            new = fresh[row].astype(np.float32)
            errors.append(float(np.linalg.norm(new - stored) / np.linalg.norm(stored)))
            cosines.append(float(new @ stored / (np.linalg.norm(new) * np.linalg.norm(stored))))
        report[name] = {
            "tiles": len(keys),
            "max_relative_l2": max(errors),
            "min_cosine": min(cosines),
            "passed": max(errors) <= MAX_RELATIVE_L2,
        }
        print(json.dumps({name: report[name]}), flush=True)
    return report


def publish(client, run: str) -> dict:
    destination = Path("/scratch/inventory") / run
    destination.mkdir(parents=True, exist_ok=True)
    inventory = json.loads(
        Path(client.download_artifacts(run, "metadata/l1_inventory.json", str(destination))).read_text()
    )["complete"]
    split_map = _load_split_map(MAPPING)
    if any(split_map.get(slide) != row["split"] for slide, row in inventory.items()):
        raise RuntimeError("data_mapping.csv disagrees with the inventory splits")
    subprocess.run(
        [
            sys.executable, "-m", "preprocessing.recover_embedding_splits",
            "--run-id", run, "--data-mapping", str(MAPPING), "--apply",
        ],
        check=True,
    )
    result = {}
    for split in SPLITS:
        listed = {Path(a.path).stem: a.file_size for a in client.list_artifacts(run, f"embeddings_{split}")}
        expected = {s: row["size"] for s, row in inventory.items() if row["split"] == split}
        if listed != expected:
            raise RuntimeError(f"embeddings_{split} does not match the inventory")
        result[split] = {"slides": len(listed), "bytes": sum(listed.values())}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=Path("/scratch/verify"))
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    with MAPPING.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MAPPING_SHA256:
            raise RuntimeError("data_mapping.csv checksum differs from the pinned value")
    client = MlflowClient()
    args.scratch.mkdir(parents=True)
    archive = client.download_artifacts(SELECTION_RUN, "selection/frozen.tar.gz", str(args.scratch))
    with tarfile.open(archive, "r:gz") as contents:
        contents.extractall(args.scratch / "input", filter="data")
    selection_manifest = args.scratch / "input" / "selection" / "manifest.json"
    manifest = validate_selection(selection_manifest, "cancer_mask_5", SELECTION_DIGEST)
    slides = sample_slides(manifest)
    images, keys = read_tiles(selection_manifest.parent, slides)
    report = {"recompute": recompute(client, images, keys, slides, args.scratch)}
    if not all(item["passed"] for item in report["recompute"].values()):
        print(json.dumps(report), flush=True)
        raise SystemExit("CPU recompute failed; split archives were not published")
    report["publication"] = {}
    for name, (run, _) in RUNS.items():
        report["publication"][name] = {"run_id": run, "splits": publish(client, run)}
    for run, _ in RUNS.values():
        path = args.scratch / "receipts" / run / RECEIPT_NAME
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        client.log_artifact(run, str(path), artifact_path="metadata")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
