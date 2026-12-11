"""Embed the L1 CM5 residual90 development tiles with native Prov-GigaPath ViT-g/14 (E573 / I06).

One round-robin shard of the 1,732-slide development roster per GPU Job. The
worker:

1. verifies the pinned frozen L1 CM5 selection manifest and restricts it to this
   shard's training and validation slides before any tile table is extracted
   (reusing the E584 stage-1 selection code unchanged);
2. keeps the residual90 tiles (``residual_overlap > 0.90``, the E562 rule) and
   writes them as a filtered frozen selection on scratch, read through
   ``preprocessing.resolution_embeddings.ResolutionTiles`` at level 1 (224 px);
3. loads the pinned Prov-GigaPath tile encoder (``prov-gigapath/prov-gigapath``
   at HF commit ``64f9e26c15019f2d4f6d9113c6822f88bb16b01b``) through
   ``preprocessing.tile_encoders.ProvGigaPath`` in FP32 with TF32 off and
   ImageNet RGB normalization on the direct 224 x 224 crops (no Resize 256 +
   CenterCrop 224, preserving the exact E562/E563 FOV), and verifies the
   1,536-dim ViT-g/14 layout;
4. coordinate parity gate: checks the first two slides of the shard against the
   stored E562 H-optimus-1 residual90 archive before reading any other slide,
   confirming exact residual90 tile counts and (x, y) coordinate identity;
5. publishes one Parquet per slide (``x``, ``y``, ``embedding`` as 1,536 float32
   in frozen-selection order) to its own MLflow run in experiment 3, journals
   progress on the project volume so an interrupted shard resumes in the same
   run, and finishes with ``metadata/shard_manifest.json``.

The test split is never opened and labels are never read. The printed aggregate
holds no slide identifiers.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import (
    _local_dir,
    _staged_file,
    digest,
    file_digest,
    write_json,
)
from scripts.ml import run_e584_h1_laplacian_scores as selection
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates


EXPERIMENT = "E573"
EXPERIMENT_ID = "3"
WORKFLOW = "e573-l1-cm5-residual90-prov-gigapath-tiles"
ENCODER = "prov_gigapath"
MODEL_ID = "prov-gigapath/prov-gigapath"
REVISION = "64f9e26c15019f2d4f6d9113c6822f88bb16b01b"
WIDTH = 1536
GRID = (14, 14)  # config.json sets img_size=224, patch_size=16 -> 14x14 patches
READOUT = "timm_pooled_1536_direct_224_imagenet_fp32"
GATE_SLIDES = 2
STRIDE = selection.STRIDE
EMBEDDING_SCHEMA = pa.schema(
    [
        ("x", pa.int64()),
        ("y", pa.int64()),
        ("embedding", pa.list_(pa.float32(), WIDTH)),
    ]
)
BASELINE_URI = re.compile(
    r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts/"
    r"cancer_mask_5_h_optimus_1_qc_residual90/embeddings_(train|val)"
)


def check_layout(module, embed_dim: int = WIDTH) -> dict:
    """Verify the loaded Prov-GigaPath timm ViT-g/14 tile encoder layout."""
    from torch import nn

    found = {
        "has_class_token": bool(getattr(module, "has_class_token", False)),
        "grid_size": list(int(v) for v in module.patch_embed.grid_size),
        "embed_dim": int(module.embed_dim),
        "num_classes": int(getattr(module, "num_classes", 0)),
        "head_identity": isinstance(getattr(module, "head", nn.Identity()), nn.Identity),
        "architecture": str((getattr(module, "pretrained_cfg", None) or {}).get("architecture", "")),
    }
    if (
        not found["has_class_token"]
        or tuple(found["grid_size"]) != GRID
        or found["embed_dim"] != embed_dim
        or found["num_classes"] != 0
        or not found["head_identity"]
    ):
        raise ValueError(f"Unexpected Prov-GigaPath tile encoder layout: {found}")
    return found


class VerifiedProvGigaPath:
    """Wrap ProvGigaPath with layout verification and strict output checking."""

    def __init__(self, module, embed_dim: int = WIDTH):
        self.module = module
        self.embed_dim = embed_dim
        self.layout = check_layout(module, embed_dim)

    def __call__(self, images):
        features = self.module(images)
        if features.shape != (images.shape[0], self.embed_dim):
            raise ValueError(
                f"Unexpected Prov-GigaPath feature shape {tuple(features.shape)}"
            )
        return features


def load_model(device):
    """Load Prov-GigaPath tile encoder through the production loader at the pinned SHA."""
    import torch

    from preprocessing.tile_encoders import ProvGigaPath

    encoder = ProvGigaPath(revision=REVISION)
    if encoder.spec.model_id != MODEL_ID or encoder.embed_dim != WIDTH:
        raise ValueError(f"Unexpected Prov-GigaPath spec {encoder.spec}")
    module = encoder.module.eval().to(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return VerifiedProvGigaPath(module, WIDTH)


def residual90_table(table: pa.Table) -> pa.Table:
    """Residual90 rows of a frozen tile table, in selection order (the E562 rule)."""
    column = table[selection.RESIDUAL_COLUMN].combine_chunks()
    if column.null_count or column.type != pa.float64():
        raise ValueError("Expected non-null float64 residual scores")
    kept = table.filter(pa.array(column.to_numpy() > selection.RESIDUAL_CUTOFF))
    xy = coordinates(kept, STRIDE, "residual90 tile table")
    if not len(xy) or not np.array_equal(xy, selection.residual90(table)):
        raise ValueError("A development slide has no residual90 tile")
    return kept


def filtered_selection(tables: dict, entries: dict, root: Path) -> dict[str, dict]:
    """Write residual90 tile tables as a scratch selection for ``ResolutionTiles``."""
    from preprocessing.embedding_selection import selection_digest

    (root / "tiles").mkdir(parents=True, exist_ok=True)
    slides = {}
    for slide, table in tables.items():
        kept = residual90_table(table)
        pq.write_table(kept, root / "tiles" / f"{slide}.parquet")
        entry = entries[slide]
        slides[slide] = {
            "slide_id": slide,
            "split": entry["split"],
            "path": selection._source_path(entry["path"]),
            "level": entry["level"],
            "tile_extent_x": entry["tile_extent_x"],
            "tile_extent_y": entry["tile_extent_y"],
            "source_stat": entry.get("source_stat"),
            "tile_count": kept.num_rows,
            "selection_tiles": entry["tile_count"],
            "selection_digest": selection_digest(kept),
            "xy": coordinates(kept, STRIDE, "residual90 tile table"),
        }
    return slides


def embed(model, slides: list[dict], root: Path, device, batch_size: int, workers: int):
    """Yield ``(slide, features)`` in order; any unreadable tile stops the shard."""
    import torch
    from torch.utils.data import DataLoader

    from preprocessing.resolution_embeddings import (
        ResolutionTiles,
        _collate,
        _normalize,
    )
    from preprocessing.tile_encoders import ENCODERS

    spec = ENCODERS[ENCODER]
    dataset = ResolutionTiles(
        root, [{k: v for k, v in s.items() if k != "xy"} for s in slides], {}
    )
    extra = (
        {
            "prefetch_factor": 2,
            "persistent_workers": True,
            "multiprocessing_context": "spawn",
            "timeout": 300,
        }
        if workers
        else {}
    )
    cuda = device.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=cuda,
        collate_fn=_collate,
        **extra,
    )
    mean = torch.tensor(spec.mean, device=device) * 255
    scale = (torch.tensor(spec.std, device=device) * 255).reciprocal()
    group, features = -1, None
    with torch.inference_mode():
        for images, keys, _ in loader:
            vectors = None
            if images is not None:
                encoded = model(
                    _normalize(images.to(device, non_blocking=cuda), mean, scale)
                )
                if encoded.shape != (images.shape[0], WIDTH):
                    raise ValueError(f"Unexpected feature shape {tuple(encoded.shape)}")
                vectors = encoded.float().cpu().numpy()
            for position, (index, offset, error) in enumerate(keys):
                if error is not None:
                    raise ValueError("A residual90 tile could not be read")
                if index != group:
                    group = index
                    features = np.empty(
                        (slides[index]["tile_count"], WIDTH), np.float32
                    )
                features[offset] = vectors[position]
                if offset + 1 == len(features):
                    if not np.isfinite(features).all():
                        raise ValueError("Nonfinite tile features")
                    yield slides[index], features


def slide_table(xy: np.ndarray, features: np.ndarray) -> pa.Table:
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(features.ravel()), WIDTH)
    return pa.table(
        {"x": xy[:, 0], "y": xy[:, 1], "embedding": vectors}, schema=EMBEDDING_SCHEMA
    )


def coordinates_sha256(xy: np.ndarray) -> str:
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    return hashlib.sha256(xy[order].astype("<i8").tobytes()).hexdigest()


def open_baseline(uris: dict) -> dict:
    if set(uris) != set(selection.SPLITS):
        raise ValueError("Expected only the E562 train and validation archives")
    for split in selection.SPLITS:
        uri = uris[split]
        if not isinstance(uri, str) or not uri or "<" in uri:
            raise ValueError("The E562 baseline archive URI is unpublished")
        match = BASELINE_URI.fullmatch(uri)
        if (match is None or match[1] != split) and _local_dir(uri) is None:
            raise ValueError("The E562 baseline archive URI is unexpected")
    return {split: Archive.open(uris[split]) for split in selection.SPLITS}


def coordinate_parity(xy: np.ndarray, features: np.ndarray, stored: pa.Table) -> dict:
    """Confirm exact coordinate and tile-count parity with the stored E562 bag."""
    stored_xy = coordinates(stored, STRIDE, "E562 baseline bag")
    if len(stored_xy) != len(xy):
        raise ValueError("The E562 bag holds a different residual90 tile count")
    mine = np.lexsort((xy[:, 1], xy[:, 0]))
    theirs = np.lexsort((stored_xy[:, 1], stored_xy[:, 0]))
    if not np.array_equal(xy[mine], stored_xy[theirs]):
        raise ValueError("The E562 bag holds different residual90 coordinates")
    norms = np.linalg.norm(features.astype(np.float64), axis=1)
    if not np.isfinite(norms).all() or float(norms.min()) <= 0.0:
        raise ValueError("Degenerate zero or nonfinite Prov-GigaPath tile vectors")
    return {
        "tiles": len(xy),
        "coordinates_match": True,
        "min_l2_norm": float(norms.min()),
        "mean_l2_norm": float(norms.mean()),
        "max_l2_norm": float(norms.max()),
    }


def baseline_table(archives: dict, slide: dict, scratch: Path) -> pa.Table:
    archive = archives[slide["split"]]
    if slide["slide_id"] not in archive.files:
        raise ValueError("The E562 archive lacks a development slide")
    return archive.table(slide["slide_id"], scratch, ["x", "y"])


def shard_run(client, state: Path, tags: dict[str, str]) -> str:
    marker = state / "identity.json"
    if marker.is_file():
        old = json.loads(marker.read_bytes())
        if old["tags"] != tags:
            raise ValueError("Existing shard state has a different identity")
        run = client.get_run(old["run_id"])
        if run.info.status not in ("RUNNING", "FAILED"):
            raise ValueError("The shard run already finished")
    else:
        run = client.create_run(
            EXPERIMENT_ID,
            tags=tags,
            run_name=f"E573 Prov-GigaPath L1 CM5 residual90 shard {tags['shard']}",
        )
        write_json(marker, {"run_id": run.info.run_id, "tags": tags})
    expected = f"mlflow-artifacts:/{EXPERIMENT_ID}/{run.info.run_id}/artifacts"
    if (
        run.info.experiment_id != EXPERIMENT_ID
        or run.info.artifact_uri.rstrip("/") != expected
    ):
        raise ValueError("The shard run resolved outside experiment 3")
    return run.info.run_id


def summarize(rows: list[dict]) -> dict:
    return {
        split: {
            "slides": len(chosen),
            "selection_tiles": sum(row["selection_tiles"] for row in chosen),
            "residual90_tiles": sum(row["tiles"] for row in chosen),
            "bytes": sum(row["bytes"] for row in chosen),
        }
        for split in selection.SPLITS
        if (chosen := [row for row in rows if row["split"] == split])
    }


def run(
    config: dict,
    shard: int,
    shards: int,
    state: Path,
    scratch: Path,
    *,
    batch_size: int = 64,
    workers: int = 6,
    device: str = "cuda:0",
    client=None,
    model_factory=load_model,
) -> dict:
    import torch

    if config["reference_roster"]["sha256"] != selection.ROSTER_SHA256:
        raise ValueError("Expected the pinned development roster")
    if config["selection"] != {
        "uri": selection.SELECTION_URI,
        "manifest_sha256": selection.MANIFEST_SHA256,
        "digest": selection.SELECTION_DIGEST,
    }:
        raise ValueError("Expected the pinned frozen L1 CM5 selection")
    if config["encoder"] != {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "readout": READOUT,
    }:
        raise ValueError("Expected the pinned Prov-GigaPath revision and readout")
    started = perf_counter()
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this allocation")
    if client is None:
        from mlflow import MlflowClient

        client = MlflowClient()
    roster = load_reference_roster(config)
    order = selection.shard_slides(roster, shard, shards)
    scratch.mkdir(parents=True, exist_ok=True)
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (
        (state / "shard.lock").open("a") as exclusive,
        TemporaryDirectory(prefix="e573-", dir=scratch) as temp,
    ):
        fcntl.flock(exclusive.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = Path(temp)
        uri = config["selection"]["uri"]
        with _staged_file(uri, _local_dir(uri), "manifest.json", None, work) as path:
            manifest = selection.load_manifest(path)
        entries = selection.shard_entries(manifest, roster, order)
        del manifest
        with _staged_file(uri, _local_dir(uri), "frozen.tar.gz", None, work) as path:
            tables = selection.extract_tiles(path, entries, work)
        slides = filtered_selection(tables, entries, work / "selection")
        del tables
        baseline = open_baseline(config["baseline_archive"]["uris"])
        tags = {
            "workflow": WORKFLOW,
            "experiment": EXPERIMENT,
            "shard": str(shard),
            "shards": str(shards),
            "encoder": ENCODER,
            "model_id": MODEL_ID,
            "encoder_revision": REVISION,
            "readout": READOUT,
            "feature_dim": str(WIDTH),
            "selection_run_id": selection.SELECTION_RUN,
            "selection_digest": selection.SELECTION_DIGEST,
            "roster_sha256": selection.ROSTER_SHA256,
            "rule": f"{selection.RESIDUAL_COLUMN} > {selection.RESIDUAL_CUTOFF}",
            "slides_sha256": digest(order),
        }
        run_id = shard_run(client, state, tags)
        journal_path = state / "progress.jsonl"
        done = selection.load_journal(journal_path)
        if set(done) - set(order):
            raise ValueError("The journal names slides outside this shard")
        gate = order[:GATE_SLIDES]
        if any(s in done and "coord_parity" not in done[s] for s in gate):
            raise ValueError("A journaled gate slide lacks its coordinate parity record")
        passes = [
            [slides[s] for s in gate if s not in done],
            [slides[s] for s in order[GATE_SLIDES:] if s not in done],
        ]
        todo = sum(len(p) for p in passes)
        environment = {}
        outputs = work / "embeddings"
        outputs.mkdir()
        try:
            if todo:
                model = model_factory(target)
                environment = {
                    "layout": model.layout,
                    "torch": torch.__version__,
                    "device": torch.cuda.get_device_name(target)
                    if target.type == "cuda"
                    else "cpu",
                }
                batches = (
                    item
                    for chosen in passes
                    if chosen
                    for item in embed(
                        model, chosen, work / "selection", target, batch_size, workers
                    )
                )
                with journal_path.open("a", encoding="utf-8") as journal:
                    for index, (slide, features) in enumerate(batches, start=1):
                        tick = perf_counter()
                        name = slide["slide_id"]
                        row = {
                            "slide_id": name,
                            "split": slide["split"],
                            "selection_tiles": slide["selection_tiles"],
                            "tiles": slide["tile_count"],
                            "coordinates_sha256": coordinates_sha256(slide["xy"]),
                        }
                        if name in gate:
                            stored = baseline_table(baseline, slide, work)
                            row["coord_parity"] = coordinate_parity(
                                slide["xy"], features, stored
                            )
                        output = outputs / f"{name}.parquet"
                        pq.write_table(slide_table(slide["xy"], features), output)
                        client.log_artifact(
                            run_id, str(output), artifact_path="embeddings"
                        )
                        row |= {
                            "sha256": file_digest(output),
                            "bytes": output.stat().st_size,
                            "publish_seconds": perf_counter() - tick,
                        }
                        output.unlink()
                        journal.write(json.dumps(row, sort_keys=True) + "\n")
                        journal.flush()
                        os.fsync(journal.fileno())
                        done[name] = row
                        if index % 25 == 0 or index == todo:
                            print(f"Embedded {index}/{todo} slides.", flush=True)
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        rows = [done[s] for s in order]
        if any(
            row["tiles"] != slides[row["slide_id"]]["tile_count"]
            or row["coordinates_sha256"]
            != coordinates_sha256(slides[row["slide_id"]]["xy"])
            for row in rows
        ):
            client.set_terminated(run_id, status="FAILED")
            raise ValueError("The journal differs from the residual90 selection")
        listing = {
            Path(item.path).name: item.file_size
            for item in client.list_artifacts(run_id, "embeddings")
            if not item.is_dir
        }
        if listing != {f"{row['slide_id']}.parquet": row["bytes"] for row in rows}:
            client.set_terminated(run_id, status="FAILED")
            raise ValueError(
                "The published embedding inventory differs from the journal"
            )
        shard_manifest = {
            "experiment": EXPERIMENT,
            "tags": tags,
            "schema": [f"{f.name}:{f.type}" for f in EMBEDDING_SCHEMA],
            "environment": environment,
            "slides": rows,
        }
        path = work / "shard_manifest.json"
        write_json(path, shard_manifest)
        client.log_artifact(run_id, str(path), artifact_path="metadata")
        client.set_terminated(run_id, status="FINISHED")
    parity = [done[s]["coord_parity"] for s in order[:GATE_SLIDES]]
    aggregate = {
        "experiment": EXPERIMENT,
        "stage": "prov-gigapath-tile-embeddings",
        "shard": shard,
        "shards": shards,
        "run_id": run_id,
        "test_inputs": [],
        "readout": READOUT,
        "feature_dim": WIDTH,
        "splits": summarize(rows),
        "coord_parity": {
            "slides": len(parity),
            "tiles": sum(p["tiles"] for p in parity),
            "all_matched": all(p["coordinates_match"] for p in parity),
            "min_l2_norm": min(p["min_l2_norm"] for p in parity),
            "max_l2_norm": max(p["max_l2_norm"] for p in parity),
        },
        "elapsed_seconds": perf_counter() - started,
    }
    write_json(state / "receipt.json", aggregate)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(
        json.loads(args.config.read_bytes()),
        args.shard,
        args.shards,
        args.state,
        args.scratch,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
