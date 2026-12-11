"""Embed the L1 CM5 residual90 tiles with H-optimus-1 as CLS plus mean patch token (E568).

One round-robin shard of the 1,732-slide development roster per GPU Job. The
worker:

1. verifies the pinned frozen L1 CM5 selection manifest and cuts it to this
   shard's training and validation slides before any tile table is extracted
   (the E584 stage-1 selection code, reused unchanged);
2. keeps the residual90 tiles (``residual_overlap > 0.90``, the E562 rule) and
   writes them as a filtered frozen selection on scratch, so tiles are read by the
   unchanged production reader (``preprocessing.resolution_embeddings.ResolutionTiles``,
   ratiopath ``read_tile`` at the stored level-1 coordinates);
3. loads H-optimus-1 at the pinned revision through the production loader
   (``preprocessing.tile_encoders.HOptimus``: timm, ``init_values=1e-5``,
   ``dynamic_img_size=False``, the H-optimus RGB mean and std, FP32, TF32 off) and
   checks the token layout: 1 CLS token, 4 register tokens and a 16 x 16 grid of
   256 patch tokens after the final norm, ``global_pool='token'`` and identity
   ``fc_norm`` and ``head``;
4. reads out each tile as the CLS token (values 0-1,535) followed by the mean of
   the 256 patch tokens (values 1,536-3,071), excluding the register tokens. On
   the first batch the CLS half must equal the model's own pooled output bit for
   bit, so the CLS half is exactly the stored E562 readout;
5. parity gate: the first two slides of the shard are embedded first and every
   tile's CLS half is compared with the stored E562 H-optimus-1 residual90 vector
   at the same coordinate. The shard stops unless every tile is within a relative
   L2 error of 1e-3;
6. publishes one Parquet per slide (``x``, ``y``, ``embedding`` as 3,072 float32,
   the residual90 tiles in frozen-selection order) to its own MLflow run in
   experiment 3, journals progress on the project volume so an interrupted shard
   resumes in the same run, and finishes with a private shard manifest.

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
    _matrix,
    _staged_file,
    digest,
    file_digest,
    write_json,
)
from scripts.ml import run_e584_h1_laplacian_scores as selection
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates


EXPERIMENT = "E568"
EXPERIMENT_ID = "3"
WORKFLOW = "e568-l1-cm5-residual90-h1-cls-patchmean"
ENCODER = "h_optimus_1"
MODEL_ID = "bioptimus/H-optimus-1"
REVISION = "73eae5560d9850d978f7289a1585a91a90dd7cf1"
ARCHITECTURE = "vit_giant_patch14_reg4_dinov2"
HALF = 1536
WIDTH = 2 * HALF
REGISTERS = 4
PREFIX_TOKENS = 1 + REGISTERS
GRID = (16, 16)
PATCHES = GRID[0] * GRID[1]
READOUT = "concat(norm(tokens)[:, 0], norm(tokens)[:, 5:261].mean(1))"
PARITY_SLIDES = 2
PARITY_REL_TOL = 1e-3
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


# ------------------------------------------------------------------ readout


def readout(tokens):
    """CLS token followed by the mean of the patch tokens; registers excluded."""
    if tokens.ndim != 3 or tokens.shape[1] != PREFIX_TOKENS + PATCHES:
        raise ValueError(f"Unexpected token shape {tuple(tokens.shape)}")
    import torch

    return torch.cat([tokens[:, 0], tokens[:, PREFIX_TOKENS:].mean(dim=1)], dim=-1)


def check_layout(module, embed_dim: int = HALF) -> dict:
    """The timm ViT must be 1 CLS + 4 registers + 16 x 16 patches, token pooled."""
    from torch import nn

    found = {
        "has_class_token": bool(module.has_class_token),
        "num_prefix_tokens": int(module.num_prefix_tokens),
        "num_reg_tokens": int(module.num_reg_tokens),
        "grid_size": tuple(int(v) for v in module.patch_embed.grid_size),
        "embed_dim": int(module.embed_dim),
        "global_pool": module.global_pool,
        "attn_pool": module.attn_pool is not None,
        "fc_norm_identity": isinstance(module.fc_norm, nn.Identity),
        "head_identity": isinstance(module.head, nn.Identity),
        "final_norm": not isinstance(module.norm, nn.Identity),
    }
    expected = {
        "has_class_token": True,
        "num_prefix_tokens": PREFIX_TOKENS,
        "num_reg_tokens": REGISTERS,
        "grid_size": GRID,
        "embed_dim": embed_dim,
        "global_pool": "token",
        "attn_pool": False,
        "fc_norm_identity": True,
        "head_identity": True,
        "final_norm": True,
    }
    if found != expected:
        raise ValueError(f"Unexpected H-optimus-1 token layout: {found}")
    found["grid_size"] = list(found["grid_size"])
    return found


class ClsPatchMean:
    """Wrap the timm module; the first call proves the CLS half is the pooled output."""

    def __init__(self, module, embed_dim: int = HALF):
        self.module = module
        self.layout = check_layout(module, embed_dim)
        self.checked = False

    def __call__(self, images):
        import torch

        tokens = self.module.forward_features(images)
        if not self.checked:
            pooled = self.module.forward_head(tokens)
            if not torch.equal(pooled, tokens[:, 0]):
                raise ValueError("The CLS half differs from the model's pooled output")
            self.checked = True
        return readout(tokens)


def load_model(device):
    """H-optimus-1 through the production loader at the pinned revision."""
    import torch

    from preprocessing.tile_encoders import HOptimus

    encoder = HOptimus(version=1, revision=REVISION)
    architecture = encoder.module.pretrained_cfg.get("architecture")
    if architecture != ARCHITECTURE or encoder.spec.model_id != MODEL_ID:
        raise ValueError(f"Unexpected H-optimus-1 architecture {architecture!r}")
    module = encoder.module.eval().to(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return ClsPatchMean(module)


# ------------------------------------------------------------------ tiles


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
            # Slides completed earlier in this batch are yielded before a read error
            # stops, so the vector position equals the key position until then.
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


# ------------------------------------------------------------------ parity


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


def cls_parity(xy: np.ndarray, features: np.ndarray, stored: pa.Table) -> dict:
    """Every tile's CLS half against the stored E562 vector at the same coordinate."""
    stored_xy = coordinates(stored, STRIDE, "E562 baseline bag")
    if len(stored_xy) != len(xy):
        raise ValueError("The E562 bag holds a different residual90 tile count")
    mine = np.lexsort((xy[:, 1], xy[:, 0]))
    theirs = np.lexsort((stored_xy[:, 1], stored_xy[:, 0]))
    if not np.array_equal(xy[mine], stored_xy[theirs]):
        raise ValueError("The E562 bag holds different residual90 coordinates")
    reference = _matrix(stored["embedding"].combine_chunks(), HALF)[theirs].astype(
        np.float64
    )
    candidate = features[mine, :HALF].astype(np.float64)
    norms = np.linalg.norm(reference, axis=1)
    relative = np.linalg.norm(candidate - reference, axis=1) / norms
    cosine = (candidate * reference).sum(axis=1) / (
        np.linalg.norm(candidate, axis=1) * norms
    )
    result = {
        "tiles": len(xy),
        "max_relative_l2": float(relative.max()),
        "mean_relative_l2": float(relative.mean()),
        "min_cosine": float(cosine.min()),
        "max_abs_difference": float(np.abs(candidate - reference).max()),
    }
    if not np.isfinite(relative).all() or result["max_relative_l2"] > PARITY_REL_TOL:
        raise ValueError(f"The CLS half differs from the stored E562 vectors: {result}")
    return result


def baseline_table(archives: dict, slide: dict, scratch: Path) -> pa.Table:
    archive = archives[slide["split"]]
    if slide["slide_id"] not in archive.files:
        raise ValueError("The E562 archive lacks a development slide")
    return archive.table(slide["slide_id"], scratch, ["x", "y", "embedding"])


# ------------------------------------------------------------------ run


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
            run_name=f"E568 H1 CLS+patch-mean L1 CM5 residual90 shard {tags['shard']}",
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
    workers: int = 8,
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
        raise ValueError("Expected the pinned H-optimus-1 revision and readout")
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
        TemporaryDirectory(prefix="e568-", dir=scratch) as temp,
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
        gate = order[:PARITY_SLIDES]
        if any(s in done and "cls_parity" not in done[s] for s in gate):
            raise ValueError("A journaled parity slide lacks its parity record")
        # The parity slides are embedded in their own pass, so no tile of another
        # slide is read before the gate passes.
        passes = [
            [slides[s] for s in gate if s not in done],
            [slides[s] for s in order[PARITY_SLIDES:] if s not in done],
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
                            row["cls_parity"] = cls_parity(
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
            "parity_relative_l2_tolerance": PARITY_REL_TOL,
            "environment": environment,
            "slides": rows,
        }
        path = work / "shard_manifest.json"
        write_json(path, shard_manifest)
        client.log_artifact(run_id, str(path), artifact_path="metadata")
        client.set_terminated(run_id, status="FINISHED")
    parity = [done[s]["cls_parity"] for s in order[:PARITY_SLIDES]]
    aggregate = {
        "experiment": EXPERIMENT,
        "stage": "h1-cls-patchmean-embeddings",
        "shard": shard,
        "shards": shards,
        "run_id": run_id,
        "test_inputs": [],
        "readout": READOUT,
        "feature_dim": WIDTH,
        "splits": summarize(rows),
        "cls_parity": {
            "slides": len(parity),
            "tiles": sum(p["tiles"] for p in parity),
            "max_relative_l2": max(p["max_relative_l2"] for p in parity),
            "min_cosine": min(p["min_cosine"] for p in parity),
            "tolerance": PARITY_REL_TOL,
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
    parser.add_argument("--workers", type=int, default=8)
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
