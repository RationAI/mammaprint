"""Predict PARSE gene expression for every tile of a frozen L1 selection (E552).

PARSE (Hugging Face ``xusinuo/PARSE``, MIT) maps a 224 x 224 H&E tile to a 768-d
embedding and predicts, per requested gene, one scalar on its processed target
scale (QC-normalised log1p counts, not raw counts). This worker does not execute
the repository's remote code (no ``trust_remote_code``): it rebuilds the
architecture from the reviewed ``model.py``, loads ``model.safetensors`` strictly
and the cached gene embeddings with ``weights_only=True``, and pins every download
by revision and SHA-256. The tile selection and tile reader are the ones used for
the H-optimus-1 CM5 production (``reembed_l1_dataset``, ``resolution_embeddings``).

Outputs per slide: float16 per-tile predictions for the gene subset
(``expression/<slide>.parquet``) and, in ``pooled/slide_expression.parquet``, one
row per slide with ``slide_id``, ``n_tiles``, ``mean_<SYMBOL>`` and ``q90_<SYMBOL>``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from preprocessing.embedding_selection import selection_digest
from preprocessing.resolution_embeddings import (
    ResolutionTiles,
    _collate,
    _selection,
    file_digest,
    lock,
    write_json,
)


if TYPE_CHECKING:
    from mlflow import MlflowClient


WORKFLOW = "l1-parse-expression"
DATASET = "cancer_mask_5"
REPO_ID = "xusinuo/PARSE"
REVISION = "9597738d37bda77c615034ce8873b4332be4aa3c"
# LFS SHA-256 and byte size of the two artifacts the worker loads.
ASSETS = {
    "model.safetensors": (
        "8413ba5f4441efcb8d065c40dc0ec52260f1aebd7b70a10f9426c23b842f5d45",
        1_243_358_668,
    ),
    "gene_embeddings.pt": (
        "f578c83417bb6a0a90b65a5a368c8419aa27a48c507c41f9324aa5e8e66d695c",
        46_410_372,
    ),
}
# Git blob SHA-1 of the remote-code files reviewed at REVISION. They are never imported.
REVIEWED_BLOBS = {
    "config.json": "8004a632bf337785ae3ebc4d7eeb44332c9c9943",
    "configuration_parse.py": "aa4118ecca74316cd77659e83bb454405793ae77",
    "model.py": "61b28c095627bfc64a44051c23a742a5e6254ba3",
    "modeling_parse.py": "36921447552c770d269037e3db7c4186b3971a00",
}
TILE = 224
FEATURE_DIM = 768
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
NORMALIZATION = "imagenet-rgb-uint8-gpu-v1"
PRECISION = "fp16-autocast"
QUANTILE = 0.9
SYMBOL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def read_gene_subset(path: Path) -> list[str]:
    """Symbols of the versioned subset file, in file order, without duplicates."""
    lines = [
        line
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not lines or lines[0].split("\t")[:2] != ["symbol", "group"]:
        raise ValueError(f"{path} lacks the symbol/group header")
    symbols = [line.split("\t")[0] for line in lines[1:]]
    if not symbols or len(symbols) != len(set(symbols)):
        raise ValueError(f"{path} has no genes or duplicate symbols")
    if bad := [s for s in symbols if not SYMBOL.fullmatch(s)]:
        raise ValueError(f"Invalid gene symbols {bad}")
    return symbols


class VisualAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(768, 3072)
        self.fc2 = nn.Linear(3072, 768)
        self.out_norm = nn.LayerNorm(768)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_norm(x + self.fc2(F.gelu(self.fc1(x))))


class ScalarHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(1536, 768)
        self.fc2 = nn.Linear(768, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, image: torch.Tensor, gene: torch.Tensor) -> torch.Tensor:
        hidden = F.gelu(self.fc1(torch.cat((image, gene), -1)))
        return self.fc3(F.gelu(self.fc2(hidden))).squeeze(-1)


class Parse(nn.Module):
    """The released PARSE architecture, copied from ``model.py`` at REVISION."""

    def __init__(self) -> None:
        super().__init__()
        import timm

        self.visual = timm.create_model(
            "vit_large_patch16_224",
            pretrained=False,
            img_size=TILE,
            patch_size=16,
            init_values=1e-5,
            num_classes=0,
        )
        self.visual_head = nn.Sequential(
            nn.Linear(1024, 768), nn.GELU(), nn.Linear(768, 768)
        )
        self.adapter = VisualAdapter()
        self.expression_head = ScalarHead()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        keep = F.normalize(self.visual_head(self.visual(x)), dim=-1)
        return self.adapter(keep).float()

    def predict(self, features: torch.Tensor, genes: torch.Tensor) -> torch.Tensor:
        """``[tiles, genes]``, one expression head call per gene as in the reference."""
        return torch.stack(
            [
                self.expression_head(features, gene.expand(len(features), -1)).float()
                for gene in genes
            ],
            dim=1,
        )


def load_parse_weights(model: Parse, tensors: dict[str, torch.Tensor]) -> Parse:
    """Strictly load the safetensors dictionary, whose keys carry a ``parse.`` prefix."""
    prefix = "parse."
    if bad := [key for key in tensors if not key.startswith(prefix)]:
        raise ValueError(f"Unexpected tensor names {bad[:3]}")
    model.load_state_dict({key[len(prefix) :]: v for key, v in tensors.items()})
    return model.eval().requires_grad_(False)


def gene_matrix(path: Path, symbols: list[str]) -> torch.Tensor:
    """Cached, L2-normalised gene vectors in the requested order (no text encoder)."""
    table = torch.load(path, map_location="cpu", weights_only=True)
    index = {name: i for i, name in enumerate(table["genes"])}
    if missing := [s for s in symbols if s not in index]:
        raise ValueError(f"Genes absent from the PARSE vocabulary: {missing}")
    vectors = table["embeddings"][[index[s] for s in symbols]].float()
    if vectors.shape != (len(symbols), FEATURE_DIM):
        raise ValueError(f"Unexpected gene embedding shape {tuple(vectors.shape)}")
    return F.normalize(vectors, dim=-1)


class Predictor(nn.Module):
    """uint8 RGB tiles ``[N, 224, 224, 3]`` -> float32 expression ``[N, genes]``.

    The reference path is PIL -> Resize(224, bicubic) -> CenterCrop(224) -> ToTensor ->
    Normalize(ImageNet); both resize and crop are identities for 224 px tiles, so the
    same arithmetic is applied on the device.
    """

    def __init__(self, parse: Parse, genes: torch.Tensor) -> None:
        super().__init__()
        self.parse = parse
        self.register_buffer("genes", genes)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1:] != (TILE, TILE, 3):
            raise ValueError("PARSE requires uint8 RGB tiles of shape (N, 224, 224, 3)")
        x = images.permute(0, 3, 1, 2).float().div_(255).sub_(self.mean).div_(self.std)
        device = self.genes.device
        context = (
            torch.autocast("cuda", dtype=torch.float16)
            if device.type == "cuda"
            else nullcontext()
        )
        with context:
            features = self.parse.encode(x)
            return self.parse.predict(features, self.genes).float()


def download_assets(directory: Path, names: tuple[str, ...] = tuple(ASSETS)) -> dict:
    """Fetch the pinned artifacts and verify size and SHA-256 before use."""
    from huggingface_hub import hf_hub_download

    paths = {}
    for name in names:
        digest, size = ASSETS[name]
        path = Path(
            hf_hub_download(REPO_ID, name, revision=REVISION, cache_dir=directory)
        )
        if path.stat().st_size != size or file_digest(path) != digest:
            raise ValueError(f"{name} does not match the pinned size and SHA-256")
        paths[name] = path
    return paths


def build_predictor(
    paths: dict[str, Path], symbols: list[str], device: torch.device
) -> Predictor:
    from safetensors.torch import load_file

    parse = load_parse_weights(Parse(), load_file(str(paths["model.safetensors"])))
    genes = gene_matrix(paths["gene_embeddings.pt"], symbols)
    return Predictor(parse, genes).to(device).eval()


def pool(predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene mean and linear-interpolation 90th percentile over a slide's tiles."""
    values = np.asarray(predictions, dtype=np.float64)
    return values.mean(axis=0), np.quantile(values, QUANTILE, axis=0, method="linear")


def expression_schema(symbols: list[str]) -> pa.Schema:
    return pa.schema(
        [("slide_id", pa.string()), ("x", pa.int64()), ("y", pa.int64())]
        + [(symbol, pa.float16()) for symbol in symbols]
    )


def pooled_schema(symbols: list[str]) -> pa.Schema:
    return pa.schema(
        [("slide_id", pa.string()), ("n_tiles", pa.int64())]
        + [(f"mean_{symbol}", pa.float64()) for symbol in symbols]
        + [(f"q90_{symbol}", pa.float64()) for symbol in symbols]
    )


def build_pooled(
    slides: list[dict[str, Any]],
    receipts: dict[str, dict[str, Any]],
    symbols: list[str],
) -> pa.Table:
    """The per-slide table other analyses read; exactly the contracted columns."""
    rows = []
    for slide in slides:
        receipt = receipts[slide["slide_id"]]
        if receipt["tiles"] != slide["tile_count"]:
            raise ValueError(f"Receipt tile count differs for {slide['slide_id']}")
        row = {"slide_id": slide["slide_id"], "n_tiles": receipt["tiles"]}
        row.update(
            {f"mean_{s}": v for s, v in zip(symbols, receipt["mean"], strict=True)}
        )
        row.update(
            {f"q90_{s}": v for s, v in zip(symbols, receipt["q90"], strict=True)}
        )
        rows.append(row)
    return pa.Table.from_pylist(rows, schema=pooled_schema(symbols))


def _paths(output: Path, slide: dict[str, Any]) -> tuple[Path, Path]:
    stem = slide["slide_id"]
    return (
        output / "expression" / f"{stem}.parquet",
        output / "complete" / f"{stem}.json",
    )


def read_receipt(
    output: Path, slide: dict[str, Any], symbols: list[str]
) -> dict[str, Any] | None:
    """A local receipt, only when the Parquet bytes, schema and selection still match."""
    parquet, record = _paths(output, slide)
    if not (parquet.is_file() and record.is_file()):
        return None
    try:
        receipt = json.loads(record.read_text())
        metadata = pq.read_metadata(parquet)
        if (
            receipt["selection_digest"] == slide["selection_digest"]
            and metadata.num_rows == slide["tile_count"] == receipt["tiles"]
            and pq.read_schema(parquet).equals(expression_schema(symbols))
            and receipt["genes"] == symbols
            and receipt["sha256"] == file_digest(parquet)
        ):
            return receipt
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


class ExpressionArtifacts:
    """One MLflow run holds the per-slide Parquet files and their resume receipts."""

    def __init__(self, client: MlflowClient, run_id: str, scratch: Path):
        self.client, self.run_id, self.scratch = client, run_id, scratch
        self.files: dict[str, int | None] = {}
        self.receipts: dict[str, dict[str, Any]] = {}

    def prepare(self, config: dict[str, Any]) -> None:
        self.scratch.mkdir(parents=True, exist_ok=True)
        existing = {i.path for i in self.client.list_artifacts(self.run_id, "metadata")}
        if "metadata/run.json" in existing:
            saved = Path(
                self.client.download_artifacts(
                    self.run_id, "metadata/run.json", str(self.scratch)
                )
            )
            if json.loads(saved.read_text()) != config:
                raise ValueError(f"Settings differ from MLflow run {self.run_id}")
        else:
            if self.client.list_artifacts(self.run_id, "expression"):
                raise ValueError(f"Expression artifacts lack settings in {self.run_id}")
            path = self.scratch / "run.json"
            path.write_text(json.dumps(config, sort_keys=True))
            self.client.log_artifact(self.run_id, str(path), artifact_path="metadata")
        self.files = {
            Path(i.path).stem: i.file_size
            for i in self.client.list_artifacts(self.run_id, "expression")
            if not i.is_dir and i.path.endswith(".parquet")
        }
        self.receipts = {}
        if self.client.list_artifacts(self.run_id, "complete"):
            directory = Path(
                self.client.download_artifacts(
                    self.run_id, "complete", str(self.scratch)
                )
            )
            for path in directory.glob("*.json"):
                try:
                    receipt = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
                if isinstance(receipt, dict):
                    self.receipts[path.stem] = receipt

    def complete(self, slide: dict[str, Any], symbols: list[str]) -> bool:
        saved = self.receipts.get(slide["slide_id"])
        size = saved.get("size") if saved else None
        return bool(
            saved
            and saved.get("tiles") == slide["tile_count"]
            and saved.get("selection_digest") == slide["selection_digest"]
            and saved.get("genes") == symbols
            and isinstance(size, int)
            and size > 0
            and size == self.files.get(slide["slide_id"])
            and saved.get("sha256")
        )

    def upload(self, parquet: Path, receipt: Path) -> None:
        committed = json.loads(receipt.read_text())
        committed["size"] = parquet.stat().st_size
        self.client.log_artifact(self.run_id, str(parquet), artifact_path="expression")
        receipt.write_text(json.dumps(committed, sort_keys=True))
        self.client.log_artifact(self.run_id, str(receipt), artifact_path="complete")
        self.files[parquet.stem] = committed["size"]
        self.receipts[parquet.stem] = committed
        parquet.unlink()
        receipt.unlink()


def publish_slide(
    selection: Path,
    output: Path,
    slide: dict[str, Any],
    predictions: np.ndarray,
    symbols: list[str],
    artifacts: ExpressionArtifacts | None = None,
) -> tuple[int, float]:
    """Write one slide's float16 tile table and a receipt carrying its pooled values."""
    start = time.perf_counter()
    if predictions.shape != (slide["tile_count"], len(symbols)):
        raise ValueError(f"Invalid prediction array for {slide['slide_id']}")
    with np.errstate(over="ignore"):
        half = predictions.astype(np.float16)
    if not (np.isfinite(predictions).all() and np.isfinite(half).all()):
        raise ValueError(f"Non-finite predictions for {slide['slide_id']}")
    tiles = _selection(selection, slide)
    if selection_digest(tiles) != slide["selection_digest"]:
        raise ValueError(f"Selection digest changed for {slide['slide_id']}")
    mean, q90 = pool(predictions)
    columns = {
        "slide_id": pa.array([slide["slide_id"]] * len(tiles), pa.string()),
        "x": tiles["x"],
        "y": tiles["y"],
        **{s: pa.array(half[:, i], pa.float16()) for i, s in enumerate(symbols)},
    }
    table = pa.table(columns, schema=expression_schema(symbols))
    parquet, record = _paths(output, slide)
    parquet.parent.mkdir(parents=True, exist_ok=True)
    temporary = parquet.with_name(f".{parquet.name}.{uuid4().hex}")
    try:
        pq.write_table(table, temporary)
        digest = file_digest(temporary)
        if pq.read_metadata(temporary).num_rows != table.num_rows:
            raise ValueError(f"Invalid Parquet footer for {slide['slide_id']}")
        os.replace(temporary, parquet)
        write_json(
            record,
            {
                "selection_digest": slide["selection_digest"],
                "tiles": table.num_rows,
                "sha256": digest,
                "genes": symbols,
                "mean": mean.tolist(),
                "q90": q90.tolist(),
            },
        )
        if artifacts is not None:
            artifacts.upload(parquet, record)
    finally:
        temporary.unlink(missing_ok=True)
    return table.num_rows, time.perf_counter() - start


def infer(
    args: argparse.Namespace,
    selection: Path,
    output: Path,
    slides: list[dict[str, Any]],
    symbols: list[str],
    summary: dict[str, Any],
    device: torch.device,
    predictor: nn.Module,
    artifacts: ExpressionArtifacts | None = None,
) -> None:
    """Stream tiles in frozen order; a slide is written as soon as its last tile is scored."""
    dataset = ResolutionTiles(selection, slides, {})
    multiprocessing = (
        {
            "prefetch_factor": args.prefetch,
            "persistent_workers": True,
            "multiprocessing_context": "spawn",
            "timeout": args.loader_timeout,
        }
        if args.workers
        else {}
    )
    cuda = device.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=cuda,
        collate_fn=_collate,
        **multiprocessing,
    )
    summary["batches"] = 0
    write_queue: deque[tuple[str, Future[tuple[int, float]]]] = deque()

    def finish_write() -> None:
        began = time.perf_counter()
        slide_id, future = write_queue.popleft()
        try:
            tiles, seconds = future.result()
        except ValueError as exc:  # non-finite output or changed selection
            summary["failures"][slide_id] = f"ValueError: {exc}"
        else:
            summary["committed_tiles"] += tiles
            summary["write_worker_seconds"] += seconds
        summary["writer_wait_seconds"] += time.perf_counter() - began

    with ThreadPoolExecutor(max_workers=1) as writer, torch.inference_mode():
        iterator = iter(loader)
        group = -1
        values = np.empty((0, len(symbols)), dtype=np.float32)
        error = None
        while True:
            began = time.perf_counter()
            try:
                images, keys, read_seconds = next(iterator)
            except StopIteration:
                break
            summary["loader_wait_seconds"] += time.perf_counter() - began
            summary["read_worker_seconds"] += read_seconds
            summary["batches"] += 1
            scores = None
            if images is not None:
                started = time.perf_counter()
                scores = predictor(images.to(device, non_blocking=cuda))
                if scores.shape != (images.shape[0], len(symbols)):
                    raise ValueError(f"Unexpected output shape {tuple(scores.shape)}")
                scores = scores.float().cpu().numpy()
                summary["gpu_seconds"] += time.perf_counter() - started
            position = 0
            for index, offset, problem in keys:
                if group != index:
                    group, error = index, None
                    values = np.empty(
                        (slides[group]["tile_count"], len(symbols)), dtype=np.float32
                    )
                if problem is None:
                    assert scores is not None
                    values[offset] = scores[position]
                    position += 1
                elif error is None:
                    error = problem
                if offset + 1 == len(values):
                    slide = slides[group]
                    if error is not None:
                        summary["failures"][slide["slide_id"]] = error
                    else:
                        if len(write_queue) >= 2:
                            finish_write()
                        future = writer.submit(
                            publish_slide,
                            selection,
                            output,
                            slide,
                            values,
                            symbols,
                            artifacts,
                        )
                        write_queue.append((slide["slide_id"], future))
        while write_queue:
            finish_write()


def sanity_check(
    predictor: Predictor, directory: Path, device: torch.device
) -> dict[str, Any]:
    """Compare the device path with the official PIL path on the 16 released PNGs."""
    from PIL import Image
    from torchvision import transforms

    images = sorted((directory / "example_data" / "images").glob("*.png"))
    reference = transforms.Compose(
        [
            transforms.Resize(TILE, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(TILE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    pixels = [Image.open(p).convert("RGB") for p in images]
    ours = predictor(
        torch.from_numpy(np.stack([np.asarray(p) for p in pixels])).to(device)
    ).cpu()
    batch = torch.stack([reference(p) for p in pixels]).to(device)
    with torch.inference_mode():
        context = (
            torch.autocast("cuda", dtype=torch.float16)
            if device.type == "cuda"
            else nullcontext()
        )
        with context:
            theirs = (
                predictor.parse.predict(predictor.parse.encode(batch), predictor.genes)
                .float()
                .cpu()
            )
    return {
        "tiles": len(images),
        "max_abs_difference_to_reference_path": float((ours - theirs).abs().max()),
        "finite": bool(torch.isfinite(ours).all()),
    }


def _config(symbols: list[str], subset_digest: str) -> dict[str, Any]:
    return {
        "model_id": REPO_ID,
        "model_revision": REVISION,
        "assets": {name: digest for name, (digest, _) in ASSETS.items()},
        "genes": symbols,
        "gene_subset_sha256": subset_digest,
        "normalization": NORMALIZATION,
        "precision": PRECISION,
        "quantile": QUANTILE,
        "torch": torch.__version__,
    }


def select_pilot(slides: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Evenly spaced non-test slides sorted by ID; the test split is never piloted."""
    pool_ = sorted(
        (s for s in slides if s["split"] != "test" and s["tile_count"] > 0),
        key=lambda s: s["slide_id"],
    )
    step = max(len(pool_) // limit, 1)
    return pool_[::step][:limit]


def run(client: MlflowClient, args: argparse.Namespace) -> int:
    from preprocessing.reembed_l1_dataset import _source

    experiment = client.get_experiment_by_name("MammaPrint")
    if experiment is None:
        raise ValueError("MammaPrint MLflow experiment does not exist")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.dataset = DATASET
    symbols = read_gene_subset(args.gene_subset)
    subset_digest = file_digest(args.gene_subset)
    manifest_path, _, selection = _source(client, args, experiment.experiment_id)
    items = (
        select_pilot(selection["slides"], args.limit)
        if args.limit
        else list(selection["slides"])
    )
    tags = {
        "workflow": WORKFLOW,
        "model_id": REPO_ID,
        "model_revision": REVISION,
        "selection_run_id": args.selection_run_id,
        "selection_digest": args.selection_digest,
        "dataset": DATASET,
        "gene_subset_sha256": subset_digest,
        "genes": str(len(symbols)),
        "smoke": str(bool(args.limit)).lower(),
        "runtime_id": args.runtime_id,
    }
    nonempty = [s for s in items if s["tile_count"] > 0]
    counts = {
        split: sum(s["tile_count"] for s in nonempty if s["split"] == split)
        for split in ("train", "val", "test")
    }
    print(
        json.dumps(
            {
                **tags,
                "slides": len(nonempty),
                "tiles": sum(counts.values()),
                "by_split": counts,
            }
        ),
        flush=True,
    )
    if args.dry_run:
        return 0
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this allocation")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.run_id:
        result = client.get_run(args.run_id)
        if (
            result.info.experiment_id != experiment.experiment_id
            or result.info.lifecycle_stage != "active"
            or any(result.data.tags.get(k) != v for k, v in tags.items())
        ):
            raise ValueError("Resume run belongs to a different model, input or subset")
    else:
        result = client.create_run(
            experiment.experiment_id,
            run_name=f"L1 {DATASET} PARSE expression"
            + (f" pilot {args.limit}" if args.limit else ""),
            tags=tags,
        )
    run_id = result.info.run_id
    print(f"MLflow run {run_id}: {result.info.artifact_uri}", flush=True)
    output = args.work_dir / "production"
    selection_dir = manifest_path.parent
    began = time.perf_counter()
    summary: dict[str, Any] = {
        "slides": len(nonempty),
        "workers": args.workers,
        "batch_size": args.batch_size,
        "committed_tiles": 0,
        "loader_wait_seconds": 0.0,
        "read_worker_seconds": 0.0,
        "gpu_seconds": 0.0,
        "write_worker_seconds": 0.0,
        "writer_wait_seconds": 0.0,
        "failures": {},
        "empty": [s["slide_id"] for s in items if not s["tile_count"]],
    }
    status = 1
    try:
        existing = {i.path for i in client.list_artifacts(run_id, "selection")}
        if "selection/manifest.json" not in existing:
            client.log_artifact(run_id, str(manifest_path), artifact_path="selection")
        client.log_artifact(run_id, str(args.gene_subset), artifact_path="metadata")
        artifacts = ExpressionArtifacts(client, run_id, output / ".mlflow")
        with lock(output / "locks" / "worker.lock"):
            artifacts.prepare(_config(symbols, subset_digest))
            pending = [s for s in nonempty if not artifacts.complete(s, symbols)]
            summary["attempted_tiles"] = sum(s["tile_count"] for s in pending)
            if pending:
                paths = download_assets(args.work_dir / "hf")
                predictor = build_predictor(paths, symbols, device)
                summary["load_seconds"] = time.perf_counter() - began
                try:
                    sample = download_assets_sample(args.work_dir / "hf")
                    summary["sanity"] = sanity_check(predictor, sample, device)
                except Exception as exc:  # informational, never gates the run
                    summary["sanity"] = {"error": f"{type(exc).__name__}: {exc}"}
                print(json.dumps({"sanity": summary["sanity"]}), flush=True)
                infer(
                    args, selection_dir, output, pending, symbols, summary, device,
                    predictor, artifacts,
                )  # fmt: skip
            complete = [s for s in nonempty if artifacts.complete(s, symbols)]
            missing = sorted(
                {s["slide_id"] for s in nonempty} - {s["slide_id"] for s in complete}
            )
            table = build_pooled(complete, artifacts.receipts, symbols)
            splits = pa.table(
                {
                    "slide_id": [s["slide_id"] for s in complete],
                    "split": [s["split"] for s in complete],
                    "n_tiles": [s["tile_count"] for s in complete],
                }
            )
            for name, frame in (("slide_expression", table), ("slide_splits", splits)):
                path = args.work_dir / f"{name}.parquet"
                pq.write_table(frame, path)
                client.log_artifact(run_id, str(path), artifact_path="pooled")
            inventory = {
                "slides_expected": len(nonempty),
                "slides_complete": len(complete),
                "tiles_complete": sum(s["tile_count"] for s in complete),
                "missing_or_invalid": missing,
                "zero_tile_slides": summary["empty"],
                "by_split": counts,
                "smoke": bool(args.limit),
            }
            report = args.work_dir / "inventory.json"
            write_json(report, inventory)
            client.log_artifact(run_id, str(report), artifact_path="metadata")
            summary["wall_seconds"] = time.perf_counter() - began
            summary["tiles_per_second"] = summary["committed_tiles"] / max(
                summary["wall_seconds"], 1e-6
            )
            attempt = args.work_dir / f"attempt-{time.time_ns()}.json"
            write_json(attempt, summary)
            client.log_artifact(run_id, str(attempt), artifact_path="attempts")
            print(json.dumps({**summary, "inventory": inventory}, indent=2), flush=True)
            status = int(bool(summary["failures"]) or bool(missing))
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED" if status == 0 else "FAILED")
    return status


def download_assets_sample(directory: Path) -> Path:
    """The 16 released example PNGs, pinned by revision (a few MB)."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            REPO_ID,
            revision=REVISION,
            cache_dir=directory,
            allow_patterns=["example_data/images/*.png"],
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-run-id", required=True)
    parser.add_argument("--selection-digest", required=True)
    parser.add_argument("--gene-subset", type=Path, required=True)
    parser.add_argument("--runtime-id", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prefetch", type=int, default=2)
    parser.add_argument("--loader-timeout", type=int, default=300)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Pilot: this many evenly spaced non-test slides; 0 runs the full selection",
    )
    parser.add_argument("--run-id", help="Resume only the same model, input and subset")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-fA-F0-9]{64}", args.selection_digest):
        parser.error("Pin a 64-character selection digest")
    if min(args.batch_size, args.prefetch, args.loader_timeout) < 1 or args.workers < 0:
        parser.error("Use positive batch, prefetch and timeout and nonnegative workers")
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    if args.work_dir.exists() and any(args.work_dir.iterdir()):
        parser.error("--work-dir must be empty; resume from MLflow in fresh scratch")
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        parser.error("Set MLFLOW_TRACKING_URI to the intended experiment destination")
    from mlflow import MlflowClient

    return run(MlflowClient(), args)


if __name__ == "__main__":
    sys.exit(main())
