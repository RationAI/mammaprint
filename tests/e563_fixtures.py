"""Synthetic development data shared by the E661-E663 tests. No real data is read."""

import hashlib
import io
import json
import tarfile
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from timm.models.vision_transformer import VisionTransformer

from preprocessing.embedding_selection import TILE_SCHEMA, selection_digest
from preprocessing.slide_statistics import file_digest
from scripts.ml import run_e584_h1_laplacian_scores as selection
from scripts.ml.e563_residual_core import Development, ridge_head


WIDTH = 8
GRID = (3, 2)  # level-1 tiles per slide, x by y
SLIDE_PREFIX = "qslideid"  # absent from pytest's tmp paths, so a hit means a leaked ID


def tiny_vit(dim=WIDTH, depth=3, seed=0):
    """The H-optimus-1 token layout (1 CLS, 4 registers, 16 x 16 patches), tiny."""
    torch.manual_seed(seed)
    return VisionTransformer(
        img_size=224, patch_size=14, embed_dim=dim, depth=depth, num_heads=2,
        reg_tokens=4, no_embed_class=True, class_token=True, global_pool="token",
        num_classes=0, init_values=1e-1,
    ).eval()  # fmt: skip


def development(train=80, val=20, width=WIDTH, seed=0, extra=None):
    """Paired families, five folds, a linear target and a known unexplained part."""
    rng = np.random.default_rng(seed)
    n = train + val
    features = rng.normal(size=(n, width))
    extra = np.zeros(n) if extra is None else extra
    target = features @ rng.normal(size=width) * 0.15 + extra
    target += 0.02 * rng.normal(size=n)
    families = np.array([f"family{i // 2:03d}" for i in range(n)])
    folds = np.array([i // 2 % 5 + 1 if i < train else 0 for i in range(n)])
    rows, held_out = np.arange(train), np.arange(train, n)
    oof = np.empty(train)
    for fold in range(1, 6):
        held = np.flatnonzero(folds == fold)
        fit = np.flatnonzero((folds != fold) & (folds > 0))
        weight, intercept = ridge_head(features, target, fit)
        oof[held] = features[held] @ weight + intercept
    weight, intercept = ridge_head(features, target, rows)
    return Development(
        ids=np.array([f"{SLIDE_PREFIX}{i:03d}" for i in range(n)]),
        target=target,
        folds=folds,
        families=families,
        train=rows,
        val=held_out,
        features=features,
        counts=np.full(n, GRID[0] * GRID[1]),
        scores={
            "grouped_oof_1428": oof,
            "validation_304": features[held_out] @ weight + intercept,
        },
        replay={},
    )


def slide_image(seed, tint=0):
    """Level-0 RGB pixels: 3 x 2 level-1 tiles, i.e. 6 x 4 level-0 tiles."""
    rng = np.random.default_rng(seed)
    image = rng.integers(90, 170, (GRID[1] * 448, GRID[0] * 448, 3), dtype=np.uint8)
    image[..., 0] = np.clip(image[..., 0].astype(int) + tint, 0, 255)
    return image


def write_pyramid(path, image, downsample=2):
    """A two-level tiled TIFF that OpenSlide opens as a generic pyramid."""
    tifffile = pytest.importorskip("tifffile")
    small = image[::downsample, ::downsample]
    options = {"tile": (256, 256), "photometric": "rgb", "compression": "zlib"}
    with tifffile.TiffWriter(path) as writer:
        writer.write(image, subfiletype=0, **options)
        writer.write(small, subfiletype=1, **options)
    return small


@pytest.fixture
def frozen_selection(tmp_path, monkeypatch):
    """Return ``build(dev, path_of)``: roster, frozen tile archive and pinned config."""

    def build(dev, path_of):
        wsi, frozen = tmp_path / "wsi", tmp_path / "selection"
        wsi.mkdir(exist_ok=True)
        frozen.mkdir()
        entries, tables = [], {}
        roster = ["slide_id,split,record_num,fold"]
        ys, xs = np.meshgrid(
            np.arange(GRID[1]) * 224, np.arange(GRID[0]) * 224, indexing="ij"
        )
        n = xs.size
        residual = np.full(n, 0.95)
        residual[0] = 0.90  # equality is rejected
        for i, slide in enumerate([*dev.ids, "never-open-this-test-slide"]):
            split = (
                "test" if i == len(dev.ids) else "train" if i in dev.train else "val"
            )
            columns = {
                name: np.ones(n)
                for name in TILE_SCHEMA.names
                if name.endswith("_overlap")
            }
            table = pa.table(
                {
                    **columns,
                    "x": xs.ravel(),
                    "y": ys.ravel(),
                    "sample_rank": np.arange(n),
                    "residual_overlap": residual,
                },
                schema=TILE_SCHEMA,
            )
            tables[slide] = table
            path = wsi / "missing.tiff" if split == "test" else path_of(i)
            entries.append(
                {
                    "slide_id": str(slide),
                    "split": split,
                    "path": str(path),
                    "level": 1,
                    "tile_extent_x": 224,
                    "tile_extent_y": 224,
                    "tile_count": n,
                    "selection_digest": selection_digest(table),
                    "shard": 0,
                }
            )
            if split != "test":
                roster.append(f"{slide},{split},{dev.families[i]},{dev.folds[i]}")
        manifest = {"schema_version": 1, "level": 1, "cap": 3000, "seed": 42}
        manifest.update(shards=1, slides=entries)
        manifest["digest"] = hashlib.sha256(
            json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        (frozen / "manifest.json").write_text(json.dumps(manifest))
        with tarfile.open(frozen / "frozen.tar.gz", "w:gz") as archive:
            for slide, table in tables.items():
                buffer = io.BytesIO()
                pq.write_table(table, buffer)
                info = tarfile.TarInfo(f"selection/tiles/{slide}.parquet")
                info.size = buffer.tell()
                buffer.seek(0)
                archive.addfile(info, buffer)
        path = tmp_path / "roster.csv"
        path.write_text("\n".join(roster) + "\n")
        pins = {
            "ROSTER_SHA256": file_digest(path),
            "SELECTION_DIGEST": manifest["digest"],
            "MANIFEST_SHA256": file_digest(frozen / "manifest.json"),
            "SELECTION_URI": str(frozen),
            "SOURCE_ROOTS": (str(wsi),),
        }
        for name, value in pins.items():
            monkeypatch.setattr(selection, name, value)
        return {
            "reference_roster": {"path": str(path), "sha256": pins["ROSTER_SHA256"]},
            "selection": {
                "uri": str(frozen),
                "manifest_sha256": pins["MANIFEST_SHA256"],
                "digest": manifest["digest"],
            },
        }

    return SimpleNamespace(build=build, wsi=tmp_path / "wsi")
