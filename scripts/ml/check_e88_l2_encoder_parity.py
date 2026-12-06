"""Check historical clean and production rotation vectors at identical L2 tile coordinates."""

from __future__ import annotations

import argparse
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch

from preprocessing.resolution_embeddings import FEATURES, ResolutionTiles, _normalize
from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    digest,
    file_digest,
    write_json,
)
from preprocessing.tile_augmentation import TileView, transform_batch
from scripts.ml.pool_e87_l2_augmentation import (
    checked_inventory,
    completion_index,
    load_scope,
    require,
)
from scripts.ml.pool_magnification_masks import Archive
from scripts.ml.run_e84_tiling_values_card_coverage import (
    AUG_ROOT,
    frozen_coordinates,
    load_selection,
)
from scripts.preprocessing.reembed_virchow2_fixture import REVISION, verified_cache


E84_SHA = "6ba677f4e9fb0e79ce189dc44751820d5e5837ee4c296a46b6d107542e4920d7"
CLEAN_URI = "mlflow-artifacts:/3/b88229631c214c8e8d1161ce5f2ef23b/artifacts/l2_cancer_mask_5_embed_train"
CLEAN_LISTING_SHA = "fcb9fa3066807588aaf190f6466254d99bbeeb89df3c3b973bb6262a87fb3e2c"
ROTATION_REVISION = "3158645804b69e3f3bc4439d4116edddf0840a72"
MAX_SOURCE_BYTES = 128 * 2**20
SAMPLE_TILES = 4
SLIDES_PER_FORMAT = 3
MAX_TILE_RELATIVE_L2 = 0.01
FORMATS = {".mrxs": "mrxs", ".tif": "tiff", ".tiff": "tiff"}
WSI_ROOTS = (
    Path("/mnt/data/MOU/breast/mammaprint"),
    Path("/mnt/projects/quality_control/resampled_mammaprint"),
)


def choose_cases(slides, archive, rotation_bytes):
    selected = []
    for kind in ("mrxs", "tiff"):
        eligible = sorted(
            [
                stem
                for stem, row in slides.items()
                if FORMATS.get(Path(row["path"]).suffix.lower()) == kind
                and row["tile_count"] >= SAMPLE_TILES
                and 0 < archive[stem]["bytes"] <= MAX_SOURCE_BYTES
                and 0 < rotation_bytes[stem] <= MAX_SOURCE_BYTES
            ],
            key=lambda stem: (slides[stem]["tile_count"], stem),
        )
        require(
            len(eligible) >= SLIDES_PER_FORMAT, f"Too few bounded {kind} bags for E88"
        )
        for rank in (
            (np.arange(SLIDES_PER_FORMAT) + 0.5) * len(eligible) / SLIDES_PER_FORMAT
        ).astype(int):
            selected.append((kind, eligible[rank]))
    return selected


def choose_offsets(coordinates):
    x = coordinates["x"].to_numpy()
    y = coordinates["y"].to_numpy()
    order = np.lexsort((x, y))
    spatial_ranks = ((np.arange(SAMPLE_TILES) + 0.5) * len(x) / SAMPLE_TILES).astype(
        int
    )
    return np.sort(order[spatial_ranks])


def vectors_at(path, coordinates, offsets):
    vectors = []
    with pq.ParquetFile(path) as source:
        actual = source.read(columns=["x", "y"], use_threads=False).cast(
            coordinates.schema
        )
        require(
            actual.equals(coordinates),
            "Embedding coordinates differ from the frozen selection",
        )
        start = 0
        for i in range(source.num_row_groups):
            stop = start + source.metadata.row_group(i).num_rows
            indices = offsets[(offsets >= start) & (offsets < stop)] - start
            if len(indices):
                group = source.read_row_group(
                    i, columns=["embedding"], use_threads=False
                )
                chosen = group["embedding"].take(indices).combine_chunks()
                vectors.append(_matrix(chosen, FEATURES))
            start = stop
    result = np.concatenate(vectors)
    require(
        result.shape == (len(offsets), FEATURES) and np.isfinite(result).all(),
        "Invalid selected vectors",
    )
    return result


def extract_tiles(selection, slide, offsets):
    source = Path(slide["path"]).resolve(strict=True)
    source_stat = slide.get("source_stat")
    require(
        any(source.is_relative_to(root) for root in WSI_ROOTS)
        and isinstance(source_stat, list)
        and len(source_stat) == 2,
        "Expected a frozen source WSI within a read-only probe mount",
    )
    dataset = ResolutionTiles(selection.parent, [slide], {})
    try:
        rows = [dataset[int(offset)] for offset in offsets]
        require(
            all(row[0] is not None and row[3] is None for row in rows),
            "Unable to read sealed CPU probe crop",
        )
        return torch.from_numpy(np.stack([row[0] for row in rows]))
    finally:
        if dataset.reader is not None:
            dataset.reader.close()


def encode_views(model, tiles, stem, view):
    mean = torch.tensor([0.485, 0.456, 0.406]) * 255
    scale = (torch.tensor([0.229, 0.224, 0.225]) * 255).reciprocal()
    rotated = tiles.clone()
    parameters = [view.parameters(stem, torch.device("cpu"))]
    transform_batch(rotated, [0] * len(tiles), parameters)
    with torch.inference_mode():
        clean = model(_normalize(tiles, mean, scale)).numpy()
        rotation = model(_normalize(rotated, mean, scale)).numpy()
    return {"clean": clean, "rotation": rotation}


def discrepancy(candidate, reference):
    a = np.asarray(candidate, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    an = np.linalg.norm(a, axis=1)
    bn = np.linalg.norm(b, axis=1)
    require(
        a.shape == b.shape
        and np.isfinite(a).all()
        and (an > 0).all()
        and (bn > 0).all(),
        "Expected finite aligned nonzero embeddings",
    )
    relative = np.linalg.norm(a - b, axis=1) / bn
    cosine = np.einsum("ij,ij->i", a, b) / (an * bn)
    return {
        "relative_l2": relative.tolist(),
        "cosine": np.clip(cosine, -1, 1).tolist(),
        "passes": bool(np.max(relative) <= MAX_TILE_RELATIVE_L2),
    }


def run(args):
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError(
            "Use a new private result path under an existing output parent"
        )
    started = perf_counter()
    receipt, _, _, partitions = load_scope(args)
    root = args.project_root / AUG_ROOT
    card = receipt["views"]["rotation"]
    require(
        card["metadata"]["encoder_revision"] == ROTATION_REVISION,
        "Rotation revision differs",
    )
    train = set(partitions["train"])
    selection, slides, _ = load_selection(
        root,
        train,
        {**card, "train": CLEAN_URI},
        {"expected_tiles": receipt["training_manifest_tile_rows"]},
    )
    require(
        file_digest(selection) == receipt["training_selection_manifest_sha256"],
        "Selection bytes differ from E84",
    )
    production = checked_inventory(root, card, train)
    production_sha, _ = completion_index(
        production.root, slides, card["recorded_embedding_sha256_index_sha256"]
    )
    archive = Archive.open(CLEAN_URI)
    require(
        digest(archive.files) == CLEAN_LISTING_SHA and train <= set(archive.files),
        "Historical bag inventory differs",
    )
    rotation_bytes = {
        stem: (production.root / "embeddings" / f"{stem}.parquet").stat().st_size
        for stem in train
    }
    cases = choose_cases(slides, archive.files, rotation_bytes)

    verified_cache()
    from preprocessing.tile_encoders import Virchow2

    torch.set_num_threads(args.threads)
    model = Virchow2(revision=REVISION).to(device="cpu", dtype=torch.float32).eval()
    view = TileView("rotation", card["metadata"]["seed"], "train")
    checks = []
    for kind, stem in cases:
        slide = slides[stem]
        coords = frozen_coordinates(
            selection.parent / "tiles" / f"{stem}.parquet", slide
        )
        offsets = choose_offsets(coords)
        info = archive.files[stem]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], args.scratch
        ) as staged:
            archived = vectors_at(staged, coords, offsets)
        rotated_path = production.root / "embeddings" / f"{stem}.parquet"
        require(
            rotated_path.stat().st_size == rotation_bytes[stem]
            and file_digest(rotated_path) == production_sha[stem],
            "Rotation bag bytes differ from E84",
        )
        rotated_reference = vectors_at(rotated_path, coords, offsets)
        normalized = encode_views(
            model, extract_tiles(selection, slide, offsets), stem, view
        )
        checks.append(
            {
                "format": kind,
                "case": len(checks) + 1,
                "bag_tiles": len(coords),
                "historical_clean": discrepancy(normalized["clean"], archived),
                "production_rotation": discrepancy(
                    normalized["rotation"], rotated_reference
                ),
            }
        )

    with TemporaryDirectory(prefix=".e88-", dir=args.output.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir(mode=0o700)
        write_json(
            result / "report.json",
            {
                "e84_sha256": args.e84_sha256,
                "historical_inventory_sha256": CLEAN_LISTING_SHA,
                "cpu_encoder_revision": REVISION,
                "production_rotation_revision": ROTATION_REVISION,
                "sample_members_sha256": digest(cases),
                "fit_labels_read": False,
                "raw_tiles_written": False,
                "max_tile_relative_l2": MAX_TILE_RELATIVE_L2,
                "tiles_per_comparison": len(checks) * SAMPLE_TILES,
                "checks": checks,
                "package_versions": {
                    name: version(name)
                    for name in (
                        "torch",
                        "torchvision",
                        "timm",
                        "openslide-python",
                        "ratiopath",
                    )
                },
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * (1024 if sys.platform == "linux" else 1),
                "runtime_seconds": perf_counter() - started,
            },
        )
        result.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("project-root", "e84-receipt", "roster", "scratch", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.set_defaults(e84_sha256=E84_SHA)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
