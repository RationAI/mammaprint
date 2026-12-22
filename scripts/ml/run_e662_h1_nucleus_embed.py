"""Embed individual nuclei at 0.24 um/px with H-optimus-1 patch tokens (E662, GPU).

Every earlier representation here averages whole tiles, most of them at 0.485
um/px, where a nucleus is 15-25 pixels wide. This worker re-reads 64 residual90
fields per slide at level 0 (448 x 448 px over the same 109 um footprint as the
level-1 tile), finds nuclei by hematoxylin thresholding and watershed, and embeds
each nucleus as the average of the H-optimus-1 patch tokens it covers. A patch is
14 px, 3.4 um, so a nucleus spans several.

Per development slide it stores:

- four slide means over the same fields: CLS token, all patch tokens, patch tokens
  weighted by nuclear area, and patch tokens weighted by the remaining area;
- up to 1,500 seeded random nuclei as 1,536-value float16 vectors;
- a morphometry row for every nucleus.

Segmentation uses no trained model and no labels. A few overlay images per shard
are saved for a visual check before the fit is read. Finished slides are skipped
on restart. Corrupt level-0 regions are skipped and counted. The test split is
never listed or opened; labels are never read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from preprocessing.slide_statistics import (
    _local_dir,
    _staged_file,
    file_digest,
    write_json,
)
from scripts.ml import run_e584_h1_laplacian_scores as selection
from scripts.ml.magnification_mask_policies import load_reference_roster


EXPERIMENT = "E662"
SHARDS = 2
SEED = 20261222
FIELDS = 64
FIELD_PX = 448
TILE_PX = 224
PATCH_PX = 14
GRID = FIELD_PX // PATCH_PX  # 32 x 32 patches per field
UM_PER_PX = 0.485 * TILE_PX / FIELD_PX
NUCLEI = 1500
WIDTH = 1536
AREA_UM2 = (10.0, 250.0)
NEIGHBOUR_UM = 25.0
BLACK = 50  # darker than this in every channel is pen or a scan hole, not a nucleus
QC_SLIDES = 6
MORPHOMETRY = (
    "area_um2",
    "eccentricity",
    "solidity",
    "hematoxylin_mean",
    "hematoxylin_sd",
    "nearest_um",
    "neighbours_25um",
)
MEANS = ("cls", "patch", "nuclear", "background")


def slide_rng(slide: str, purpose: str) -> np.random.Generator:
    key = hashlib.sha256(f"{SEED}:{purpose}:{slide}".encode()).digest()
    return np.random.default_rng(int.from_bytes(key, "little"))


# ------------------------------------------------------------------ fields


def read_fields(slide: dict) -> np.ndarray:
    """Readable level-0 RGB fields over the footprints of seeded level-1 residual90 tiles."""
    from openslide import OpenSlideError
    from PIL import Image
    from ratiopath.openslide import OpenSlide

    if stat := slide["source_stat"]:
        found = os.stat(slide["path"])
        if [found.st_size, found.st_mtime_ns] != list(stat):
            raise ValueError("A source WSI changed after the selection was frozen")
    count = len(slide["xy"])
    rng = slide_rng(slide["slide_id"], "fields")
    rows = np.sort(rng.choice(count, size=min(FIELDS, count), replace=False))
    reader = OpenSlide(slide["path"])
    try:
        scale = float(reader.level_downsamples[slide["level"]])
        size = round(selection.EXTENT * scale)
        fields = []
        for x, y in slide["xy"][rows]:
            try:
                field = reader.read_tile(int(x * scale), int(y * scale), size, size, 0)
            except OpenSlideError:
                # A corrupt region poisons the handle; reopen for the next field.
                reader.close()
                reader = OpenSlide(slide["path"])
                continue
            if size != FIELD_PX:
                image = Image.fromarray(field)
                image = image.resize((FIELD_PX, FIELD_PX), Image.Resampling.LANCZOS)
                field = np.asarray(image)
            fields.append(field)
    finally:
        reader.close()
    if not fields:
        raise ValueError("No readable field")
    return np.stack(fields)


# ------------------------------------------------------------------ nuclei


def hematoxylin(field: np.ndarray) -> np.ndarray:
    """Smoothed hematoxylin density; black artefacts count as unstained."""
    from scipy.ndimage import gaussian_filter
    from skimage.color import rgb2hed

    stain = np.where(field.max(axis=-1) < BLACK, 0, rgb2hed(field)[..., 0])
    return gaussian_filter(stain, 1.5).astype(np.float32)


def segment(stain: np.ndarray, threshold: float) -> np.ndarray:
    """Label image of whole nuclei in one field; objects cut by its border are dropped."""
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.morphology import disk
    from skimage.segmentation import clear_border, watershed

    mask = ndi.binary_opening(stain > threshold, disk(3))
    mask = ndi.binary_fill_holes(mask)
    distance = ndi.gaussian_filter(ndi.distance_transform_edt(mask), 2.0)
    peaks = peak_local_max(
        distance, min_distance=9, labels=ndi.label(mask)[0], exclude_border=False
    )
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = clear_border(watershed(-distance, markers, mask=mask))
    area = np.bincount(labels.ravel()) * UM_PER_PX**2
    keep = (area >= AREA_UM2[0]) & (area <= AREA_UM2[1])
    keep[0] = False
    return np.where(keep[labels], labels, 0)


def measure(labels: np.ndarray, stain: np.ndarray) -> np.ndarray:
    """Morphometry rows of one field, ordered by label."""
    from scipy.spatial import cKDTree
    from skimage.measure import regionprops_table

    p = regionprops_table(
        labels,
        stain,
        properties=("area", "centroid", "eccentricity", "solidity", "intensity_mean", "intensity_std"),
    )  # fmt: skip
    centres = np.column_stack((p["centroid-0"], p["centroid-1"])) * UM_PER_PX
    nearest, near = np.full(len(centres), 2 * NEIGHBOUR_UM), np.zeros(len(centres))
    if len(centres) > 1:
        tree = cKDTree(centres)
        nearest = np.minimum(tree.query(centres, k=2)[0][:, 1], 2 * NEIGHBOUR_UM)
        near = tree.query_ball_point(centres, NEIGHBOUR_UM, return_length=True) - 1
    return np.column_stack(
        (p["area"] * UM_PER_PX**2, p["eccentricity"], p["solidity"],
         p["intensity_mean"], p["intensity_std"], nearest, near)
    ).astype(np.float32)  # fmt: skip


def patch_overlap(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(nucleus, patch, pixels)`` for every nucleus-patch overlap in one field.

    Nuclei are numbered 0.. in label order, the order of ``measure``.
    """
    rows, columns = np.nonzero(labels)
    _, nucleus = np.unique(labels[rows, columns], return_inverse=True)
    patch = (rows // PATCH_PX) * GRID + columns // PATCH_PX
    pairs, pixels = np.unique(nucleus * GRID**2 + patch, return_counts=True)
    return pairs // GRID**2, pairs % GRID**2, pixels


def find_nuclei(fields: np.ndarray) -> dict:
    """Nuclei of one slide with one Otsu threshold pooled over its fields."""
    from skimage.filters import threshold_otsu

    stain = np.stack([hematoxylin(field) for field in fields])
    threshold = float(threshold_otsu(stain[:, ::4, ::4]))
    labels = [segment(field, threshold) for field in stain]
    rows, overlaps, seen = [], [], 0
    for index, (found, field) in enumerate(zip(labels, stain, strict=True)):
        if not found.any():
            continue
        rows.append(measure(found, field))
        nucleus, patch, pixels = patch_overlap(found)
        overlaps.append((nucleus + seen, patch + index * GRID**2, pixels))
        seen += len(rows[-1])
    empty = np.empty(0, dtype=np.int64)
    nucleus, patch, pixels = (
        (np.concatenate(parts) for parts in zip(*overlaps, strict=True))
        if overlaps
        else (empty, empty, empty)
    )
    return {
        "morphometry": np.concatenate(rows)
        if rows
        else np.empty((0, len(MORPHOMETRY)), np.float32),
        "nucleus": nucleus.astype(np.int64),
        "patch": patch.astype(np.int64),
        "pixels": pixels.astype(np.float32),
        "threshold": threshold,
        "outline": labels[0],
    }


class SlideFields:
    """One item is one slide: its level-0 fields and segmented nuclei."""

    def __init__(self, slides: list[dict], qc: Path):
        self.slides, self.qc = slides, qc

    def __len__(self) -> int:
        return len(self.slides)

    def __getitem__(self, index: int) -> tuple[int, np.ndarray, dict]:
        slide = self.slides[index]
        fields = read_fields(slide)
        nuclei = find_nuclei(fields)
        outline = nuclei.pop("outline")
        if slide["qc"] is not None:
            from PIL import Image
            from skimage.segmentation import mark_boundaries

            marked = mark_boundaries(fields[0], outline, color=(1, 1, 0))
            pair = np.concatenate((fields[0], np.uint8(marked * 255)), axis=1)
            Image.fromarray(pair).save(self.qc / slide["qc"])
        return index, fields, nuclei


# ------------------------------------------------------------------ embedding


def field_tokens(module, fields, normalize, batch: int):
    """CLS tokens and patch tokens in field raster order for ``fields`` (F, 448, 448, 3)."""
    import torch

    count, side = len(fields), FIELD_PX // TILE_PX
    tiles = fields.view(count, side, TILE_PX, side, TILE_PX, 3)
    tiles = tiles.permute(0, 1, 3, 2, 4, 5).reshape(-1, TILE_PX, TILE_PX, 3)
    tokens = torch.cat(
        [module.forward_features(normalize(t)).float() for t in tiles.split(batch)]
    )
    cls, patches = tokens[:, 0], tokens[:, 5:]
    grid = TILE_PX // PATCH_PX
    patches = patches.reshape(count, side, side, grid, grid, -1)
    patches = patches.permute(0, 1, 3, 2, 4, 5).reshape(count * GRID**2, -1)
    return cls, patches


def pool(cls, patches, nuclei: dict, chosen: np.ndarray) -> dict[str, np.ndarray]:
    """Slide means and the area-weighted patch average of each chosen nucleus."""
    import torch

    device = patches.device
    nucleus, patch, pixels = (
        torch.from_numpy(nuclei[key]).to(device)
        for key in ("nucleus", "patch", "pixels")
    )
    share = torch.zeros(len(patches), device=device).index_add_(0, patch, pixels)
    share = share / PATCH_PX**2
    means = [cls.mean(0), patches.mean(0)]
    for weight in (share, 1 - share):
        total = weight.sum()
        # A slide without nuclei keeps the plain patch mean.
        means.append(weight @ patches / total if total > 0 else patches.mean(0))
    position = torch.full((len(nuclei["morphometry"]),), -1, device=device)
    position[torch.from_numpy(chosen).to(device)] = torch.arange(
        len(chosen), device=device
    )
    keep = position[nucleus] >= 0
    row, weight = position[nucleus][keep], pixels[keep]
    vectors = torch.zeros(len(chosen), patches.shape[1], device=device)
    vectors.index_add_(0, row, patches[patch[keep]] * weight[:, None])
    size = torch.zeros(len(chosen), device=device).index_add_(0, row, weight)
    vectors = vectors / size[:, None]
    return {
        "means": torch.stack(means).cpu().numpy(),
        "nuclei": vectors.cpu().numpy().astype(np.float16),
    }


def staged_slides(config: dict, roster: dict, slides: list[str], work: Path) -> list:
    uri = config["selection"]["uri"]
    with _staged_file(uri, _local_dir(uri), "manifest.json", None, work) as path:
        entries = selection.shard_entries(selection.load_manifest(path), roster, slides)
    with _staged_file(uri, _local_dir(uri), "frozen.tar.gz", None, work) as path:
        tables = selection.extract_tiles(path, entries, work)
    return [
        {
            "slide_id": slide,
            "split": entries[slide]["split"],
            "path": selection._source_path(entries[slide]["path"]),
            "level": entries[slide]["level"],
            "source_stat": entries[slide].get("source_stat"),
            "xy": selection.residual90(tables[slide]),
        }
        for slide in slides
    ]


def load_module(device):
    from scripts.ml.run_e568_h1_cls_patchmean_embed import load_model

    return load_model(device).module


def run(
    config: dict,
    shard: int,
    output: Path,
    scratch: Path,
    *,
    batch: int = 64,
    workers: int = 12,
    device: str = "cuda:0",
    module_factory=load_module,
) -> dict:
    import torch
    from torch.utils.data import DataLoader

    from preprocessing.resolution_embeddings import _normalize
    from preprocessing.tile_encoders import ENCODERS

    if config["reference_roster"]["sha256"] != selection.ROSTER_SHA256:
        raise ValueError("Expected the pinned development roster")
    started = perf_counter()
    roster = load_reference_roster(config)
    names = selection.shard_slides(roster, shard, SHARDS)
    for folder in (scratch, output / "qc", *(output / s for s in selection.SPLITS)):
        folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="e662-", dir=scratch) as temp:
        slides = staged_slides(config, roster, names, Path(temp))

    def target(slide: dict) -> Path:
        return output / slide["split"] / f"{slide['slide_id']}.npz"

    for index, slide in enumerate(slides):
        slide["qc"] = f"shard{shard}-{index}.png" if index < QC_SLIDES else None
    todo = [slide for slide in slides if not target(slide).exists()]
    gpu = torch.device(device)
    module = module_factory(gpu)
    spec = ENCODERS["h_optimus_1"]
    mean = torch.tensor(spec.mean, device=gpu) * 255
    scale = (torch.tensor(spec.std, device=gpu) * 255).reciprocal()
    extra = (
        {"multiprocessing_context": "spawn", "prefetch_factor": 1, "timeout": 1800}
        if workers
        else {}
    )
    loader = DataLoader(
        SlideFields(todo, output / "qc"), batch_size=None, num_workers=workers, **extra
    )
    with torch.inference_mode():
        for index, fields, nuclei in loader:
            slide = todo[index]
            nuclei = {k: np.asarray(v) for k, v in nuclei.items()}
            found = len(nuclei["morphometry"])
            rng = slide_rng(slide["slide_id"], "nuclei")
            chosen = np.sort(rng.choice(found, min(NUCLEI, found), replace=False))
            cls, patches = field_tokens(
                module,
                torch.as_tensor(fields).to(gpu),
                lambda tiles: _normalize(tiles, mean, scale),
                batch,
            )
            result = pool(cls, patches, nuclei, chosen)
            if not all(np.isfinite(value).all() for value in result.values()):
                raise ValueError("Nonfinite slide features")
            partial = target(slide).with_suffix(".partial.npz")
            np.savez(
                partial,
                **result,
                chosen=chosen,
                morphometry=nuclei["morphometry"],
                fields=len(fields),
                threshold=nuclei["threshold"],
                level=slide["level"],
            )
            partial.replace(target(slide))
    result = summarize(slides, target, shard)
    result["seconds"] = perf_counter() - started
    result["embedded_this_run"] = len(todo)
    write_json(output / f"shard{shard}.private.json", result)
    return {key: value for key, value in result.items() if key != "slides"}


def summarize(slides: list[dict], target, shard: int) -> dict:
    """Shard manifest: file digests per slide, plus ID-free segmentation counts."""
    files, nuclei, area, fields, upsampled, lost = {}, [], [], 0, 0, []
    for slide in slides:
        path = target(slide)
        with np.load(path, allow_pickle=False) as data:
            nuclei.append(len(data["morphometry"]) / int(data["fields"]))
            if len(data["morphometry"]):
                area.append(float(np.median(data["morphometry"][:, 0])))
            fields += int(data["fields"])
            upsampled += int(data["level"]) == 0
            lost.append(min(FIELDS, len(slide["xy"])) - int(data["fields"]))
        files[slide["slide_id"]] = {
            "file": f"{slide['split']}/{path.name}",
            "sha256": file_digest(path),
        }
    quantiles = (0.05, 0.5, 0.95)
    return {
        "experiment": EXPERIMENT,
        "shard": shard,
        "slides": files,
        "slide_count": len(files),
        "fields": fields,
        "unreadable_fields": sum(lost),
        "slides_with_unreadable_fields": sum(n > 0 for n in lost),
        "slides_scanned_at_level_1_resolution": upsampled,
        "nuclei_per_field_quantiles": np.quantile(nuclei, quantiles).tolist(),
        "median_area_um2_quantiles": np.quantile(area, quantiles).tolist(),
        "test_inputs": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/scratch/e662"))
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    result = run(config, args.shard, args.output, args.scratch, workers=args.workers)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
