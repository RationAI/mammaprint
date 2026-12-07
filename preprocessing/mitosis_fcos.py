"""Detect mitotic figures with the MIDOG++ FCOS-x101 inside CM5 cancer regions at L0.

Pre-registration: outputs/2026-12-06-mitosis-fcos/preregistration.md. Fields are
1024 x 1024 level-0 crops (~0.25 µm/px) on a slide-aligned grid. A field is
eligible when at least half its area is cancer (heatmap probability > 0.5, the
CM5 rule). Per slide, a seeded random sample of eligible fields covering ~10 mm²
plus three seeded 6 x 6 blocks of contiguous fields (hotspot candidates) are run.
Every candidate scoring >= 0.2 is stored so the threshold can be revisited; the
frozen positive rule is the MIDOG25 reference rule, score > 0.548.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset


if TYPE_CHECKING:
    from mlflow import MlflowClient


WORKFLOW = "mitosis-fcos-detection"
CHECKPOINT_URL = "https://github.com/jonas-amme/FCOS_Inference_CLI/releases/download/v1.0.0/FCOS_x101.ckpt"
CHECKPOINT_SHA256 = "11d573409b6a761edc03946b1f7b88443d00df0db1c2e07989a27a0bda66c33e"
CHECKPOINT_BYTES = 1_139_301_593
FCOS_CLI_COMMIT = "ad28c685680cf922566ef929a47b9293401c872d"
HEATMAP_RUN = "70b1c915966d43e3b5be46668075bd93"  # CM5 cancer heatmaps (configs/data/default.yaml)

FIELD = 1024  # level-0 pixels, the detector's training patch size
SCORE_FLOOR = 0.2  # candidates kept for later threshold analysis (MIDOG25 AP setting)
POSITIVE = 0.548  # frozen MIDOG25 reference decision threshold
CANCER_PIXEL = 128  # uint8 heatmap value for probability > 0.5 (floor(255 * p))
MIN_CANCER_FRACTION = 0.5
SAMPLE_MM2 = 10.0
BLOCKS = 3
BLOCK_SIDE = 6
SEED = 20261206
MPP0_RANGE = (0.20, 0.30)
EXTRA_CUTOFFS = {"p30": 77, "p70": 179}  # uint8 values for probability > 0.3 / > 0.7
HEATMAP_MAX_CELL = 32  # coarsest heatmap level with <= 32 L0 px per heatmap pixel


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_checkpoint(path: Path) -> Path:
    """Download (if absent) and verify the pinned checkpoint bytes."""
    if not path.exists():
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(CHECKPOINT_URL, partial)
        partial.rename(path)
    if path.stat().st_size != CHECKPOINT_BYTES or sha256(path) != CHECKPOINT_SHA256:
        raise ValueError(f"Checkpoint {path} does not match the pinned SHA-256")
    return path


def build_model(checkpoint: Path) -> torch.nn.Module:
    """Rebuild FCOS_x101 exactly as FCOS_Inference_CLI's make_fcos_model and load strictly."""
    from torchvision.models import resnet
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
    from torchvision.models.detection.fcos import FCOS
    from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

    returned_layers = [1, 2, 3, 4]
    backbone = _resnet_fpn_extractor(
        resnet.resnext101_32x8d(weights=None),
        trainable_layers=5,
        returned_layers=returned_layers,
        extra_blocks=LastLevelMaxPool(),
    )
    sizes = ((8,), (16,), (32,), (64,), (128,))
    sizes = tuple([sizes[0]] + [sizes[i] for i in returned_layers])
    model = FCOS(
        backbone,
        2,
        anchor_generator=AnchorGenerator(sizes, ((1.0,),) * len(sizes)),
        min_size=FIELD,
        max_size=FIELD,
        center_sampling_radius=1.5,
        score_thresh=SCORE_FLOOR,
        nms_thresh=0.6,
        detections_per_img=300,
        topk_candidates=1000,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    state = {key.removeprefix("model."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval()


def cancer_raster(
    heatmap: Path, slide_dims: tuple[int, int]
) -> tuple[np.ndarray, float]:
    """Return the uint8 cancer heatmap (255 * probability) and its pixels per L0 pixel."""
    from ratiopath.openslide import OpenSlide

    with OpenSlide(str(heatmap)) as reader:
        level = 0
        for index, dims in enumerate(reader.level_dimensions):
            if slide_dims[0] / dims[0] <= HEATMAP_MAX_CELL:
                level = index
        dims = reader.level_dimensions[level]
        scale_x, scale_y = dims[0] / slide_dims[0], dims[1] / slide_dims[1]
        if abs(scale_x / scale_y - 1) > 0.02:
            raise ValueError(
                f"Heatmap aspect differs from slide: {scale_x} vs {scale_y}"
            )
        image = np.asarray(reader.read_region((0, 0), level, dims))
    return np.ascontiguousarray(image[..., 0]), scale_x


def choose_fields(
    raster: np.ndarray,
    scale: float,
    slide_dims: tuple[int, int],
    mpp0: float,
    key: str,
) -> list[dict[str, Any]]:
    """Seeded sample + seeded blocks of eligible 1024-px L0 grid cells.

    Eligibility uses the frozen CM5 cutoff; fractions at the other cutoffs are
    stored only so counting can be re-masked later without a rerun.
    """
    nx, ny = slide_dims[0] // FIELD, slide_dims[1] // FIELD
    fractions = {
        name: _cell_fractions(raster >= pixel, scale, nx, ny)
        for name, pixel in EXTRA_CUTOFFS.items()
    }
    fraction = _cell_fractions(raster >= CANCER_PIXEL, scale, nx, ny)
    eligible = np.argwhere(fraction >= MIN_CANCER_FRACTION)  # (gy, gx)
    return _pick(fraction, fractions, eligible, mpp0, key)


def _cell_fractions(mask: np.ndarray, scale: float, nx: int, ny: int) -> np.ndarray:
    integral = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    fraction = np.zeros((ny, nx))
    for gy in range(ny):
        y0, y1 = (round(v * FIELD * scale) for v in (gy, gy + 1))
        for gx in range(nx):
            x0, x1 = (round(v * FIELD * scale) for v in (gx, gx + 1))
            y1c, x1c = (
                min(max(y1, y0 + 1), mask.shape[0]),
                min(max(x1, x0 + 1), mask.shape[1]),
            )
            if y0 >= mask.shape[0] or x0 >= mask.shape[1]:
                continue
            area = (y1c - y0) * (x1c - x0)
            total = (
                integral[y1c, x1c]
                - integral[y0, x1c]
                - integral[y1c, x0]
                + integral[y0, x0]
            )
            fraction[gy, gx] = total / area
    return fraction


def _pick(fraction, fractions, eligible, mpp0: float, key: str) -> list[dict[str, Any]]:
    rng = np.random.default_rng(
        [SEED, int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)]
    )
    field_mm2 = (FIELD * mpp0 / 1000) ** 2
    roles: dict[tuple[int, int], dict[str, Any]] = {}
    if len(eligible):
        count = min(len(eligible), math.ceil(SAMPLE_MM2 / field_mm2))
        for gy, gx in eligible[rng.choice(len(eligible), count, replace=False)]:
            roles.setdefault((gy, gx), {"sample": False, "block": -1})["sample"] = True
        lookup = {tuple(cell) for cell in eligible.tolist()}
        centres = eligible[
            rng.choice(len(eligible), min(BLOCKS, len(eligible)), replace=False)
        ]
        low = -(BLOCK_SIDE // 2) + 1
        for block, (cy, cx) in enumerate(centres):
            for dy in range(low, low + BLOCK_SIDE):
                for dx in range(low, low + BLOCK_SIDE):
                    cell = (int(cy + dy), int(cx + dx))
                    if cell in lookup:
                        entry = roles.setdefault(cell, {"sample": False, "block": -1})
                        if entry["block"] < 0:
                            entry["block"] = block
    return [
        {
            "gx": gx,
            "gy": gy,
            "x0": gx * FIELD,
            "y0": gy * FIELD,
            "cancer_fraction": float(fraction[gy, gx]),
            "cancer_mm2": float(fraction[gy, gx] * field_mm2),
            **{
                f"cancer_fraction_{name}": float(values[gy, gx])
                for name, values in fractions.items()
            },
            **role,
        }
        for (gy, gx), role in sorted(roles.items())
    ]


def _collate(batch):
    return tuple(zip(*batch, strict=True))


class Crops(Dataset[tuple[torch.Tensor | None, int, str]]):
    def __init__(self, slide: str, fields: list[dict[str, Any]]):
        self.slide, self.fields, self.reader = slide, fields, None

    def __len__(self) -> int:
        return len(self.fields)

    def __getitem__(self, index: int) -> tuple[torch.Tensor | None, int, str]:
        import openslide

        field = self.fields[index]
        try:
            if self.reader is None:
                self.reader = openslide.OpenSlide(self.slide)
            image = self.reader.read_region(
                (field["x0"], field["y0"]), 0, (FIELD, FIELD)
            )
        except openslide.OpenSlideError as exc:
            # A corrupt region poisons the handle; reopen for the next field.
            self.reader = None
            return None, index, f"{type(exc).__name__}: {exc}"
        array = np.array(image.convert("RGB"))
        return torch.from_numpy(array).permute(2, 0, 1).float() / 255.0, index, ""


def detect(
    model: torch.nn.Module,
    slide: str,
    fields: list[dict[str, Any]],
    mask: np.ndarray,
    scale: float,
    device: torch.device,
    batch_size: int,
    workers: int,
    timing: dict[str, float],
) -> list[dict[str, Any]]:
    """Run FCOS on every readable field; marks field["read_ok"] and times the loop."""
    loader = DataLoader(
        Crops(slide, fields),
        batch_size=batch_size,
        num_workers=workers,
        collate_fn=_collate,
        pin_memory=device.type == "cuda",
        prefetch_factor=4 if workers else None,
        persistent_workers=False,
    )
    rows = []
    with torch.inference_mode():
        tick = time.perf_counter()
        for images, indices, errors in loader:
            timing["wait_s"] += time.perf_counter() - tick
            tick = time.perf_counter()
            for index, error in zip(indices, errors, strict=True):
                fields[index]["read_ok"] = not error
                fields[index]["read_error"] = error
            good = [
                (i, im) for i, im in zip(indices, images, strict=True) if im is not None
            ]
            if not good:
                tick = time.perf_counter()
                continue
            outputs = model([im.to(device, non_blocking=True) for _, im in good])
            if device.type == "cuda":
                torch.cuda.synchronize()
            timing["gpu_s"] += time.perf_counter() - tick
            tick = time.perf_counter()
            for (index, _), output in zip(good, outputs, strict=True):
                field = fields[index]
                boxes = output["boxes"].float().cpu().numpy()
                for box, score, label in zip(
                    boxes,
                    output["scores"].cpu().numpy(),
                    output["labels"].cpu().numpy(),
                    strict=True,
                ):
                    cx = field["x0"] + (box[0] + box[2]) / 2
                    cy = field["y0"] + (box[1] + box[3]) / 2
                    hx = min(int(cx * scale), mask.shape[1] - 1)
                    hy = min(int(cy * scale), mask.shape[0] - 1)
                    rows.append(
                        {
                            "field": index,
                            "x": float(cx),
                            "y": float(cy),
                            "w": float(box[2] - box[0]),
                            "h": float(box[3] - box[1]),
                            "score": float(score),
                            "label": int(label),
                            "in_cancer": bool(mask[hy, hx] >= CANCER_PIXEL),
                            "cancer_value": int(mask[hy, hx]),
                        }
                    )
    return rows


def summarize(slide: dict[str, Any], mpp0: float, fields, detections) -> dict[str, Any]:
    positive = [d for d in detections if d["score"] > POSITIVE and d["in_cancer"]]
    per_field = np.bincount([d["field"] for d in positive], minlength=len(fields))
    sample = [i for i, f in enumerate(fields) if f["sample"] and f["read_ok"]]
    sample_mm2 = sum(fields[i]["cancer_mm2"] for i in sample)
    blocks = {}
    for block in range(BLOCKS):
        members = [
            i for i, f in enumerate(fields) if f["block"] == block and f["read_ok"]
        ]
        area = sum(fields[i]["cancer_mm2"] for i in members)
        if area > 0:
            blocks[block] = float(per_field[members].sum() / area)
    return {
        "slide_id": slide["slide_id"],
        "split": slide["split"],
        "mpp0": mpp0,
        "fields": len(fields),
        "unreadable_fields": sum(not f["read_ok"] for f in fields),
        "sample_fields": len(sample),
        "sample_cancer_mm2": sample_mm2,
        "sample_mitoses": int(per_field[sample].sum()) if sample else 0,
        "density_per_mm2": float(per_field[sample].sum() / sample_mm2)
        if sample_mm2
        else float("nan"),
        "block_max_density_per_mm2": max(blocks.values(), default=float("nan")),
        "candidates": len(detections),
        "label_counts": json.dumps(
            {
                str(k): int(v)
                for k, v in zip(
                    *np.unique([d["label"] for d in detections], return_counts=True),
                    strict=True,
                )
            }
        ),
    }


def overlays(slide: str, fields, detections, destination: Path, limit: int) -> None:
    """Save the top fields by positive count plus seeded random ones, boxes drawn."""
    import openslide
    from PIL import ImageDraw

    positives = np.bincount(
        [d["field"] for d in detections if d["score"] > POSITIVE], minlength=len(fields)
    )
    chosen = list(np.argsort(-positives, kind="stable")[: limit // 2])
    chosen = [i for i in chosen if fields[i]["read_ok"]]
    rest = [i for i in range(len(fields)) if i not in chosen and fields[i]["read_ok"]]
    rng = np.random.default_rng(SEED)
    chosen += (
        list(rng.choice(rest, min(limit - len(chosen), len(rest)), replace=False))
        if rest
        else []
    )
    destination.mkdir(parents=True, exist_ok=True)
    with openslide.OpenSlide(slide) as reader:
        for index in chosen:
            field = fields[int(index)]
            image = reader.read_region(
                (field["x0"], field["y0"]), 0, (FIELD, FIELD)
            ).convert("RGB")
            draw = ImageDraw.Draw(image)
            for d in detections:
                if d["field"] != index:
                    continue
                x, y = d["x"] - field["x0"], d["y"] - field["y0"]
                color = (255, 0, 0) if d["score"] > POSITIVE else (255, 200, 0)
                draw.rectangle(
                    (x - d["w"] / 2, y - d["h"] / 2, x + d["w"] / 2, y + d["h"] / 2),
                    outline=color,
                    width=3,
                )
                draw.text(
                    (x + d["w"] / 2 + 2, y - d["h"] / 2),
                    f"{d['score']:.2f}",
                    fill=color,
                )
            image.save(
                destination
                / f"field_{field['gx']}_{field['gy']}_n{int(positives[index])}.jpg",
                quality=90,
            )


def run(client: MlflowClient, args: argparse.Namespace) -> int:
    import openslide

    from preprocessing.reembed_l1_dataset import _source

    experiment = client.get_experiment_by_name("MammaPrint")
    if experiment is None:
        raise ValueError("MammaPrint MLflow experiment does not exist")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.dataset = "cancer_mask_5"
    _, _, selection = _source(client, args, experiment.experiment_id)
    slides = sorted(
        (
            s
            for s in selection["slides"]
            if s["split"] == args.split and s["tile_count"] > 0
        ),
        key=lambda s: s["slide_id"],
    )
    if args.expected_slides is not None and len(slides) != args.expected_slides:
        raise ValueError(
            f"{args.split} roster has {len(slides)} eligible slides, expected {args.expected_slides}"
        )
    if args.slide_ids:
        wanted = set(args.slide_ids.split(","))
        slides = [s for s in slides if s["slide_id"] in wanted]
    elif args.limit:
        order = np.random.default_rng(SEED).permutation(len(slides))[: args.limit]
        slides = [slides[i] for i in sorted(order)]
    slides = slides[args.shard :: args.num_shards]
    if not slides:
        raise ValueError("The requested detector shard is empty")
    checkpoint = fetch_checkpoint(args.work_dir / "FCOS_x101.ckpt")
    tags = {
        "workflow": WORKFLOW
        if args.split == "train"
        else "mitosis-fcos-heldout-detection",
        "detector_split": args.split,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "fcos_cli_commit": FCOS_CLI_COMMIT,
        "selection_run_id": args.selection_run_id,
        "selection_digest": args.selection_digest,
        "heatmap_run_id": HEATMAP_RUN,
        "runtime_id": args.runtime_id,
        "worker_sha256": sha256(Path(__file__)),
        "smoke": str(bool(args.limit or args.slide_ids)).lower(),
        "shard": f"{args.shard}/{args.num_shards}",
    }
    print(json.dumps({**tags, "slides": len(slides)}), flush=True)
    if args.dry_run:
        return 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.split != "train" and device.type != "cuda":
        raise RuntimeError("Held-out detector production requires the requested GPU")
    model = build_model(checkpoint).to(device)
    run_id = client.create_run(
        experiment.experiment_id,
        run_name=f"mitosis FCOS-x101 CM5 L0 {args.split} {tags['shard']}",
        tags=tags,
    ).info.run_id
    print(f"MLflow run {run_id}", flush=True)

    def prepare(slide: dict[str, Any]) -> dict[str, Any]:
        """CPU/network part of a slide; runs one slide ahead of the GPU."""
        began = time.perf_counter()
        with openslide.OpenSlide(slide["path"]) as reader:
            dims = reader.dimensions
            mpp0 = float(reader.properties[openslide.PROPERTY_NAME_MPP_X])
        if not MPP0_RANGE[0] <= mpp0 <= MPP0_RANGE[1]:
            raise ValueError(f"Level-0 resolution {mpp0} µm/px is outside {MPP0_RANGE}")
        heatmap_name = Path(slide["path"]).with_suffix(".tiff").name
        heatmap = Path(
            client.download_artifacts(
                HEATMAP_RUN,
                f"heatmaps/{heatmap_name}",
                str(args.work_dir / "heatmaps" / slide["slide_id"]),
            )
        )
        mask, scale = cancer_raster(heatmap, dims)
        heatmap.unlink(missing_ok=True)
        fields = choose_fields(mask, scale, dims, mpp0, slide["slide_id"])
        return {"mpp0": mpp0, "mask": mask, "scale": scale, "fields": fields,
                "prepare_s": time.perf_counter() - began}  # fmt: skip

    summaries, failures = [], []
    pool = ThreadPoolExecutor(max_workers=2)
    pending = pool.submit(prepare, slides[0]) if slides else None
    try:
        for number, slide in enumerate(slides):
            start = time.perf_counter()
            stem = slide["slide_id"]
            current = pending
            pending = (
                pool.submit(prepare, slides[number + 1])
                if number + 1 < len(slides)
                else None
            )
            try:
                prepared = current.result()
                fields, mask, scale = (prepared[k] for k in ("fields", "mask", "scale"))
                timing = {
                    "prepare_s": prepared["prepare_s"],
                    "wait_s": 0.0,
                    "gpu_s": 0.0,
                }
                detections = detect(
                    model,
                    slide["path"],
                    fields,
                    mask,
                    scale,
                    device,
                    args.batch_size,
                    args.workers,
                    timing,
                )
                out = args.work_dir / "out" / stem
                out.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pylist(fields), out / "fields.parquet")
                pq.write_table(
                    pa.Table.from_pylist(detections)
                    if detections
                    else pa.table(
                        {
                            k: pa.array([], t)
                            for k, t in [
                                ("field", pa.int64()),
                                ("x", pa.float64()),
                                ("y", pa.float64()),
                                ("w", pa.float64()),
                                ("h", pa.float64()),
                                ("score", pa.float64()),
                                ("label", pa.int64()),
                                ("in_cancer", pa.bool_()),
                                ("cancer_value", pa.int64()),
                            ]
                        }
                    ),
                    out / "detections.parquet",
                )
                if args.overlays:
                    overlays(
                        slide["path"],
                        fields,
                        detections,
                        out / "overlays",
                        args.overlays,
                    )
                summary = summarize(slide, prepared["mpp0"], fields, detections)
                summary.update({k: round(v, 2) for k, v in timing.items()})
                summary["seconds"] = round(time.perf_counter() - start, 2)
                if args.split != "train" and not math.isfinite(
                    summary["density_per_mm2"]
                ):
                    raise ValueError(
                        "Held-out slide has no readable sampled cancer area"
                    )
                client.log_artifacts(run_id, str(out), artifact_path=f"slides/{stem}")
                summaries.append(summary)
                shutil.rmtree(out, ignore_errors=True)
                print(
                    json.dumps({"n": number + 1, "of": len(slides), **summary}),
                    flush=True,
                )
            except Exception as exc:  # record and continue; reported at the end
                failures.append(
                    {"slide_id": stem, "error": f"{type(exc).__name__}: {exc}"}
                )
                print(json.dumps(failures[-1])[:2000], flush=True)
        table = args.work_dir / "summary.parquet"
        pq.write_table(pa.Table.from_pylist(summaries), table)
        client.log_artifact(run_id, str(table))
        report = args.work_dir / "run.json"
        report.write_text(
            json.dumps(
                {
                    "failures": failures,
                    "torch": torch.__version__,
                    "device": torch.cuda.get_device_name(0)
                    if device.type == "cuda"
                    else "cpu",
                    "constants": {
                        k: globals()[k]
                        for k in (
                            "FIELD",
                            "SCORE_FLOOR",
                            "POSITIVE",
                            "CANCER_PIXEL",
                            "MIN_CANCER_FRACTION",
                            "SAMPLE_MM2",
                            "BLOCKS",
                            "BLOCK_SIDE",
                            "SEED",
                            "MPP0_RANGE",
                        )
                    },
                },
                indent=2,
            )
        )
        client.log_artifact(run_id, str(report))
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    pool.shutdown(wait=False, cancel_futures=True)
    # Isolated unreadable slides are data findings, not job failures.
    tolerated = not failures or (
        args.split == "train" and len(failures) <= max(1, len(slides) // 20)
    )
    client.set_tag(run_id, "failed_slides", str(len(failures)))
    client.set_terminated(run_id, status="FINISHED" if tolerated else "FAILED")
    return 0 if tolerated else 1


def main() -> int:
    from mlflow import MlflowClient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-run-id", required=True)
    parser.add_argument("--selection-digest", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--runtime-id", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--expected-slides", type=int)
    parser.add_argument(
        "--limit", type=int, default=0, help="Seeded subset of the chosen split (smoke)"
    )
    parser.add_argument(
        "--slide-ids", default="", help="Comma-separated explicit slide IDs"
    )
    parser.add_argument(
        "--shard", type=int, default=0, help="-1: JOB_COMPLETION_INDEX + --shard-offset"
    )
    parser.add_argument("--shard-offset", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--overlays", type=int, default=0, help="Overlay JPEGs per slide"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.shard < 0:
        args.shard = int(os.environ["JOB_COMPLETION_INDEX"]) + args.shard_offset
    if not 0 <= args.shard < args.num_shards:
        parser.error(f"shard {args.shard} is outside 0..{args.num_shards - 1}")
    torch.backends.cudnn.benchmark = True  # fixed 1024 x 1024 inputs
    return run(MlflowClient(), args)


if __name__ == "__main__":
    raise SystemExit(main())
