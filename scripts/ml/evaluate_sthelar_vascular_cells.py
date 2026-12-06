"""Score registered STHELAR nuclear centers with the frozen BEETLE ROI model."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.beetle_roi_inference import (
    CHECKPOINT_SHA256,
    CORE,
    RUNTIME_LABELS,
    SPACING_UM,
    BeetleROI,
)
from scripts.ml.evaluate_bcss_vessel_epithelium import verified_path
from scripts.ml.evaluate_tcga_skrede_mask_reference import write_rows
from scripts.ml.run_tcga_beetle_mask_reference import check_probabilities, load_manifest


GROUPS = ("Blood_vessel", "Fibroblast", "Epithelial")
SIDE = 1344
GUARD = 6
RADIUS = 2
OFFSETS = ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2), (4, 0), (-4, 0), (0, 4), (0, -4))


def load_centroids(path):
    with path.open(newline="") as stream:
        records = [r for r in csv.DictReader(stream) if r["group"] in GROUPS]
    seen = {r["cell_id"] for r in records}
    if len(seen) != len(records) or "" in seen:
        raise ValueError("Nucleus identifiers must be unique within a field")
    coords = np.array(
        [(float(r["x_um"]), float(r["y_um"])) for r in records], dtype=np.float64
    ).reshape(-1, 2)
    width = CORE * SPACING_UM
    if not np.all(np.isfinite(coords) & (coords >= 0) & (coords < width)):
        raise ValueError("Nucleus positions must be finite and in the central core")
    guard = ((coords >= GUARD) & (coords < width - GUARD)).all(axis=1)
    return coords[guard], np.array([r["group"] for r in records], dtype=str)[guard]


def disk_means(probabilities, positions, delta):
    centers = (positions + delta) / SPACING_UM
    base = np.floor(centers).astype(np.int32)
    r = int(RADIUS / SPACING_UM)
    dy, dx = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1), indexing="ij")
    px = base[:, [0]] + dx.ravel()
    py = base[:, [1]] + dy.ravel()
    disk = (px + 0.5 - centers[:, [0]]) ** 2 + (py + 0.5 - centers[:, [1]]) ** 2 <= r**2
    if np.any((px < 0) | (py < 0) | (px >= CORE) | (py >= CORE)):
        raise ValueError("The offset and disk exceed the common core guard")
    return (probabilities[:, py, px] * disk).sum(axis=2, dtype=np.float64).T / disk.sum(
        axis=1
    )[:, None]


def evaluate(case, probabilities, centers, groups, threshold):
    rows = []
    for dx, dy in OFFSETS:
        means = disk_means(probabilities, centers, (dx, dy))
        for group in GROUPS:
            group_means = means[groups == group]
            n = len(group_means)
            epi = group_means[:, 2] + group_means[:, 3]
            rows.append(
                {
                    "case": case,
                    "shift_x_um": dx,
                    "shift_y_um": dy,
                    "group": group,
                    "nuclei": n,
                    "epithelial_mean": float(epi.mean()) if n else None,
                    "threshold_positive_fraction": float((epi >= threshold).mean())
                    if n
                    else None,
                    "winner_positive_fraction": float(
                        np.isin(group_means.argmax(axis=1), (2, 3)).mean()
                    )
                    if n
                    else None,
                    **{
                        f"mean_p{i}": float(group_means[:, i].mean()) if n else None
                        for i in range(len(RUNTIME_LABELS))
                    },
                }
            )
    return rows


def contrasts(rows):
    by_case_and_shift = {}
    for row in rows:
        key = (row["case"], row["shift_x_um"], row["shift_y_um"])
        by_case_and_shift.setdefault(key, {})[row["group"]] = row["epithelial_mean"]
    pairs = []
    for (case, dx, dy), values in by_case_and_shift.items():
        vessel, fibroblast, epithelial = (values[g] for g in GROUPS)
        pairs.append(
            {
                "case": case,
                "shift_x_um": dx,
                "shift_y_um": dy,
                "vessel_minus_fibroblast": vessel - fibroblast
                if vessel is not None and fibroblast is not None
                else None,
                "epithelium_minus_vessel": epithelial - vessel
                if epithelial is not None and vessel is not None
                else None,
            }
        )
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fields", "thresholds", "protocol", "preflight", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fields", "thresholds", "protocol"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or file_digest(args.protocol) != args.protocol_sha256:
        raise ValueError("The output exists or protocol digest changed")
    started = perf_counter()
    fields = load_manifest(args.fields, args.fields_sha256)["fields"]
    if {f["case"] for f in fields} != {
        "breast_s0",
        "breast_s1",
        "breast_s3",
        "breast_s6",
    } or len(fields) != 4:
        raise ValueError("Expected the four frozen breast subjects")
    threshold_lock = load_manifest(args.thresholds, args.thresholds_sha256)
    threshold = threshold_lock["thresholds"]["beetle_total_epithelium"]
    if threshold_lock["posterior_rule"] != ">=" or not 0 <= threshold <= 1:
        raise ValueError("Invalid frozen epithelial cutoff")
    model = BeetleROI(args.preflight, args.threads)
    margin = (SIDE - CORE) // 2
    box = (margin, margin, margin + CORE, margin + CORE)
    all_scores, timing = [], []
    for field in fields:
        with Image.open(verified_path(field, "rgb")) as image:
            if image.mode != "RGB" or image.size != (SIDE, SIDE):
                raise ValueError("The registered context must be a 1344x1344 RGB image")
            rgb = np.asarray(image)
        result = model.predict_center(rgb, spacing_um=SPACING_UM, center_xyxy=box)
        if result.center_xyxy != box or result.probabilities.shape != (
            len(RUNTIME_LABELS),
            CORE,
            CORE,
        ):
            raise ValueError("The model returned the wrong footprint")
        check_probabilities(result.probabilities, channel_axis=0)
        all_scores.append(result.probabilities)
        timing.append(
            {
                "case": field["case"],
                "seconds": result.seconds,
                "windows": result.windows,
            }
        )
    rows = []
    for field, scores in zip(fields, all_scores, strict=True):
        centers, groups = load_centroids(verified_path(field, "cells"))
        rows.extend(evaluate(field["case"], scores, centers, groups, threshold))
    with TemporaryDirectory(prefix=".e74-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write_rows(stage / "groups.csv", rows)
        write_rows(stage / "contrasts.csv", contrasts(rows))
        np.savez_compressed(
            stage / "registered-posteriors.npz",
            cases=[f["case"] for f in fields],
            probabilities=np.stack(all_scores),
        )
        write_json(
            stage / "manifest.json",
            {
                "fields_sha256": args.fields_sha256,
                "protocol_sha256": args.protocol_sha256,
                "thresholds_sha256": args.thresholds_sha256,
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "script_sha256": file_digest(Path(__file__)),
                "elapsed_seconds": perf_counter() - started,
                "threads": args.threads,
                "timing": timing,
                "artifacts": {p.name: file_digest(p) for p in stage.iterdir()},
            },
        )
        stage.rename(args.output)


if __name__ == "__main__":
    main()
