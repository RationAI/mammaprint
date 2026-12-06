"""Pool fixed CM5 cutoff perturbations on archived validation tissue bags."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, digest, file_digest, write_json
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_l4_cm5_count_match import cm5_rows, locked, raw_geometry
from scripts.ml.pool_magnification_masks import Archive, coordinates, load_scores


STRIDE, WIDTH = 112, 2560
AMOUNT = 1 / 255
THRESHOLDS = (0.50 - AMOUNT, 0.50, 0.50 + AMOUNT)
POLICIES = (
    "archived_cm5",
    "same_source_cm5",
    "cutoff_lower",
    "cutoff_nominal",
    "cutoff_upper",
)


def reference(spec: dict, level: int, roster_spec: dict, slides: list[str]):
    receipt = json.loads(locked(spec["reference_pool"]["manifest"]).read_bytes())
    pool_spec = spec["reference_pool"]["pooled"]
    if not (
        receipt["level"] == level
        and receipt["stride_px"] == STRIDE
        and receipt["embedding_width"] == WIDTH
        and receipt["scored_scan_files_sha256"] == spec["scores"]["sha256"]
        and receipt["embedding_inventory"]["tissue/val"] == spec["tissue"]
        and receipt["pooled_sha256"] == pool_spec["sha256"]
        and receipt["coverage"]["val"]["included_slides"] == len(slides)
        and (receipt.get("cm5_fallbacks") or {}).get("val", 0) == 0
    ):
        raise ValueError(f"L{level} reference pool differs from its fixed inputs")
    if receipt.get("reference_roster") not in (None, roster_spec):
        raise ValueError(f"L{level} prior pool has a different roster lock")
    with np.load(locked(pool_spec), allow_pickle=False) as archive:
        slide_ids = archive["slide_ids"].astype(str)
        splits = archive["splits"].astype(str)
        policies = archive["policy_ids"].astype(str).tolist()
        if (
            len(set(slide_ids)) != len(slide_ids)
            or set(slide_ids[splits == "val"]) != set(slides)
            or any(policies.count(name) != 1 for name in ("tissue", "cm5"))
        ):
            raise ValueError(f"Invalid archived L{level} validation rows")
        lookup = {slide: i for i, slide in enumerate(slide_ids)}
        indices = [lookup[slide] for slide in slides]
        arms = np.array([policies.index(name) for name in ("tissue", "cm5")])[:, None]
        means = archive["features"][arms, indices]
        counts = archive["counts"][arms, indices]
    if (
        means.shape != (2, len(slides), WIDTH)
        or means.dtype != np.float32
        or not np.isfinite(means).all()
        or counts.shape != (2, len(slides))
        or counts.dtype.kind not in "iu"
        or (counts <= 0).any()
        or (counts[1] > counts[0]).any()
    ):
        raise ValueError(f"Invalid archived L{level} means or tile counts")
    return means, counts


def summarize(vectors, scores, canonical_indices, archived_mean):
    thresholds = [scores > cutoff for cutoff in THRESHOLDS]
    canonical = np.zeros(len(scores), dtype=bool)
    canonical[canonical_indices] = True
    nominal = thresholds[1]
    means = [archived_mean]
    for selected in (canonical, *thresholds):
        if selected.any():
            mean = vectors[selected].mean(axis=0, dtype=np.float64).astype(np.float32)
        else:
            mean = np.full(vectors.shape[1], np.nan, dtype=np.float32)
        means.append(mean)
    counts = [
        len(canonical_indices),
        *(mask.sum() for mask in (canonical, *thresholds)),
    ]
    return (
        np.stack(means),
        np.asarray(counts, dtype=np.int64),
        int(np.count_nonzero(canonical & ~nominal)),
        int(np.count_nonzero(nominal & ~canonical)),
    )


def pool_level(spec, level, roster_spec, slides, scratch, workers):
    old_means, old_counts = reference(spec, level, roster_spec, slides)
    tissue = Archive.open(spec["tissue"]["artifact_uri"])
    if (
        len(tissue.files) != spec["tissue"]["files"]
        or digest(tissue.files) != spec["tissue"]["inventory_sha256"]
        or not set(slides) <= tissue.files.keys()
    ):
        raise ValueError(f"L{level} tissue inventory differs from the fixed archive")
    _, canonical, _ = raw_geometry(spec["cm5_geometry"], slides, scratch, level=level)
    score_table = load_scores(spec["scores"], set(slides), level, STRIDE, scratch)

    def pool_one(item):
        i, slide = item
        try:
            table = tissue.table(slide, scratch, ["x", "y", "embedding"])
            xy = coordinates(table, STRIDE, f"L{level} validation bag {i + 1}")
            aligned, problem = score_table.align(slide, xy)
            score_rows = score_table.index.get(score_table.ids.get(slide), ())
            if (
                problem is not None
                or len(score_rows) != len(xy)
                or aligned is None
                or not np.isfinite(aligned).all()
                or ((aligned < -1e-8) | (aligned > 1 + 1e-8)).any()
            ):
                raise ValueError("Mask scan must cover the exact tissue grid")
            cm5 = cm5_rows(xy, canonical[slide])
            if (len(xy), len(cm5)) != tuple(old_counts[:, i]):
                raise ValueError("Tile counts differ from the original pool")
            vectors = _matrix(table["embedding"].combine_chunks(), WIDTH)
            tissue_mean = vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
            if not np.allclose(tissue_mean, old_means[0, i], atol=1e-7, rtol=0):
                raise ValueError("Tissue mean differs from the original pool")
            tissue_count = len(xy)
            means, counts, lost, added = summarize(
                vectors, aligned[:, 1], cm5, old_means[1, i]
            )
            return means, counts, lost, added, tissue_count
        except (ValueError, KeyError) as exc:
            raise ValueError(f"L{level} validation bag {i + 1}: {exc}") from None

    with (
        threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(max_workers=workers) as executor,
    ):
        means, counts, lost, added, tissue_counts = zip(
            *executor.map(pool_one, enumerate(slides)), strict=True
        )
    counts = np.stack(counts)
    lost, added = np.asarray(lost), np.asarray(added)
    changes = {
        "slides": len(slides),
        "tissue_tiles": int(sum(tissue_counts)),
        "nominal_exact_slides": int(np.count_nonzero((lost == 0) & (added == 0))),
        "nominal_missing_cm5_tiles": int(lost.sum()),
        "nominal_additional_tiles": int(added.sum()),
        "lower_added_tiles": int((counts[:, 2] - counts[:, 3]).sum()),
        "upper_removed_tiles": int((counts[:, 3] - counts[:, 4]).sum()),
        "empty_lower_slides": int(np.count_nonzero(counts[:, 2] == 0)),
        "empty_nominal_slides": int(np.count_nonzero(counts[:, 3] == 0)),
        "empty_upper_slides": int(np.count_nonzero(counts[:, 4] == 0)),
    }
    return np.stack(means), counts, lost, added, np.asarray(tissue_counts), changes


def run(config_path: Path, scratch: Path, workers: int):
    config = json.loads(config_path.read_bytes())
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("The archived validation comparison requires a frozen roster")
    slides = sorted(slide for slide, row in roster.items() if row["split"] == "val")
    if len(slides) != config["validation_slides"]:
        raise ValueError("The archived validation roster coverage changed")
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cm5-sensitivity-", dir=output.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir(mode=0o700)
        reports = {}
        for label, spec in sorted(config["levels"].items()):
            level = int(label)
            means, counts, lost, added, tissue_counts, summary = pool_level(
                spec, level, config["reference_roster"], slides, scratch, workers
            )
            path = result / f"l{level}.npz"
            np.savez_compressed(
                path,
                slide_ids=slides,
                policies=POLICIES,
                means=means,
                counts=counts,
                nominal_lost=lost,
                nominal_added=added,
                tissue_counts=tissue_counts,
            )
            reports[label] = summary | {
                "artifact": path.name,
                "sha256": file_digest(path),
            }
            print(json.dumps({"level": level, **summary}, sort_keys=True), flush=True)
        write_json(
            result / "manifest.json",
            {
                "config_sha256": file_digest(config_path),
                "roster_sha256": config["reference_roster"]["sha256"],
                "thresholds": THRESHOLDS,
                "policies": POLICIES,
                "level_reports": reports,
            },
        )
        result.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.config, args.scratch, args.workers)


if __name__ == "__main__":
    main()
