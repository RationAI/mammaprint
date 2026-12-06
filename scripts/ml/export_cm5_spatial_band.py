"""Export only the CM5 cutoff band and verified mandatory means for E58."""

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
from scripts.ml.pool_cm5_cutoff_sensitivity import POLICIES, STRIDE, THRESHOLDS, WIDTH
from scripts.ml.pool_l4_cm5_count_match import locked
from scripts.ml.pool_magnification_masks import Archive, coordinates, load_scores


FIRST_THRESHOLD = len(POLICIES) - len(THRESHOLDS)


def reference(directory: Path, level: int, reports: dict, slides: list[str]):
    report = reports[str(level)]
    name = f"l{level}.npz"
    if report["artifact"] != name or report["nominal_exact_slides"] != len(slides):
        raise ValueError(f"L{level} E57 geometry must match the complete roster")
    with np.load(
        locked({"path": directory / name, "sha256": report["sha256"]}),
        allow_pickle=False,
    ) as data:
        if (
            data["slide_ids"].astype(str).tolist() != slides
            or tuple(data["policies"].tolist()) != POLICIES
        ):
            raise ValueError(f"L{level} pooled reference roster or policy changed")
        counts = data["counts"][:, FIRST_THRESHOLD:]
        means = data["means"][:, FIRST_THRESHOLD:]
        tissue_counts = data["tissue_counts"]
    if (
        means.shape != (len(slides), 3, WIDTH)
        or means.dtype != np.float32
        or not np.isfinite(means).all()
        or counts.shape != means.shape[:2]
        or counts.dtype.kind not in "iu"
        or tissue_counts.shape != (len(slides),)
        or tissue_counts.dtype.kind not in "iu"
        or (counts <= 0).any()
        or (counts[:, 0] > tissue_counts).any()
        or (np.diff(counts, axis=1) > 0).any()
    ):
        raise ValueError(f"Invalid L{level} E57 means or nested policy counts")
    return counts, means, tissue_counts


def read_band(vectors, xy, scores, expected_counts, expected_means):
    lower, nominal, upper = [scores > cutoff for cutoff in THRESHOLDS]
    selections = (lower, nominal, upper)
    counts = [mask.sum() for mask in selections]
    if counts != expected_counts.tolist():
        raise ValueError("Cutoff counts differ from E57")
    means = [vectors[mask].mean(axis=0, dtype=np.float64) for mask in selections]
    if not np.array_equal(np.asarray(means, dtype=np.float32), expected_means):
        raise ValueError("Cutoff means differ from E57")
    optional = lower & ~upper
    return means[-1], vectors[optional], xy[optional], scores[optional]


def export_level(spec, level, slides, e57_dir, reports, scratch, workers):
    counts, means, tissue_counts = reference(e57_dir, level, reports, slides)
    archive = Archive.open(spec["tissue"]["artifact_uri"])
    if (
        len(archive.files) != spec["tissue"]["files"]
        or digest(archive.files) != spec["tissue"]["inventory_sha256"]
        or not set(slides) <= archive.files.keys()
    ):
        raise ValueError(f"L{level} tissue input archive changed")
    score_table = load_scores(spec["scores"], set(slides), level, STRIDE, scratch)
    sizes = counts[:, 0] - counts[:, -1]
    offsets = np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))
    empty = (
        np.empty((0, WIDTH), dtype=np.float32),
        np.empty((0, 2), dtype=np.int64),
        np.empty(0, dtype=np.float64),
    )

    def one(item):
        i, slide = item
        try:
            if not sizes[i]:
                # The only eligible bag is the already verified E57 core bag.
                return means[i, -1].astype(np.float64), *empty
            table = archive.table(slide, scratch, ["x", "y", "embedding"])
            xy = coordinates(table, STRIDE, f"L{level} validation bag {i + 1}")
            aligned, problem = score_table.align(slide, xy)
            if (
                problem is not None
                or aligned is None
                or len(score_table.index.get(score_table.ids.get(slide), ())) != len(xy)
                or len(xy) != tissue_counts[i]
                or not np.isfinite(aligned).all()
                or ((aligned < -1e-8) | (aligned > 1 + 1e-8)).any()
            ):
                raise ValueError(
                    "Score scan and archive must share the exact tissue grid"
                )
            vectors = _matrix(table["embedding"].combine_chunks(), WIDTH)
            return read_band(vectors, xy, aligned[:, 1], counts[i], means[i])
        except (ValueError, KeyError) as exc:
            raise ValueError(f"L{level} validation bag {i + 1}: {exc}") from None

    with (
        threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(max_workers=workers) as executor,
    ):
        core, embeddings, xy, scores = zip(
            *executor.map(one, enumerate(slides)), strict=True
        )
    return {
        "slide_ids": np.asarray(slides),
        "core_means": np.stack(core),
        "core_counts": counts[:, -1],
        "band_offsets": offsets,
        "band_embeddings": np.concatenate(embeddings),
        "band_xy": np.concatenate(xy),
        "band_scores": np.concatenate(scores),
    }


def run(config_path: Path, scratch: Path, workers: int):
    config = json.loads(config_path.read_bytes())
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("The archived validation comparison requires a frozen roster")
    slides = sorted(slide for slide, row in roster.items() if row["split"] == "val")
    if len(slides) != config["validation_slides"]:
        raise ValueError("The archived validation roster coverage changed")
    e57 = locked(config["e57_manifest"])
    e57_meta = json.loads(e57.read_bytes())
    if (
        e57_meta["roster_sha256"] != config["reference_roster"]["sha256"]
        or tuple(e57_meta["thresholds"]) != THRESHOLDS
        or tuple(e57_meta["policies"]) != POLICIES
    ):
        raise ValueError("E57 does not describe the frozen cutoff comparison")
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cm5-spatial-band-", dir=output.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir(mode=0o700)
        reports = {}
        for label, spec in sorted(config["levels"].items()):
            level = int(label)
            arrays = export_level(
                spec,
                level,
                slides,
                e57.parent,
                e57_meta["level_reports"],
                scratch,
                workers,
            )
            artifact = result / f"l{level}.npz"
            np.savez_compressed(artifact, **arrays)
            summary = {
                "slides": len(slides),
                "slides_with_band": int(
                    np.count_nonzero(np.diff(arrays["band_offsets"]))
                ),
                "band_tiles": len(arrays["band_scores"]),
                "core_tiles": int(arrays["core_counts"].sum()),
            }
            print(json.dumps({"level": level, **summary}, sort_keys=True), flush=True)
            reports[label] = summary | {
                "artifact": artifact.name,
                "sha256": file_digest(artifact),
            }
        write_json(
            result / "manifest.json",
            {
                "config_sha256": file_digest(config_path),
                "roster_sha256": config["reference_roster"]["sha256"],
                "thresholds": THRESHOLDS,
                "e57_pool_manifest_sha256": config["e57_manifest"]["sha256"],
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
