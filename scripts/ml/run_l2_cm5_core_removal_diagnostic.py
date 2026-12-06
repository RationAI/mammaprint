"""Bound the signed effect of removing tiles inside selected frozen L2 CM5 bags."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.fit_magnification_mask_screen import write_rows
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_l1_or_validation import Cohort, archived_baselines
from scripts.ml.run_l2_cm5_epithelial_support import load_frozen_head
from scripts.ml.run_l2_cm5_outside_core_diagnostic import (
    BASELINE,
    BASELINE_TOL,
    SEEDS,
    STRIDE,
    load_mapping,
    load_protected_predictions,
    read_bag,
    select_cohort,
    split_archive,
    verify_selection,
)


BUDGETS = (0.05, 0.10, 0.25)
WINDOWS = (4, 8, 16, 32, 64)


def window_sums(values: np.ndarray, size: int) -> np.ndarray:
    """Sum every grid-aligned square that can touch the occupied bounding box."""
    padded = np.pad(values, size - 1)
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (
        integral[size:, size:]
        - integral[size:, :-size]
        - integral[:-size, size:]
        + integral[:-size, :-size]
    )


def best_compact(xy, effect, budgets):
    lo = xy.min(axis=0)
    grid = (xy - lo) // STRIDE
    shape = tuple(grid.max(axis=0) + 1)
    if np.prod(shape) > 5_000_000:
        raise ValueError("Core tile bounding box exceeds diagnostic grid capacity")
    values = np.zeros(shape)
    occupancy = np.zeros(shape, dtype=np.int64)
    values[tuple(grid.T)] = effect
    occupancy[tuple(grid.T)] = 1
    best = [(0.0, 0, None) for _ in budgets]
    for size in WINDOWS:
        total = window_sums(values, size)
        count = window_sums(occupancy, size)
        for i, budget in enumerate(budgets):
            allowed = (count > 0) & (count <= budget)
            gains = np.divide(
                total,
                len(xy) - count,
                where=allowed,
                out=np.full(total.shape, -np.inf),
            )
            origin = np.unravel_index(gains.argmax(), gains.shape)
            gain = float(gains[origin])
            if gain > best[i][0]:
                start = lo + (np.array(origin) - size + 1) * STRIDE
                best[i] = (gain, int(count[origin]), (*map(int, start), size))
    return best


def audit_bag(row, bag):
    intact = float(bag.scores.mean())
    parity = abs(bag.rounded_mean_score - row["archived_prediction"])
    if parity > BASELINE_TOL or (intact >= 0) != (row["archived_prediction"] >= 0):
        raise ValueError("Frozen archived score parity failed on a selected bag")
    desired = 1 if row["target"] >= 0 else -1
    n = len(bag.scores)
    effect = desired * (intact - bag.scores)
    ordered = np.lexsort((bag.xy[:, 1], bag.xy[:, 0], -effect))
    cumulative = np.cumsum(effect[ordered])
    limits = [min(n - 1, int(np.ceil(fraction * n))) for fraction in BUDGETS]
    compact = best_compact(bag.xy, effect, limits)
    canonical = np.lexsort((bag.xy[:, 1], bag.xy[:, 0]))
    random_orders = []
    for seed in SEEDS:
        data = hashlib.sha256(f"core:{seed}:{row['slide_id']}".encode()).digest()[:16]
        rng = np.random.default_rng(int.from_bytes(data, "big"))
        random_orders.append(rng.permutation(canonical))
    rows = []
    for fraction, limit, (compact_gain, compact_n, window) in zip(
        BUDGETS, limits, compact, strict=True
    ):
        gains = np.r_[0.0, cumulative[:limit] / (n - np.arange(1, limit + 1))]
        k = int(gains.argmax())
        arms = [
            ("scattered", float(gains[k]), k, None),
            ("compact", compact_gain, compact_n, window),
        ]
        arms.extend(
            (f"random_{seed}", float(effect[indices[:k]].sum() / (n - k)), k, None)
            for seed, indices in zip(SEEDS, random_orders, strict=True)
        )
        for name, gain, removed, box in arms:
            score = intact + desired * gain
            old_right = (intact >= 0) == (desired == 1)
            new_right = (score >= 0) == (desired == 1)
            rows.append(
                {
                    "pair": row["pair"],
                    "role": row["role"],
                    "reference_sign": "A" if desired == 1 else "B",
                    "arm": f"{name}_{round(fraction * 100):02d}pct",
                    "reference_magnitude_band": "0.30_to_below_0.50"
                    if abs(row["target"]) < 0.50
                    else "at_least_0.50",
                    "requested_tiles": limit,
                    "removed_tiles": removed,
                    "true_margin_delta": gain,
                    "raw_index_delta": desired * gain,
                    "exact_start_score": intact,
                    "exact_removed_score": score,
                    "corrected": int(new_right and not old_right),
                    "introduced": int(old_right and not new_right),
                    "slide_id": row["slide_id"],
                    "target": row["target"],
                    "bag_sha256": bag.sha256,
                    "baseline_parity_error": parity,
                    "window_x": None if box is None else box[0],
                    "window_y": None if box is None else box[1],
                    "window_stride_units": None if box is None else box[2],
                }
            )
    return rows


def audit_member(archive, scratch, weight, intercept, row):
    bag = read_bag(archive, row["slide_id"], scratch, weight, intercept)
    if bag is None:
        raise ValueError("Selected CM5 bag is absent or empty")
    return audit_bag(row, bag)


def summarize_removals(rows):
    frame = pd.DataFrame(rows)
    summary = []
    for role, cases in frame.groupby("role"):
        sections = [("all", cases), *cases.groupby("reference_sign")]
        for label, section in sections:
            for arm, band in section.groupby("arm"):
                summary.append(
                    {
                        "role": role,
                        "reference_sign": label,
                        "arm": arm,
                        "slides": len(band),
                        "median_removed_tiles": float(band.removed_tiles.median()),
                        "median_signed_index_delta": float(
                            band.true_margin_delta.median()
                        ),
                        "min_signed_index_delta": float(band.true_margin_delta.min()),
                        "max_signed_index_delta": float(band.true_margin_delta.max()),
                        "corrected": int(band.corrected.sum()),
                        "introduced": int(band.introduced.sum()),
                    }
                )
    return summary


def run(config_path: Path, scratch: Path, workers: int):
    started = perf_counter()
    config = json.loads(config_path.read_bytes())
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("At least one CPU worker is required")
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("A pinned development roster is required")
    mapping_path = Path(config["mapping_path"])
    if file_digest(mapping_path) != config["mapping_sha256"]:
        raise ValueError("Canonical validation mapping checksum mismatch")
    mapping = load_mapping(mapping_path)
    slides = tuple(sorted(slide for slide in roster if roster[slide]["split"] == "val"))
    targets = np.array([float(mapping[slide]["mammaprint_index"]) for slide in slides])
    records = np.array([mapping[slide]["record_num"] for slide in slides])
    cohort = Cohort(slides, records, targets)
    archived = archived_baselines(config["cm5"], cohort)[BASELINE]
    selection = config["selection"]
    paired = select_cohort(
        load_protected_predictions(selection["sources"], mapping, roster)
    )
    members = verify_selection(paired, selection["sha256"], cohort, archived, mapping)
    weight, intercept = load_frozen_head(
        config["frozen_head"], config["embedding_width"]
    )
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    archive = split_archive(config["l2_cm5"])
    audit = partial(audit_member, archive, scratch, weight, intercept)
    rows = []
    with (
        threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(workers) as pool,
    ):
        for i, result in enumerate(pool.map(audit, members), start=1):
            rows.extend(result)
            print(f"Audited {i}/{len(members)} selected L2 validation bags", flush=True)

    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".l2-cm5-core-removal-", dir=output.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir(mode=0o700)
        write_rows(result / "summary.csv", summarize_removals(rows))
        write_rows(result / "slide_removals.private.csv", rows)
        manifest = {
            "scope": "selected_retrospective_validation_mask_opportunity",
            "config_sha256": file_digest(config_path),
            "selection_sha256": selection["sha256"],
            "slides_processed": len(members),
            "removal_max_fractions": BUDGETS,
            "window_sizes_grid_steps": WINDOWS,
            "tile_stride_l2_px": STRIDE,
            "random_seeds": SEEDS,
            "maximum_baseline_parity_error": max(
                row["baseline_parity_error"] for row in rows
            ),
            "elapsed_seconds": perf_counter() - started,
            "artifacts": {p.name: file_digest(p) for p in sorted(result.iterdir())},
        }
        (result / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    run(args.config, args.scratch, args.workers)


if __name__ == "__main__":
    main()
