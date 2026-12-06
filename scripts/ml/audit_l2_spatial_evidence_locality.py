"""Audit the six archived E81 bags under exact footprint-matched spatial controls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage

from preprocessing.slide_statistics import file_digest, write_json


BAGS_SHA = "9010e30db39313ab5ef0c12c3922cea4e0812bd67294b9e11fc14c176e053681"
REGISTRATION_SHA = "422859dca997950b866c2a62a46c5fcca082f3d7c61ced6dc934c2d1ff7a06bc"
STRIDE = 112
TILE_EXTENT = 224
FIELD_UM = 672
DRAW_SEED = 0xE9300001
DRAWS = 999
COARSE = 32
MAX_SIDE = 128
BUDGET_PCTS = (1, 2, 5, 10, 20)


def verified_bytes(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Pinned input changed: {path.name}")
    return raw


def integral(grid, pad):
    padded = np.pad(grid, pad)
    return np.pad(padded.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))


def box_sums(sat, shape, box, pad):
    height, width = box
    y = slice(pad - height + 1, pad + shape[0])
    x = slice(pad - width + 1, pad + shape[1])
    y2 = slice(y.start + height, y.stop + height)
    x2 = slice(x.start + width, x.stop + width)
    return sat[y2, x2] - sat[y, x2] - sat[y2, x] + sat[y, x]


def positions_and_scores(spec):
    bag_path = Path(spec["bag_path"])
    verified_bytes(bag_path, spec["bag_sha256"])
    with np.load(bag_path, allow_pickle=False) as data:
        xy = data["tile_xy"]
        score = data["centered_evidence"]
        baseline = float(data["baseline_score"])
        sign = int(data["label_sign"])
    if (
        xy.shape != (len(score), 2)
        or not np.issubdtype(xy.dtype, np.integer)
        or not np.isfinite(score).all()
        or abs(float(score.mean())) > 1e-10
        or score.std() == 0
        or not np.isfinite(baseline)
        or sign != 1
        or (baseline < 0) != (spec["role"] == "case")
    ):
        raise ValueError("Invalid E81 archived bag")
    origin = xy.min(axis=0)
    positions = (xy - origin) // STRIDE
    if not np.array_equal(origin + STRIDE * positions, xy) or len(
        np.unique(xy, axis=0)
    ) != len(xy):
        raise ValueError("Unexpected duplicated or off-lattice CM5 coordinates")
    shape = tuple((positions.max(axis=0) + 1)[::-1])
    nodes = np.full(shape, -1, dtype=np.int32)
    x, y = positions.T
    nodes[y, x] = np.arange(len(score), dtype=np.int32)
    grid = np.zeros(shape, dtype=np.float64)
    grid[y, x] = score
    return xy, score, baseline, origin, positions, nodes, grid


def spatial_clustering(score, positions, nodes, rng):
    left = np.r_[nodes[:, :-1].ravel(), nodes[:-1, :].ravel()]
    right = np.r_[nodes[:, 1:].ravel(), nodes[1:, :].ravel()]
    valid = (left >= 0) & (right >= 0)
    left, right = left[valid], right[valid]
    if not len(left):
        raise ValueError("No occupied neighbor edges")
    scale = np.mean(np.square(score))

    def metric(values):
        return float(np.mean(values[left] * values[right]) / scale)

    observed = metric(score)
    block_xy = positions // COARSE
    _, blocks = np.unique(block_xy, axis=0, return_inverse=True)
    groups = [np.flatnonzero(blocks == i) for i in np.unique(blocks)]
    null_whole, null_stratified = np.empty(DRAWS), np.empty(DRAWS)
    shifted = score.copy()
    for i in range(DRAWS):
        null_whole[i] = metric(rng.permutation(score))
        for indices in groups:
            shifted[indices] = rng.permutation(score[indices])
        null_stratified[i] = metric(shifted)
    return {
        "observed": observed,
        "undirected_edges": len(left),
        "strata": len(groups),
        "whole_bag": ranks(null_whole, observed),
        "coarse_stratified": ranks(null_stratified, observed),
    }


def ranks(null, observed):
    result = {"candidates": len(null)}
    if len(null):
        result.update(
            zip(
                ("p05", "q25", "median", "q75", "p95"),
                np.quantile(null, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
                strict=True,
            )
        )
        result["right_tail_fraction"] = float(np.mean(null >= observed - 1e-13))
    return result


def component_signature(occupied):
    labels, count = ndimage.label(occupied)
    return count, int(np.bincount(labels.ravel())[1:].max(initial=0))


def field_geometry(spec, fields, xy, origin):
    path = Path(spec["fields_path"])
    verified_bytes(path, spec["fields_sha256"])
    expected = {field: set() for field in spec["field_ids"]}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["x"]), int(row["y"]))
            coordinates = expected[row["field_id"]]
            if key in coordinates:
                raise ValueError("Duplicated archived window coordinates")
            coordinates.add(key)
    result = []
    for name in sorted(expected):
        field = fields[name]
        mpp = np.array(field["l2_mpp"])
        start = np.array(field["core_origin_um"])
        low = np.ceil((start / mpp - origin) / STRIDE).astype(int)
        high = np.floor(
            ((start + FIELD_UM) / mpp - TILE_EXTENT - origin) / STRIDE
        ).astype(int)
        ref = ((xy >= origin + STRIDE * low) & (xy <= origin + STRIDE * high)).all(
            axis=1
        )
        if set(map(tuple, xy[ref])) != expected[name] or not ref.any():
            raise ValueError(
                "Physical window no longer matches the original E81 tile keys"
            )
        result.append((name, low, high, ref))
    return result


def compare_windows(windows, score, positions, occupied, grid):
    max_span = max(int(max(high - low)) for _, low, high, _ in windows)
    padded = np.pad(occupied, max_span)
    is_reviewed = np.logical_or.reduce([ref for _, _, _, ref in windows])
    if sum(np.count_nonzero(ref) for _, _, _, ref in windows) != np.count_nonzero(
        is_reviewed
    ):
        raise ValueError("The archived inspected windows share eligible tiles")
    reviewed = np.zeros(occupied.shape, dtype=np.int8)
    x, y = positions[is_reviewed].T
    reviewed[y, x] = 1
    occ_sat, score_sat, review_sat = (
        integral(data, max_span) for data in (occupied, grid, reviewed)
    )
    midpoint = np.median(positions, axis=0)
    rows = []
    for name, low, high, ref in windows:
        width, height = (int(v) for v in high - low + 1)
        ys, xs = low[::-1] + max_span
        signature = component_signature(padded[ys : ys + height, xs : xs + width])
        tested = [
            box_sums(sat, occupied.shape, (height, width), max_span)
            for sat in (occ_sat, score_sat, review_sat)
        ]
        counts, sums, contamination = tested
        count = int(np.count_nonzero(ref))
        observed = -score[ref].sum() / (len(score) - count)
        y_all, x_all = np.where((counts == count) & (contamination == 0))
        if counts[low[1] + height - 1, low[0] + width - 1] != count:
            raise ValueError("Integral and exact field count disagree")
        effects = -sums[y_all, x_all] / (len(score) - count)
        y, x = y_all + max_span - height + 1, x_all + max_span - width + 1
        same_components = np.array(
            [
                component_signature(padded[j : j + height, i : i + width]) == signature
                for j, i in zip(y, x, strict=True)
            ],
            dtype=bool,
        )
        centers = np.column_stack((x_all - (width - 1) / 2, y_all - (height - 1) / 2))
        same_quadrant = ((centers >= midpoint) == ((low + high) / 2 >= midpoint)).all(
            axis=1
        )
        rows.append(
            {
                "field": name,
                "covered_tiles": count,
                "admissible_lattice_width_height": [width, height],
                "components": signature[0],
                "largest_component": signature[1],
                "hard_remove_delta": float(observed),
                "mean_centered_evidence": float(score[ref].mean()),
                "same_count_box": ranks(effects, observed),
                "same_count_and_components": ranks(effects[same_components], observed),
                "same_count_components_and_quadrant": ranks(
                    effects[same_components & same_quadrant], observed
                ),
            }
        )
    return rows


def square_and_scattered(score, baseline, occupied, grid):
    n = len(score)
    max_tiles = {pct: n * pct // 100 for pct in BUDGET_PCTS}
    counts = np.arange(1, n)
    unconstrained = -np.cumsum(np.sort(score))[:-1] / (n - counts)
    flips = counts[baseline + unconstrained >= 0.0]
    origin_square = dict.fromkeys(BUDGET_PCTS, (0.0, 0, 0))
    best_flip = None
    occ_sat = integral(occupied, MAX_SIDE - 1)
    score_sat = integral(grid, MAX_SIDE - 1)
    for side in range(1, MAX_SIDE + 1):
        box = (side, side)
        k = box_sums(occ_sat, occupied.shape, box, MAX_SIDE - 1)
        summed = box_sums(score_sat, occupied.shape, box, MAX_SIDE - 1)
        gain = np.divide(
            -summed, n - k, out=np.full(summed.shape, -np.inf), where=(k > 0) & (k < n)
        )
        reached = baseline + gain >= 0.0
        if reached.any():
            target_count = int(k[reached].min())
            if best_flip is None or target_count < best_flip[0]:
                best_flip = (
                    target_count,
                    side,
                    float(gain[reached & (k == target_count)].max()),
                )
        for pct, bound in max_tiles.items():
            allowed = (k <= bound) & (gain > origin_square[pct][0])
            if allowed.any():
                local_max = float(gain[allowed].max())
                local_count = int(k[allowed & (gain == local_max)].min())
                origin_square[pct] = local_max, local_count, side
    return {
        "scattered_min_cross_tiles": int(flips[0]) if len(flips) else None,
        "scattered_min_cross_fraction": float(flips[0] / n) if len(flips) else None,
        "square_min_cross_tiles": best_flip[0] if best_flip else None,
        "square_min_cross_fraction": best_flip[0] / n if best_flip else None,
        "square_min_cross_side_lattice_cells": best_flip[1] if best_flip else None,
        "square_min_cross_delta": best_flip[2] if best_flip else None,
        "budgets": [
            {
                "max_bag_percent": pct,
                "max_tiles": bound,
                "scattered_max_delta": float(unconstrained[:bound].max(initial=0.0)),
                "square_max_delta": origin_square[pct][0],
                "square_removed_tiles": origin_square[pct][1],
                "square_side_lattice_cells": origin_square[pct][2],
            }
            for pct, bound in max_tiles.items()
        ],
    }


def run(args):
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Use an unwritten output file in an existing directory")
    start = perf_counter()
    specs = json.loads(verified_bytes(args.bags, BAGS_SHA))["slides"]
    fields = {
        item["field"]: item
        for item in json.loads(verified_bytes(args.registration, REGISTRATION_SHA))[
            "fields"
        ]
    }
    if (
        len(fields) != 12
        or sorted(spec["role"] for spec in specs) != ["case"] * 3 + ["control"] * 3
    ):
        raise ValueError("Unexpected E81 matched cohort")
    rng = np.random.default_rng(DRAW_SEED)
    results = []
    for spec in sorted(specs, key=lambda row: row["alias"]):
        alias = spec["alias"]
        if len(spec["field_ids"]) != 2 or any(
            fields[f]["alias"] != alias for f in spec["field_ids"]
        ):
            raise ValueError("Field does not map to the reviewed bag")
        xy, score, baseline, origin, positions, nodes, grid = positions_and_scores(spec)
        occupied = nodes >= 0
        windows = field_geometry(spec, fields, xy, origin)
        rows = {
            "alias": alias,
            "role": spec["role"],
            "bag_tiles": len(score),
            "baseline": baseline,
            "clustering": spatial_clustering(score, positions, nodes, rng),
            "windows": compare_windows(windows, score, positions, occupied, grid),
        }
        if spec["role"] == "case":
            rows["whole_bag_oracles"] = square_and_scattered(
                score, baseline, occupied, grid
            )
        results.append(rows)
        print(f"Audited {alias} with {len(score)} archived CM5 tiles.", flush=True)
    write_json(
        args.output,
        {
            "worker_sha256": file_digest(Path(__file__)),
            "bags_manifest_sha256": BAGS_SHA,
            "registration_sha256": REGISTRATION_SHA,
            "split": "archived_val",
            "draws_per_null": DRAWS,
            "draw_seed": DRAW_SEED,
            "coarse_stratum_tile_cells": COARSE,
            "max_square_side_lattice_cells": MAX_SIDE,
            "slides": results,
            "seconds": perf_counter() - start,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("bags", "registration", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    os.umask(0o077)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
