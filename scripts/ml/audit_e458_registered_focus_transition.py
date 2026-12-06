"""Find registered local texture lines before comparing frozen E456 case roles."""

import argparse
import json
import math
import os
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import ndimage

from scripts.ml import acquire_e420_project_native_he as images
from scripts.ml import close_e430_blinded_cm5_tile_review as seal
from scripts.ml import prepare_e453_blinded_negative_review as sources
from scripts.ml.audit_e129_bifocal_local_focus import gradient_energy
from scripts.ml.run_e115_public_focus_stress import luma


ROOT = Path(__file__).resolve().parents[2] / "outputs/mask-error-driven-loop-20261205"
LOCK_SHA = "5a100a6175fc7beb93abae9516fb1d78704610025f5646d3c25514401f2db33c"
E456_SHA = "cda6105b36d0161988663b2165c28956390d3295ceebb1a1202f8ff96e44df96"
L0, DOWN, SIDE = "native_L0", 4, 224
ARMS = (L0, "native_averaged_to_L2", "original_archived_L2")
AXES, ROLES = ("x", "y"), ("target", "comparator")
require = seal.require


def load_lock():
    value = json.loads(
        seal.pinned(
            ROOT / "e458-registered-focus-transition-lock.json", LOCK_SHA, private=False
        )
    )
    return value, value["geometry"], value["controls"]


def pool(array):
    h, w = array.shape[:2]
    require(h % DOWN == 0 and w % DOWN == 0, "Exact 4x4 projection must be integral")
    return array.reshape(h // DOWN, DOWN, w // DOWN, DOWN, *array.shape[2:]).mean(
        axis=(1, 3)
    )


def image_channels(rgb, pitch, c, *, native=False):
    gray = luma(rgb)
    energy = gradient_energy(gray, (pitch, pitch))
    tissue = (rgb.min(axis=-1) < c["tissue_min_channel_exclusive"]) & (
        np.ptp(rgb, axis=-1) >= c["tissue_min_channel_range_inclusive"]
    )
    support = ndimage.binary_erosion(tissue, structure=np.ones((3, 3), dtype=bool))
    if native:
        fractions = pool(support)
        energy = np.divide(
            pool(energy * support),
            fractions,
            out=np.zeros_like(fractions),
            where=fractions > 0,
        )
        return (
            energy,
            pool(gray),
            pool(tissue),
            fractions >= c["native_l0_eroded_tissue_fraction_per_l2_cell_minimum"],
        )
    return energy, gray, tissue, support


def arrays(native, archived, g, c):
    pitch = g["source_native_pitch_um"]
    channels = (
        image_channels(native, pitch, c, native=True),
        image_channels(pool(native), DOWN * pitch, c),
        image_channels(archived, DOWN * pitch, c),
    )
    # One extra registered coarse cell on each side supplies all derivatives.
    clipped = {
        arm: tuple(a[1:-1, 1:-1] for a in values)
        for arm, values in zip(ARMS, channels, strict=True)
    }
    require(
        all(a.shape == (SIDE, SIDE) for values in clipped.values() for a in values),
        "All three score layers must represent the original 224-cell footprint",
    )
    common = np.logical_and.reduce([values[3] for values in clipped.values()])
    return clipped, common


def strips(array, axis, indices, band, gap, blocks):
    values = array.T if axis == "x" else array
    rows = values.reshape((SIDE, blocks, SIDE // blocks)).sum(axis=-1)
    prefix = np.vstack([np.zeros((1, blocks)), np.cumsum(rows, axis=0)])
    return (
        prefix[indices - gap] - prefix[indices - gap - band],
        prefix[indices + gap + band] - prefix[indices + gap],
    )


def divide(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)


def candidates(arm, common, axis, g, c):
    energy, gray, tissue, _ = arm
    band, gap, blocks = (
        g[key]
        for key in (
            "band_width_l2_px",
            "excluded_gap_each_side_l2_px",
            "tangential_blocks",
        )
    )
    coords = np.arange(band + gap, SIDE - band - gap + 1)
    common_l, common_h = strips(common, axis, coords, band, gap, blocks)
    occupancy_l, occupancy_h = (
        v / (band * SIDE / blocks)
        for v in strips(tissue, axis, coords, band, gap, blocks)
    )
    luma_l, luma_h = (
        divide(v, den)
        for v, den in zip(
            strips(gray * common, axis, coords, band, gap, blocks),
            (common_l, common_h),
            strict=True,
        )
    )
    energy_l, energy_h = (
        divide(v, den)
        for v, den in zip(
            strips(energy * common, axis, coords, band, gap, blocks),
            (common_l, common_h),
            strict=True,
        )
    )
    footprint = band * SIDE / blocks
    occupancy_delta, luma_delta = abs(occupancy_h - occupancy_l), abs(luma_h - luma_l)
    good = (
        (
            np.minimum(common_l, common_h)
            >= footprint * c["minimum_common_tissue_per_side"]
        )
        & (occupancy_delta <= c["maximum_occupancy_difference"])
        & (luma_delta <= c["maximum_luma_difference"])
        & (
            np.maximum(energy_l, energy_h)
            >= c["minimum_energy_at_least_one_side_um_inverse_squared"]
        )
    )
    clip = c["log_ratio_energy_floor"]
    ratios = np.log2(np.maximum(energy_h, clip) / np.maximum(energy_l, clip))
    out = []
    for i, index in enumerate(coords):
        mask = good[i]
        used = int(mask.sum())
        if used < g["minimum_eligible_blocks"]:
            continue
        logs = ratios[i, mask]
        median = float(np.median(logs))
        agreement = (
            float(np.mean(np.sign(logs) == np.sign(median))) if median != 0 else 0.0
        )
        out.append(
            {
                "line_l2_px": int(index),
                "eligible_blocks": used,
                "median_log2_energy_change": median,
                "directional_agreement": agreement,
                "block_log2_energy_changes": [float(x) for x in logs],
                "minimum_common_tissue_fraction": float(
                    min(common_l[i, mask].min(), common_h[i, mask].min()) / footprint
                ),
                "maximum_block_luma_difference": float(luma_delta[i, mask].max()),
                "maximum_block_occupancy_difference": float(
                    occupancy_delta[i, mask].max()
                ),
                "qualifies": abs(median)
                >= c["minimum_absolute_median_log2_energy_change"]
                and agreement >= c["minimum_direction_agreement"],
            }
        )
    return out, len(coords), int(np.max(good.sum(axis=1)))


def rank(row):
    return -abs(row["median_log2_energy_change"]), row["line_l2_px"]


def scan(native, archived, g, c):
    channels, common = arrays(native, archived, g, c)
    axes = {}
    for axis in AXES:
        by_arm = {arm: candidates(channels[arm], common, axis, g, c) for arm in ARMS}
        qualified = {
            arm: [r for r in rows if r["qualifies"]]
            for arm, (rows, _, _) in by_arm.items()
        }
        strongest = min(qualified[L0], key=rank, default=None)
        matches = {}
        for arm in ARMS[1:]:
            matches[arm] = None
            if strongest is not None:
                location = strongest["line_l2_px"]
                options = [
                    r
                    for r in qualified[arm]
                    if abs(r["line_l2_px"] - location)
                    <= g["cross_scale_match_radius_l2_px"]
                    and r["median_log2_energy_change"]
                    * strongest["median_log2_energy_change"]
                    > 0
                ]
                matches[arm] = min(
                    options,
                    key=lambda row: (abs(row["line_l2_px"] - location), *rank(row)),
                    default=None,
                )
        axes[axis] = {
            "tested_coordinates": by_arm[L0][1],
            "native_winner": strongest,
            "arm_support": {
                arm: {
                    "evaluable_coordinates": len(rows),
                    "qualified_coordinates": len(qualified[arm]),
                    "maximum_eligible_blocks": max_blocks,
                    "strongest_evaluable": min(rows, key=rank, default=None),
                }
                for arm, (rows, _, max_blocks) in by_arm.items()
            },
            "same_sign_scale_matches": matches,
        }
    return {"common_tissue_fraction": float(common.mean()), "axes": axes}


def union_length(intervals):
    width = 0
    right = -math.inf
    for start, end in sorted(intervals):
        width += max(0, end - max(start, right))
        right = max(right, end)
    return width


def seam_evidence(boxes, footprint, axis, local_cell, g):
    normal = AXES.index(axis)
    tangent = 1 - normal
    point = footprint[normal] + DOWN * local_cell
    all_intervals, parallel, distances = [], [], []
    for a, b in combinations(boxes, 2):
        low = [max(a[i], b[i]) for i in (0, 1)]
        high = [min(a[i], b[i]) for i in (2, 3)]
        if any(hi <= lo for lo, hi in zip(low, high, strict=True)):
            continue
        x1 = max(low[tangent], footprint[tangent])
        x2 = min(high[tangent], footprint[tangent + 2])
        if x1 >= x2:
            continue
        narrow = high[normal] - low[normal]
        long = high[tangent] - low[tangent]
        is_parallel = (
            narrow <= g["parallel_request_overlap_max_normal_width_native_px"]
            and narrow < long
        )
        if is_parallel:
            distances.append(max(0, low[normal] - point, point - high[normal]))
        if low[normal] <= point < high[normal]:
            all_intervals.append((x1, x2))
            if is_parallel:
                parallel.append((x1, x2))
    total = footprint[tangent + 2] - footprint[tangent]
    return {
        "line_native_tangent_length_px": total,
        "any_overlap_tangent_length_px": union_length(all_intervals),
        "parallel_overlap_tangent_length_px": union_length(parallel),
        "nearest_parallel_overlap_normal_distance_native_px": min(
            distances, default=None
        ),
    }


def exact_crop(array, box, frame, halo):
    x0, y0, x1, y1 = [value - frame[i % 2] for i, value in enumerate(box)]
    require(
        halo <= x0 < x1 <= array.shape[1] - halo
        and halo <= y0 < y1 <= array.shape[0] - halo,
        "Exact held footprint cannot be substituted or scored without its complete halo",
    )
    return array[y0 - halo : y1 + halo, x0 - halo : x1 + halo]


def run_members(scope, restoration, inputs, g, c):
    rows, times = [], {}
    for pair, row in zip(
        scope["pairs_owner_only"], restoration["pairs_owner_only"], strict=True
    ):
        source = pair["source"]
        archived_box = source["historical_l2_xyxy"]
        record = source["files"]["crop"]
        payload = images.read_private(
            Path(record["owner_only_path"]), record["sha256"], limit=record["bytes"]
        )
        require(
            len(payload) == record["bytes"], "Verified historical L2 PNG length differs"
        )
        rgb_l2 = images.decode_png(
            payload,
            (archived_box[2] - archived_box[0], archived_box[3] - archived_box[1]),
        )
        require(
            row["anchor_calibration"]["native_phase_xy"] == [0, 0],
            "Expected exact archived native phase",
        )
        for member in row["members"]:
            start = time.perf_counter()
            frame, footprint = member["native_xyxy"], member["central_native_xyxy"]
            require(
                all(value % DOWN == 0 for value in footprint)
                and member["native_phase_xy"] == [0, 0],
                "Restored or archived sampling geometry differs",
            )
            path = inputs / member["rgb_filename"]
            require(
                images.read_private(path, digest_only=True) == member["rgb_sha256"],
                "Verified E448 RGB checksum changed",
            )
            pixels = np.load(path, allow_pickle=False, mmap_mode="r")
            require(
                pixels.shape == (1846, 1846, 3)
                and pixels.dtype == np.uint8
                and pixels.flags.c_contiguous,
                "Registered native stored RGB changed",
            )
            low = [value // DOWN for value in footprint]
            result = scan(
                exact_crop(pixels, footprint, frame, DOWN),
                exact_crop(rgb_l2, low, archived_box, 1),
                g,
                c,
            )
            for axis, directions in result["axes"].items():
                winner = directions["native_winner"]
                if winner is not None:
                    directions["request_overlap"] = seam_evidence(
                        [p["native_xyxy"] for p in pair["chunks"]],
                        footprint,
                        axis,
                        winner["line_l2_px"],
                        g,
                    )
            rows.append({"native_member": member["id"], **result})
            times[member["id"]] = time.perf_counter() - start
    require(
        len(rows) == len({row["native_member"] for row in rows}) == 10,
        "Expected all ten original footprints",
    )
    return rows, times


def synthetic(g, c):
    size = (SIDE + 2) * DOWN
    yy, xx = np.mgrid[:size, :size]
    gray = (
        7 * np.sin(2 * np.pi * xx / 12)
        + 7 * np.cos(2 * np.pi * yy / 16)
        + 4 * np.sin(2 * np.pi * (xx + yy) / 9)
    )
    base = gray[..., None] + np.array([166, 117, 153])
    limit = size // 2
    edges = {
        kind: base.copy() for kind in ("true_blur", "intensity_only", "tissue_edge")
    }
    edges["true_blur"][limit:] = ndimage.gaussian_filter(base, (4, 4, 0))[limit:]
    edges["intensity_only"][limit:] += 25
    edges["tissue_edge"][limit:] = 245
    verification = {}
    for kind, rgb in edges.items():
        candidate = scan(rgb, pool(rgb), g, c)["axes"]["y"]
        winner = candidate["native_winner"]
        if kind == "true_blur":
            require(
                winner is not None
                and abs(winner["line_l2_px"] - SIDE // 2) <= 8
                and winner["median_log2_energy_change"] < 0
                and all(candidate["same_sign_scale_matches"].values()),
                "Expected a calibrated in-tissue blur transition on all layers",
            )
        else:
            require(
                winner is None,
                "A pure brightness or tissue edge passed the blur comparison",
            )
        verification[kind] = candidate
    check = seam_evidence(
        [[0, 0, 200, 125], [0, 75, 200, 200]], [0, 0, 200, 200], "y", 25, g
    )
    require(
        check["parallel_overlap_tangent_length_px"] == 200
        and check["nearest_parallel_overlap_normal_distance_native_px"] == 0,
        "Synthetic overlap geometry differs",
    )
    return verification


def local_inputs(scope_path, source_root):
    lock, g, c = load_lock()
    sources.verify_inputs(
        scope_path,
        source_root,
        lock["scope_sha256"],
        lock["restoration_receipt_sha256"],
    )
    scope = sources.load_json(scope_path, lock["scope_sha256"])
    restoration = sources.load_json(
        source_root / "restoration.private.json", lock["restoration_receipt_sha256"]
    )
    return scope, restoration, g, c


def compare_members(scope, measurements, g):
    by_id = {row["native_member"]: row for row in measurements}
    groups = []
    for case in scope["pairs_owner_only"]:
        pairs = []
        for axis in AXES:
            n = AXES.index(axis)
            results = [by_id[case["members"][r]["id"]]["axes"][axis] for r in ROLES]
            positions = [case["members"][r]["central_native_xyxy"][n] for r in ROLES]
            calls = [r["native_winner"] for r in results]
            archive = [r["same_sign_scale_matches"][ARMS[2]] for r in results]
            gaps = {}
            for name, values in (("native", calls), ("archived", archive)):
                gaps[name] = None
                if all(value is not None for value in values):
                    points = [
                        origin + DOWN * value["line_l2_px"]
                        for origin, value in zip(positions, values, strict=True)
                    ]
                    gaps[name] = abs(points[0] - points[1])
            same_direction = (
                all(calls)
                and calls[0]["median_log2_energy_change"]
                * calls[1]["median_log2_energy_change"]
                > 0
            )
            shared = bool(
                same_direction
                and gaps["native"] <= g["shared_original_line_radius_native_px"]
            )
            archived = bool(
                shared
                and gaps["archived"] is not None
                and gaps["archived"] <= g["shared_original_line_radius_native_px"]
                and all(all(r["same_sign_scale_matches"].values()) for r in results)
            )
            pairs.append(
                {
                    "axis": axis,
                    "native_separation_px": gaps["native"],
                    "archived_separation_native_px": gaps["archived"],
                    "shared_native_winner": shared,
                    "shared_line_reproduced_on_both_l2_arms": archived,
                }
            )
        groups.append(
            {
                "registered_pair": case["case_pair"],
                "historic_outcome": case["outcome_role"],
                "primary": case["primary"],
                "members": [by_id[case["members"][role]["id"]] for role in ROLES],
                "axes": pairs,
            }
        )
    return groups


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("self-test")
    compute = stages.add_parser("compute")
    joined = stages.add_parser("join")
    for cmd in (compute, joined):
        cmd.add_argument("--scope", type=Path, required=True)
        cmd.add_argument("--source-root", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    compute.add_argument("--timing", type=Path, required=True)
    joined.add_argument("--frozen-metrics", type=Path, required=True)
    joined.add_argument("--frozen-metrics-sha256", required=True)
    args = parser.parse_args()
    _, g, c = load_lock()
    if args.stage == "self-test":
        print(seal.encode(synthetic(g, c)).decode(), end="")
        return
    scope, restoration, g, c = local_inputs(args.scope, args.source_root)
    if args.stage == "compute":
        start = time.perf_counter()
        verified = synthetic(g, c)
        rows, times = run_members(scope, restoration, args.source_root, g, c)
        seal.write(
            args.output,
            seal.encode(
                {"protocol_sha256": LOCK_SHA, "members": rows, "synthetic": verified}
            ),
        )
        seal.write(
            args.timing,
            seal.encode(
                {"member_seconds": times, "wall_seconds": time.perf_counter() - start}
            ),
        )
    else:
        frozen = json.loads(
            seal.pinned(args.frozen_metrics, args.frozen_metrics_sha256)
        )
        require(
            frozen["protocol_sha256"] == LOCK_SHA and len(frozen["members"]) == 10,
            "Frozen hypothesis test scope changed",
        )
        seal.pinned(
            ROOT / "e456-crossed-blinded-he-review-paired.json", E456_SHA, private=False
        )
        joined = compare_members(scope, frozen["members"], g)
        seal.write(
            args.output,
            seal.encode(
                {
                    "experiment": "E458",
                    "protocol_sha256": LOCK_SHA,
                    "frozen_metrics_sha256": args.frozen_metrics_sha256,
                    "e456_paired_sha256": E456_SHA,
                    "paired_registered_line_checks": joined,
                }
            ),
        )


if __name__ == "__main__":
    main()
