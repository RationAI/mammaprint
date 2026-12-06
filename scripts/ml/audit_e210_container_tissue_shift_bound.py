"""Audit per-container conditional center-window membership bounds on fixed training rows."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from scripts.ml.audit_e204_tissue_window_shift_bound import pinned_json, stats
from scripts.ml.audit_e207_tiff_tissue_lattice import lattice
from scripts.ml.e147_cluster_feature_contract import sealed
from scripts.ml.e180_tissue_membership_contract import coordinate_digest
from scripts.ml.pool_e180_tissue_membership import load_packet
from scripts.ml.run_e178_l2_tissue_fraction_oof import (
    exact_tile_scan,
    original_roster,
    pool_prefix,
    raw_training_route,
)


LOCK_SHA = "7f4207f97f032a48324ea2dd38eb3f4155990063020d5a168b8c3d7b53aabe7e"
WINDOWS = {"MRXS": 56, "TIFF": 77}


def cutoff_masks(k, keep_floor, replaced):
    always_kept = k - replaced >= keep_floor
    always_removed = k + replaced < keep_floor
    retained = k >= keep_floor
    return (
        always_kept,
        always_removed,
        ~always_kept & retained,
        ~always_removed & ~retained,
    )


def verify_bounds(side):
    n = side**2
    floor = n // 2 + 1
    original = {(x, y) for x in range(side) for y in range(side)}
    offsets = {
        (dx, dy): len(original - {(x + dx, y + dy) for x, y in original})
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
    }
    replacements = {"both_axes": 2 * side - 1, "one_axis": side}
    if (
        max(offsets.values()) != replacements["both_axes"]
        or max(count for shift, count in offsets.items() if not all(shift)) != side
    ):
        raise ValueError("Independent square-intersection counts differ")
    k = np.arange(n + 1)
    for r in replacements.values():
        shared_minimum = k - np.minimum(k, r)
        shared_maximum = np.minimum(k, n - r)
        possibilities = shared_maximum + r >= floor
        inevitable = shared_minimum >= floor
        actual = cutoff_masks(k, floor, r)
        independent = (
            inevitable,
            ~possibilities,
            (k >= floor) & ~inevitable,
            (k < floor) & possibilities,
        )
        if not all(
            np.array_equal(a, b) for a, b in zip(actual, independent, strict=True)
        ) or not np.all(np.sum(independent, axis=0) == 1):
            raise ValueError("Independent per-count feasibility categories differ")
    return replacements


def possible_split(categorized, original, removed, group):
    original_kept = original[group] - removed[group]
    original_removed = removed[group]
    from_kept = categorized[group, 2]
    from_removed = categorized[group, 3]
    split = {}
    for cutoff, source, possible in (
        ("original_strict_retained", original_kept, from_kept),
        ("original_strict_removed", original_removed, from_removed),
    ):
        overall = int(source.sum())
        available = source > 0
        split[cutoff] = {
            "original_rows": overall,
            "possible_crossing_rows": int(possible.sum()),
            "pooled_possible_crossing_fraction": float(possible.sum() / overall)
            if overall
            else None,
            "equal_slide_possible_crossing_fraction": float(
                np.mean(possible[available] / source[available])
            )
            if available.any()
            else None,
            "slides_with_current_state_rows": int(available.sum()),
        }
    return split


def run(args):
    trial = pinned_json(args.lock, LOCK_SHA)
    pins = trial["inputs"]
    e178 = pinned_json(args.e178_lock, pins["e178_lock_sha256"])
    stage = pinned_json(
        args.e178_stage / "manifest.json", pins["e178_stage_manifest_sha256"]
    )
    e204 = pinned_json(args.e204, pins["e204_aggregate_sha256"])
    e207 = pinned_json(args.e207, pins["e207_aggregate_sha256"])
    prior_tiff_lattice = e207["TIFF_whole_bag_smallest_common_denominator_counts"]
    if set(prior_tiff_lattice) != {"5929"} or (
        prior_tiff_lattice["5929"]["exact_historical_binary64_rows"]
        != e207["TIFF_rows"]
    ):
        raise ValueError("The fixed TIFF arithmetic hypothesis differs from E207")
    oldest = pinned_json(
        args.membership / "manifest.json", pins["e180_membership_manifest_sha256"]
    )
    if oldest["membership_sha256"] != pins["e180_membership_bytes_sha256"]:
        raise ValueError("The exact E180 packed packet identity changed")
    data = pool_prefix(args, e178, original_roster(args, e178))
    path, raw_ids, extents, formats = raw_training_route(args, e178, data)
    handoff = load_packet(
        args.membership,
        pins["e180_membership_manifest_sha256"],
        SimpleNamespace(**data),
    )
    groups = {"MRXS": formats == ".mrxs", "TIFF": np.isin(formats, [".tiff", ".tif"])}
    if not np.all(groups["MRXS"] ^ groups["TIFF"]):
        raise ValueError("Original training file container attribution differs")
    histograms = {
        name: np.zeros(side**2 + 1, dtype=np.int64) for name, side in WINDOWS.items()
    }
    counters = {
        name: np.zeros((len(raw_ids), 4), dtype=np.int64)
        for name in ("both_axes", "one_axis")
    }
    geometry = {name: verify_bounds(side) for name, side in WINDOWS.items()}
    alternate_only = 0

    def observe_batch(ordinals, _x, _y, overlap):
        nonlocal alternate_only
        for name, side in WINDOWS.items():
            inside = groups[name][ordinals]
            scores = overlap[inside]
            d = side**2
            k = np.rint(scores * d).astype(np.int64)
            if (
                np.any(k < 0)
                or np.any(k > d)
                or not np.array_equal(1.0 - (d - k) / d, scores)
                or not np.array_equal(scores > 0.50, 2 * k > d)
            ):
                raise ValueError(
                    "An exact container lattice or historical gate did not reproduce"
                )
            histograms[name][:] += np.bincount(k, minlength=d + 1)
            if name == "TIFF":
                alternate_only += int(np.count_nonzero(~lattice(scores, 56**2)))
            found = ordinals[inside]
            for mode, r in geometry[name].items():
                masks = cutoff_masks(k, d // 2 + 1, r)
                for col, mask in zip(counters[mode].T, masks, strict=True):
                    col += np.bincount(found[mask], minlength=len(raw_ids))

    def verify_bag(ordinal, keys, dropped):
        lo, hi = handoff["offsets"][ordinal : ordinal + 2]
        keep = np.unpackbits(
            handoff["packed"][0, lo:hi], bitorder="little", count=len(keys)
        ).astype(bool)
        if coordinate_digest(keys) != handoff["coordinate_sha256"][
            ordinal
        ].decode() or not np.array_equal(keep, ~dropped):
            raise ValueError("An original E180 coordinate or strict gate differs")

    counts, drop, ties, overhang, batches = exact_tile_scan(
        path,
        raw_ids,
        extents,
        data["counts"],
        e178,
        observe_batch=observe_batch,
        observe_bag=verify_bag,
    )
    with np.load(
        sealed(
            args.e178_stage / "scalar.private.npz",
            pins["e178_stage_private_array_sha256"],
        ),
        allow_pickle=False,
    ) as bridge:
        if not all(
            np.array_equal(bridge[name], values)
            for name, values in {
                "slide_ids": data["slide_ids"],
                "counts": counts,
                "low_counts": drop,
                "ties": ties,
                "formats": formats,
            }.items()
        ):
            raise ValueError("Exact original E178 counts or ordinal metadata differ")
    if (
        len(counts) != 1428
        or counts.sum() != 11_436_024
        or overhang != stage["source_footprint_overhangs_kept"]
        or alternate_only != e207["E204_off_3136_rows_all_original_training"]
        or not np.array_equal(counts - drop, handoff["retained_counts"])
        or int(groups["TIFF"].sum()) != e207["TIFF_bags"]
        or int(counts[groups["TIFF"]].sum()) != e207["TIFF_rows"]
    ):
        raise ValueError("Canonical source data does not reproduce E178/E180/E207")
    result = {
        "experiment": "E210",
        "analysis_lock_sha256": LOCK_SHA,
        "verified_original_training_bags": len(counts),
        "verified_original_training_rows": int(counts.sum()),
        "projection_only": e178["stage"]["raw_tiles_projection"],
        "raw_filtered_batches": batches,
        "original_WSI_L2_tile_overhang_rows": int(overhang),
        "measure_actual_shifted_mask_pixels": False,
        "containers": {},
    }
    for name, side in WINDOWS.items():
        d = side**2
        floor = d // 2 + 1
        counts_at_k = histograms[name]
        group = groups[name]
        if (
            counts_at_k.sum() != counts[group].sum()
            or counts_at_k[:floor].sum() != drop[group].sum()
            or (counts_at_k[d // 2] if d % 2 == 0 else 0) != ties[group].sum()
        ):
            raise ValueError(
                "Independent exact historical category denominators differ"
            )
        entry = {
            "hypothetical_window_side_px": side,
            "arithmetically_exact_count_denominator": d,
            "strict_minimum_positive_cells": floor,
            "source_binary64_rows_reproduced": int(counts_at_k.sum()),
            "original_exact_half_ties": int(ties[group].sum()),
            "exact_one_point_zero_rows": int(counts_at_k[-1]),
            "window_and_full_support_scope": "Conditional on this exact binary square and complete native mask support before and after the shift. No original TIFF-level x/y pitch or support measured here.",
            "modes": {},
        }
        for mode, r in geometry[name].items():
            category = counters[mode]
            summary = stats(group, counts, category, np.zeros_like(counts))
            if (
                name == "MRXS"
                and summary != e204["bounds"][mode]["joint_or_axis_groups"]["MRXS"]
            ):
                raise ValueError(
                    "The exact MRXS-only E204 distribution did not reproduce"
                )
            reconstructed = [
                int(counts_at_k[mask].sum())
                for mask in cutoff_masks(np.arange(d + 1), floor, r)
            ]
            if reconstructed != list(summary["category_tile_counts"].values()):
                raise ValueError(
                    "Independent global container lattice histogram disagrees"
                )
            summary["arithmetic_compatible_tile_rows"] = summary.pop(
                "eligible_nominal_full_window_lattice_tiles"
            )
            entry["modes"][mode] = {
                "max_replaced_samples": r,
                "largest_robust_removal_k": floor - 1 - r,
                "smallest_robust_retained_k": floor + r,
                "possible_crossing_k_inclusive": [floor - r, floor + r - 1],
                "physical_mask_support_measured": False,
                "coverage": summary,
                "possible_crossing_by_original_cutoff_side": possible_split(
                    category, counts, drop, group
                ),
            }
        result["containers"][name] = entry
    if (
        args.output.exists()
        or args.output.is_symlink()
        or args.output.parent.stat().st_mode & 0o077
    ):
        raise ValueError("Expected new owner-only output")
    with TemporaryDirectory(prefix=".e210-", dir=args.output.parent) as temp:
        dest = Path(temp) / "aggregate.json"
        dest.write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        dest.rename(args.output)
    print(sha256(args.output.read_bytes()).hexdigest())


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e178-lock",
        "e178-stage",
        "membership",
        "e204",
        "e207",
        "pool",
        "roster",
        "mapping",
        "raw-l2",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
