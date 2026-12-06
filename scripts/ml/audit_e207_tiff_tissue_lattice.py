"""Verify historical TIFF-source tissue overlap arithmetic on the exact training bags."""

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from importlib.metadata import distribution
from math import lcm
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.dataset as ds
import yaml

from scripts.ml.audit_e204_tissue_window_shift_bound import pinned_json
from scripts.ml.e147_cluster_feature_contract import sealed
from scripts.ml.e180_tissue_membership_contract import coordinate_digest
from scripts.ml.pool_e180_tissue_membership import load_packet
from scripts.ml.run_e178_l2_tissue_fraction_oof import (
    exact_tile_scan,
    original_roster,
    pool_prefix,
    raw_training_route,
)


LOCK_SHA = "933c9b59878fbd5523f0102dc1cc51f2ea80b39b36cb4050ba5c8907e4080571"
NOMINAL = 56**2
MAXIMUM = 3 * 112**2
TOLERANCE = 4 * np.finfo(np.float64).eps
AXES = "xy"


def lattice(scores, denominator):
    counts = np.rint(scores * denominator).astype(np.int64)
    reconstructed = 1 - (denominator - counts) / denominator
    return (np.abs(scores - reconstructed) <= TOLERANCE) & (
        (scores > 0.5) == (counts * 2 > denominator)
    )


def exhaustive_fractions(values):
    grid = np.arange(1, MAXIMUM + 1, dtype=np.int64)
    pairs = []
    for score in values:
        steps = np.rint(score * grid).astype(np.int64)
        reconstructed = 1 - (grid - steps) / grid
        hits = np.flatnonzero(
            (np.abs(score - reconstructed) <= TOLERANCE)
            & ((score > 0.5) == (2 * steps > grid))
        )
        if hits.size:
            first = hits[0]
            pairs.append((steps[first], grid[first]))
        else:
            pairs.append((0, 1))
    return np.asarray(pairs, dtype=np.int64).T


def rational_grid(values, exhaustive):
    if exhaustive:
        numerators, denominators = exhaustive_fractions(values)
    else:
        fractions = [Fraction(float(t)).limit_denominator(MAXIMUM) for t in values]
        denominators = np.array([q.denominator for q in fractions], dtype=np.int64)
        numerators = np.array([q.numerator for q in fractions], dtype=np.int64)
    rebuilt = 1 - (denominators - numerators) / denominators
    accepted = (np.abs(values - rebuilt) <= TOLERANCE) & (
        (values > 0.5) == (numerators * 2 > denominators)
    )
    return denominators, accepted, rebuilt == values


def candidate_grids():
    grids = defaultdict(list)
    rectangles = [(x, y) for x in range(54, 59) for y in range(x, 59)]
    rectangles += [(28, 28), (112, 112)]
    for x, y in rectangles:
        for channels in (1, 3):
            grids[x * y * channels].append([x, y, channels])
    return dict(sorted(grids.items()))


def native_matches(root, pins, raw_root, raw_ids, extents, formats):
    lock = pinned_json(root / "preanalysis-lock.json", pins["E43_geometry_lock"])
    receipt = pinned_json(
        root / "acquisition-receipt.json", pins["E43_native_metadata_receipt"]
    )
    selection = pinned_json(
        Path(lock["selection"]["path"]), lock["selection"]["sha256"]
    )
    if len(selection) != receipt["selected_slide_count"] or not lock[
        "scope"
    ].startswith("outcome-blind training-side"):
        raise ValueError(
            "E43 geometry selection is not the frozen training-only source"
        )
    columns = ["id", "path", "mpp_x", "mpp_y", "extent_x", "extent_y"]
    original = (
        ds.dataset(raw_root / "slides.parquet", format="parquet")
        .to_table(
            columns=columns, filter=ds.field("id").isin(raw_ids), use_threads=False
        )
        .to_pylist()
    )
    by_path = {r["path"]: r for r in original}
    index = {k: i for i, k in enumerate(raw_ids)}
    matched = {}
    for row in selection:
        if row["source_path"] not in by_path:
            continue
        old = by_path[row["source_path"]]
        ordinal = index[old["id"]]
        if formats[ordinal] not in {".tif", ".tiff"}:
            continue
        spec = receipt["native_receipts"][row["id"]]
        (native,) = pinned_json(Path(spec["path"]), spec["sha256"])
        pitch = np.array([native["pixel_size_nm"][a] for a in AXES]) / 1000
        l2, l3 = native["levels"][2:4]
        old_mpp = np.array([old[f"mpp_{a}"] for a in AXES])
        expected = pitch * float(l2["downsample_factor"])
        source_extent = [l2["extent"][a] for a in AXES]
        if (
            ordinal in matched
            or native["id"] != row["source_path"].removeprefix("/mnt/")
            or list(extents[ordinal]) != source_extent
            or np.max(np.abs(expected - old_mpp)) > 0.002
        ):
            raise ValueError("E43 TIFF metadata failed same-source L2 geometry parity")
        if "slide_id" in row and Path(row["source_path"]).stem != row["slide_id"]:
            raise ValueError("E43 identifier disagrees with bound original path")
        expected_l3_mpp = pitch * float(l3["downsample_factor"])
        window = np.rint(
            np.float32(112) * (old_mpp / expected_l3_mpp).astype(np.float32)
        ).astype(int)
        matched[ordinal] = {
            "source_path": row["source_path"],
            "native_metadata_sha256": spec["sha256"],
            "hypothetical_window_xy": window.tolist(),
            "hypothetical_area": int(np.prod(window)),
            "native_l3_spacing_xy_um": expected_l3_mpp.tolist(),
            "native_l3_extent_xy": [l3["extent"][a] for a in AXES],
        }
    return matched


def compare(args):
    lock = pinned_json(args.lock, LOCK_SHA)
    pins = lock["pinned_inputs_sha256"]
    core = pinned_json(args.e178_lock, pins["E178_lock"])
    e204 = pinned_json(args.e204, pins["E204_aggregate"])
    earlier = pinned_json(args.e204_lock, pins["E204_lock"])
    package = distribution("ratiopath")
    installed = Path(package.locate_file("ratiopath/tiling/overlays.py"))
    sealed(installed, pins["historical_overlay_source"])
    installed_vcs = json.loads(package.read_text("direct_url.json"))["vcs_info"]
    if installed_vcs["commit_id"] != earlier["inputs"]["ratiopath_historical_commit"]:
        raise ValueError("Historical overlap code differs")
    stage = pinned_json(
        args.e178_stage / "manifest.json", pins["E178_reconciled_stage_manifest"]
    )
    data = pool_prefix(args, core, original_roster(args, core))
    tiles, raw_ids, extents, formats = raw_training_route(args, core, data)
    tiff = np.isin(formats, [".tif", ".tiff"])
    packet = load_packet(
        args.membership, pins["E180_membership_manifest"], SimpleNamespace(**data)
    )
    member_receipt = pinned_json(
        args.membership / "manifest.json", pins["E180_membership_manifest"]
    )
    if member_receipt["membership_sha256"] != pins["E180_membership_bytes"]:
        raise ValueError("E180 packet mismatch")
    mapped_native = native_matches(
        args.e43, pins, args.raw_l2, raw_ids, extents, formats
    )

    incompatible = np.zeros(len(raw_ids), dtype=np.int64)
    parts = defaultdict(list)

    def collect(ordinals, _x, _y, raw):
        incompatible[:] += np.bincount(
            ordinals[~lattice(raw, NOMINAL)], minlength=len(raw_ids)
        )
        for ordinal in np.unique(ordinals[tiff[ordinals]]):
            parts[int(ordinal)].append(raw[ordinals == ordinal].copy())

    def verify_bag(ordinal, keys, removed):
        start, end = packet["offsets"][ordinal : ordinal + 2]
        keep = np.unpackbits(
            packet["packed"][0, start:end], bitorder="little", count=len(keys)
        )
        if coordinate_digest(keys) != packet["coordinate_sha256"][
            ordinal
        ].decode() or not np.array_equal(keep, ~removed):
            raise ValueError("Historical E180 coordinates or strict membership differ")

    counts, removed, ties, overhang, _ = exact_tile_scan(
        tiles,
        raw_ids,
        extents,
        data["counts"],
        core,
        observe_bag=verify_bag,
        observe_batch=collect,
    )
    with np.load(
        sealed(
            args.e178_stage / "scalar.private.npz",
            pins["E178_reconciled_stage_private_counts"],
        ),
        allow_pickle=False,
    ) as bridge:
        if not all(
            np.array_equal(bridge[name], value)
            for name, value in {
                "slide_ids": data["slide_ids"],
                "counts": counts,
                "formats": formats,
                "low_counts": removed,
                "ties": ties,
            }.items()
        ):
            raise ValueError("E178 original order, counts, container or ties differ")
    prior = e204["bounds"]["both_axes"]["joint_or_axis_groups"]["TIFF"]
    prior_failure = e204["original_geometry_and_lattice_flags"][
        "off_exact_lattice_or_conflicting_gate"
    ]
    if (
        len(counts),
        int(counts.sum()),
        int(tiff.sum()),
        int(counts[tiff].sum()),
        int(incompatible.sum()),
        int(np.count_nonzero(incompatible)),
    ) != (1428, 11436024, 230, 1955163, 859626, 230):
        raise ValueError("E204 complete denominators failed")
    if (
        int(counts[tiff].sum()) != prior["original_tiles"]
        or np.any(incompatible[~tiff])
        or int(incompatible.sum()) != prior_failure["tiles"]
        or overhang != stage["source_footprint_overhangs_kept"]
    ):
        raise ValueError("E204 lattice or tile bounds did not reconcile")
    if args.metadata_candidate:
        raw_config = yaml.safe_load(
            sealed(
                args.raw_l2 / "config-resolved.yaml",
                core["pins"]["original_raw_tiling_resolved_config_sha256"],
            ).read_bytes()
        )
        parent = raw_config["dataset"]["mlflow_uris"]["tissue_masks"]
        for item in mapped_native.values():
            item["historical_mask_artifact"] = (
                f"{parent}/{Path(item['source_path']).stem}.tiff"
            )
    return summarize(args, parts, incompatible, mapped_native)


def summarize(args, parts, incompatible, native):
    hist_distinct, hist_rows, groups, geometry = (
        Counter(),
        Counter(),
        defaultdict(Counter),
        defaultdict(Counter),
    )
    grids = candidate_grids()
    outcomes = {d: Counter() for d in grids}
    all_values = np.unique(
        np.concatenate([np.concatenate(chunks) for chunks in parts.values()])
    )
    unit, accepts, exact_bits = rational_grid(all_values, args.exhaustive)
    distinct_candidate_masks = {}
    nominal = lattice(all_values, NOMINAL)
    for d in grids:
        direct = lattice(all_values, d)
        exact = accepts & (d % unit == 0)
        if not np.array_equal(direct, exact):
            raise ValueError(
                "Vectorized nearest-count and integer-rational divisibility disagree"
            )
        distinct_candidate_masks[d] = exact if args.exhaustive else direct
    hist_distinct.update(map(int, unit[accepts]))
    ambiguous = Counter()
    exact_alt_not_nominal = Counter()
    notes = []
    for ordinal, chunks in sorted(parts.items()):
        scores = np.concatenate(chunks)
        values, frequency = np.unique(scores, return_counts=True)
        q = np.searchsorted(all_values, values)
        n_bad = int(frequency[~accepts[q]].sum())
        min_denominator = lcm(*map(int, unit[q])) if n_bad == 0 else None
        common = (
            min_denominator
            if min_denominator is not None and min_denominator <= MAXIMUM
            else None
        )
        n = len(scores)
        n_nominal_bad = int(frequency[~nominal[q]].sum())
        if incompatible[ordinal] != n_nominal_bad:
            raise ValueError("Counted E204 failure rows as a different lattice")
        informative = (values != 1) & (values != 0.5)
        candidate_total = 0
        for d, match in distinct_candidate_masks.items():
            okay = match[q]
            row = outcomes[d]
            row["compatible_rows"] += int(frequency[okay].sum())
            row["compatible_E204_unresolved_rows"] += int(
                frequency[okay & ~nominal[q]].sum()
            )
            row["whole_bags_compatible"] += int(okay.all())
            if okay.all() and n_nominal_bad:
                candidate_total += 1
        ambiguous[candidate_total] += 1
        for d, count in zip(unit[q][accepts[q]], frequency[accepts[q]], strict=True):
            hist_rows[int(d)] += int(count)
        group = groups[str(common) if common is not None else "unresolved"]
        group.update(
            {
                "bags": 1,
                "rows": n,
                "rational_reconstruction_failed_rows": n_bad,
                "E204_unresolved_rows": n_nominal_bad,
                "informative_rows": int(frequency[informative].sum()),
                "ones": int(frequency[values == 1].sum()),
                "exact_half_ties": int(frequency[values == 0.5].sum()),
                "exact_historical_binary64_rows": int(
                    frequency[exact_bits[q] & accepts[q]].sum()
                ),
            }
        )
        if common is not None:
            exact_alt_not_nominal[
                "total_bags_with_multiple_compatible_search_denominators"
            ] += int(MAXIMUM // common > 1)
            exact_alt_not_nominal["total_bags_with_a_common_search_denominator"] += 1
        if ordinal in native:
            expected = native[ordinal]["hypothetical_area"]
            group_geo = geometry[
                f"{native[ordinal]['hypothetical_window_xy'][0]}x{native[ordinal]['hypothetical_window_xy'][1]}"
            ]
            group_geo.update(
                {
                    "bags": 1,
                    "rows": n,
                    "E204_unresolved_rows": n_nominal_bad,
                    "whole_bags_match_WSI_L3_hypothetical_area": int(
                        lattice(values, expected).all()
                    ),
                    "rows_match_WSI_L3_hypothetical_area": int(
                        frequency[lattice(values, expected)].sum()
                    ),
                }
            )
            if n_nominal_bad:
                notes.append((n_nominal_bad, ordinal, common))
    if notes and args.metadata_candidate:
        _, ordinal, common = sorted(notes, key=lambda x: (-x[0], x[1]))[0]
        record = {
            **native[ordinal],
            "observed_smallest_exact_bag_denominator": common,
            "E204_unresolved_rows": int(incompatible[ordinal]),
            "requested_future_asset": "exact original generated tissue-mask TIFF first IFD and spacing only",
        }
        with args.metadata_candidate.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, sort_keys=True, indent=2)
    return {
        "experiment": "E207",
        "prelock_sha256": LOCK_SHA,
        "verified_original_training_bags": 1428,
        "verified_original_training_rows": 11436024,
        "TIFF_bags": len(parts),
        "TIFF_rows": sum(len(v) for cs in parts.values() for v in cs),
        "E204_off_3136_rows_all_original_training": int(incompatible.sum()),
        "E204_off_3136_bags_all_original_training": int(np.count_nonzero(incompatible)),
        "TIFF_reduced_denominator_distinct_scores": dict(sorted(hist_distinct.items())),
        "TIFF_reduced_denominator_row_counts": dict(sorted(hist_rows.items())),
        "TIFF_whole_bag_smallest_common_denominator_counts": dict(groups),
        "TIFF_reconstructable_denominator_multiples": dict(exact_alt_not_nominal),
        "TIFF_bags_by_count_of_compatible_frozen_geometry_candidates": dict(
            sorted(ambiguous.items())
        ),
        "TIFF_frozen_geometry_candidates": {
            d: {"candidate_width_height_channel_count": rects, **outcomes[d]}
            for d, rects in grids.items()
        },
        "matching_E43_native_TIFF_bags": len(native),
        "E43_hypothetical_WSI_L3_windows": dict(geometry),
        "known_actual_TIFF_source_mask_IFDs_for_these_training_bags": 0,
        "E43_prospective_IFD_metadata_target_locked_privately": bool(notes),
        "new_image_or_mask_pixel_reads": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e204",
        "e204-lock",
        "e178-lock",
        "e178-stage",
        "membership",
        "pool",
        "roster",
        "mapping",
        "raw-l2",
        "e43",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--metadata-candidate", type=Path)
    parser.add_argument(
        "--exhaustive",
        action="store_true",
        help="Enumerate every bounded denominator and tally candidate fit by integer divisibility",
    )
    args = parser.parse_args()
    if args.output.parent.stat().st_mode & 0o077:
        raise ValueError("Expected an owner-only output directory")
    result = compare(args)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
