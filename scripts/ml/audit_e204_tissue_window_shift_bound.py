"""Audit conditional one-pixel strict membership bounds on the exact training ROI rows."""

import argparse
import importlib.util
import json
import os
import sys
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from scripts.ml.e147_cluster_feature_contract import sealed
from scripts.ml.e180_tissue_membership_contract import coordinate_digest
from scripts.ml.pool_e180_tissue_membership import load_packet
from scripts.ml.run_e178_l2_tissue_fraction_oof import (
    exact_tile_scan,
    original_roster,
    pool_prefix,
    raw_training_route,
)


LOCK_SHA = "2ae2538471ad4e0348e99107f0b448bb5931d7f5167da093ffe8c8df8f3f77fd"
SIDE = 56
N = SIDE * SIDE
KEEP = N // 2 + 1
TOLERANCE = 4 * np.finfo(np.float64).eps
BOUND = {"both_axes": 111, "one_axis": 56}
CLASSES = ("robust_retain", "robust_remove", "possible_removal", "possible_retention")


def pinned_json(path, expected):
    return json.loads(sealed(path, expected).read_bytes())


def nominal_origins(values):
    plus = values.astype(np.int64) + 56
    if np.any(plus > 2**24):
        raise ValueError("Nominal geometry would lose integer precision to float32")
    rounded = np.rint(plus.astype(np.float32) * np.float32(0.5)).astype(np.int64)
    half = plus // 2
    exact = half + ((plus % 2) * (half % 2))
    if not np.array_equal(rounded, exact):
        raise ValueError("Independent half-to-even center placement disagrees")
    return rounded


def class_masks(k, accepted, replace):
    stay = k - replace >= KEEP
    drop = k + replace < KEEP
    retain = k >= KEEP
    return (
        accepted & stay,
        accepted & drop,
        accepted & ~stay & retain,
        accepted & ~drop & ~retain,
    )


def verify_geometry_and_bounds(pins):
    library = distribution("ratiopath")
    vcs = json.loads(library.read_text("direct_url.json"))["vcs_info"]
    sealed(
        Path(library.locate_file("ratiopath/tiling/overlays.py")),
        pins["ratiopath_installed_overlay_source_sha256"],
    )
    if vcs["commit_id"] != pins["ratiopath_historical_commit"]:
        raise ValueError("Historical center-rescaling code changed")
    x = np.asarray([0, 1, 2, 3, 111, 112, 113, 224, 31241], dtype=np.int64)
    scale = pa.array(np.full(len(x), 0.5, dtype=np.float32))
    pyarrow_sample = (
        pc.round(pc.multiply(pa.array(x + 56), scale)).cast(pa.int64()).to_numpy()
    )
    if not np.array_equal(nominal_origins(x), pyarrow_sample):
        raise ValueError("Pinned Arrow center rounding fixture failed")
    rounded_extent = pc.round(
        pc.multiply(pa.array([112, 112]), pa.array([0.5, 0.5], type=pa.float32()))
    )
    if rounded_extent.to_pylist() != [56.0, 56.0]:
        raise ValueError("Nominal fixed-width mask window changed")
    previous = {(x, y) for x in range(SIDE) for y in range(SIDE)}
    footprints = {}
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            shifted = {(x + dx, y + dy) for x, y in previous}
            replaced = len(previous - shifted)
            if replaced != len(shifted - previous):
                raise ValueError("Old and new window area differ")
            footprints[f"{dx},{dy}"] = replaced
    k = np.arange(N + 1)
    for name, r in BOUND.items():
        fixed_overlap = N - r
        minimum_in_intersection = np.maximum(0, k - r)
        maximum_in_intersection = np.minimum(k, fixed_overlap)
        expected = class_masks(k, np.ones(N + 1, dtype=bool), r)
        possible = maximum_in_intersection + r >= KEEP
        inevitable = minimum_in_intersection >= KEEP
        ref = (inevitable, ~possible, ~inevitable & (k >= KEEP), possible & (k < KEEP))
        if not (
            all(np.array_equal(a, b) for a, b in zip(expected, ref, strict=True))
            and np.all(np.sum(ref, axis=0) == 1)
            and max(
                v
                for offset, v in footprints.items()
                if name == "both_axes" or "0" in offset
            )
            == r
        ):
            raise ValueError(
                "Independent integer support/shift bound did not reproduce"
            )
    return footprints


def geometry_source(raw_root, raw_ids, extents):
    table = ds.dataset(raw_root / "slides.parquet", format="parquet").to_table(
        columns=["id", "extent_x", "extent_y", "mpp_x", "mpp_y", "level"],
        filter=ds.field("id").isin(raw_ids),
    )
    if table.num_rows != len(raw_ids) or any(row.null_count for row in table.columns):
        raise ValueError("Complete aligned training L2 scale is unavailable")
    lookup = {row["id"]: row for row in table.to_pylist()}
    rows = [lookup[i] for i in raw_ids]
    mpp = np.asarray([[row["mpp_x"], row["mpp_y"]] for row in rows], dtype=float)
    if (
        len(lookup) != len(raw_ids)
        or not np.array_equal(
            extents, [[row["extent_x"], row["extent_y"]] for row in rows]
        )
        or not all(row["level"] == 2 for row in rows)
        or not np.isfinite(mpp).all()
        or np.any(mpp <= 0)
    ):
        raise ValueError("The mask scale operand's original L2 geometry failed")
    return {
        "original_WSI_L2_pitch_um_xy_min": mpp.min(axis=0).tolist(),
        "original_WSI_L2_pitch_um_xy_max": mpp.max(axis=0).tolist(),
        "nominal_doubled_L2_mask_pitch_um_xy_min": (mpp.min(axis=0) * 2).tolist(),
        "nominal_doubled_L2_mask_pitch_um_xy_max": (mpp.max(axis=0) * 2).tolist(),
        "full_cohort_native_tiff_geometry_verified": False,
    }


def discover_training_strata(args, pins, counts, removed, formats):
    lib = sealed(args.e187_reader, pins["e187_private_reader_sha256"])
    entry = importlib.util.spec_from_file_location("e204_locked_e187_metadata", lib)
    module = importlib.util.module_from_spec(entry)
    sys.modules[entry.name] = module
    entry.loader.exec_module(module)
    e187 = pinned_json(args.e187_lock, pins["e187_lock_sha256"])
    meta, verification = module.read_data(e187["inputs_sha256"])
    mapped = np.where(
        np.isin(formats, [".tif", ".tiff"]),
        "TIFF",
        np.where(
            formats == ".mrxs",
            "MRXS",
            np.where(formats == "", "Unknown container", "Other container"),
        ),
    )
    if not (
        np.array_equal(meta.n, counts)
        and np.array_equal(meta.d, removed)
        and np.array_equal(meta.formats, mapped)
        and np.isfinite(meta.y).all()
        and verification["E130_training_prefix_fold_family_and_format_parity"]
    ):
        raise ValueError(
            "Prespecified metadata is not the exact original labeled training prefix"
        )
    groups = {
        "all_training": np.ones(len(counts), dtype=bool),
        "MRXS": meta.formats == "MRXS",
        "TIFF": meta.formats == "TIFF",
        "strong_negative": meta.y <= -0.30,
        "strong_positive": meta.y >= 0.30,
    }
    missing = {
        "E187_training_original_container_other_or_missing": int(
            np.count_nonzero(~(groups["MRXS"] | groups["TIFF"]))
        ),
        "E187_training_numeric_reference_missing": int(
            np.count_nonzero(~np.isfinite(meta.y))
        ),
        "E187_training_assay_year_missing_unchanged": verification["E130_year_missing"],
        "E187_training_prefix_fold_family_and_format_parity": True,
    }
    return groups, missing


def stats(group, denom, categorized, unresolved):
    slides = int(group.sum())
    counts = denom[group]
    matrix = categorized[group]
    ambiguous = matrix[:, 2] + matrix[:, 3]
    pooled = matrix.sum(0)
    if not slides:
        raise ValueError("Frozen group unexpectedly has zero training slides")
    total = int(counts.sum())
    missing = unresolved[group]
    if not np.array_equal(matrix.sum(axis=1) + missing, counts):
        raise ValueError("Conditional categories and unresolved rows do not partition")
    rates = ambiguous / counts
    clean = counts - missing
    use = clean > 0
    return {
        "slides": slides,
        "original_tiles": total,
        "eligible_nominal_full_window_lattice_tiles": int(clean.sum()),
        "category_tile_counts": dict(zip(CLASSES, map(int, pooled), strict=True)),
        "category_equal_slide_fractions_of_original_rows": dict(
            zip(CLASSES, (matrix / counts[:, None]).mean(axis=0).tolist(), strict=True)
        ),
        "vulnerable_original_tile_fraction": float(ambiguous.sum() / total),
        "vulnerable_original_equal_slide_fraction": float(rates.mean()),
        "vulnerable_fraction_among_eligible_rows": float(ambiguous.sum() / clean.sum())
        if clean.sum()
        else None,
        "vulnerable_equal_slide_fraction_among_eligible_rows": float(
            (ambiguous[use] / clean[use]).mean()
        )
        if use.any()
        else None,
        "unresolved_tile_rows": int(missing.sum()),
        "slides_with_unresolved_rows": int(np.count_nonzero(missing)),
        "slides_with_zero_vulnerable_rows": int(np.count_nonzero(ambiguous == 0)),
        "slides_with_at_least_10_percent_vulnerable_original_rows": int(
            np.count_nonzero(10 * ambiguous >= counts)
        ),
        "slides_with_at_least_20_percent_vulnerable_original_rows": int(
            np.count_nonzero(5 * ambiguous >= counts)
        ),
        "equal_slide_min_p10_p50_p90_p95_max_vulnerable_fractions_of_original_rows": np.quantile(
            rates, [0, 0.1, 0.5, 0.9, 0.95, 1]
        ).tolist(),
    }


def run(args):
    if sys.flags.optimize:
        raise ValueError(
            "The canonical metadata linkage requires enabled assertion checks"
        )
    cfg = pinned_json(args.lock, LOCK_SHA)
    pins = cfg["inputs"]
    selected = pinned_json(args.e178_lock, pins["e178_lock_sha256"])
    observed = pinned_json(
        args.e178_stage / "manifest.json", pins["e178_stage_manifest_sha256"]
    )
    earlier_176 = pinned_json(args.e176, pins["e176_aggregate_sha256"])[
        "original_historical_center_validation"
    ]
    earlier_199 = pinned_json(args.e199, pins["e199_aggregate_sha256"])[
        "original_tissue_registration"
    ]
    if (
        earlier_176["original_ratiopath_OpenSlide_pixel_parity_windows"] != 18
        or earlier_199["original_reader_exact_pixels_in_windows"] != 18
    ):
        raise ValueError("The independent actual registration anchors failed")
    shifts = verify_geometry_and_bounds(pins)
    data = pool_prefix(args, selected, original_roster(args, selected))
    path, raw_ids, extents, formats = raw_training_route(args, selected, data)
    geometry = geometry_source(args.raw_l2, raw_ids, extents)
    nominal = extents // 2
    n = len(raw_ids)
    categories = {key: np.zeros((n, 4), dtype=np.int64) for key in BOUND}
    histogram = np.zeros(N + 1, dtype=np.int64)
    flags = {
        key: np.zeros(n, dtype=np.int64)
        for key in (
            "off_exact_lattice_or_conflicting_gate",
            "nominal_base_window_outside",
            "nominal_full_shift_margin_missing",
            "lattice_failure_and_nominal_margin_missing",
            "unresolved_any",
            "original_whole_tile_overhang",
            "overhang_but_complete_nominal_shift_margin",
            "accepted_exact_0_50_ties",
        )
    }
    maximum_error = 0.0
    rounding_diff_from_one_minus = 0

    def observe_batch(ordinals, x, y, score):
        nonlocal maximum_error, rounding_diff_from_one_minus
        k = np.rint(N * score).astype(np.int64)
        rebuilt = 1.0 - (N - k) / N
        residual = np.abs(score - rebuilt)
        maximum_error = max(maximum_error, float(residual.max()))
        rounding_diff_from_one_minus += np.count_nonzero(residual > 0)
        lattice = (
            (residual <= TOLERANCE)
            & (k >= 0)
            & (k <= N)
            & ((score > 0.5) == (k >= KEEP))
        )
        sx, sy = nominal_origins(x), nominal_origins(y)
        bounds = nominal[ordinals]
        base = (
            (sx >= 0)
            & (sy >= 0)
            & (sx + SIDE <= bounds[:, 0])
            & (sy + SIDE <= bounds[:, 1])
        )
        safe = (
            (sx >= 1)
            & (sy >= 1)
            & (sx + SIDE + 1 <= bounds[:, 0])
            & (sy + SIDE + 1 <= bounds[:, 1])
        )
        full = lattice & safe
        overhang = (x + 224 > extents[ordinals, 0]) | (y + 224 > extents[ordinals, 1])
        emissions = (
            ~lattice,
            ~base,
            ~safe,
            (~lattice) & (~safe),
            ~full,
            overhang,
            overhang & safe,
            full & (k == 1568),
        )
        for count, rule in zip(flags.values(), emissions, strict=True):
            count += np.bincount(ordinals[rule], minlength=n)
        histogram[:] += np.bincount(k[full], minlength=N + 1)
        for mode, replace in BOUND.items():
            masks = class_masks(k, full, replace)
            for column, mask in zip(categories[mode].T, masks, strict=True):
                column += np.bincount(ordinals[mask], minlength=n)

    with np.load(
        sealed(
            args.e178_stage / "scalar.private.npz",
            pins["e178_stage_private_array_sha256"],
        ),
        allow_pickle=False,
    ) as bridge:
        if not (
            np.array_equal(bridge["slide_ids"], data["slide_ids"])
            and np.array_equal(bridge["counts"], data["counts"])
            and np.array_equal(bridge["formats"], formats)
        ):
            raise ValueError("Original E178 staged order, counts or containers differ")
        low, past_ties = bridge["low_counts"], bridge["ties"]
    from types import SimpleNamespace

    handoff = load_packet(
        args.membership,
        pins["e180_membership_manifest_sha256"],
        SimpleNamespace(**data),
    )
    manifest = pinned_json(
        args.membership / "manifest.json", pins["e180_membership_manifest_sha256"]
    )
    if manifest["membership_sha256"] != pins["e180_membership_bytes_sha256"]:
        raise ValueError("Existing complete E180 packet identity differs")

    def verify_bag(ordinal, keys, removed):
        start, end = handoff["offsets"][ordinal : ordinal + 2]
        keep = np.unpackbits(
            handoff["packed"][0, start:end], bitorder="little", count=len(keys)
        ).astype(bool)
        if coordinate_digest(keys) != handoff["coordinate_sha256"][
            ordinal
        ].decode() or not np.array_equal(keep, ~removed):
            raise ValueError(
                "The exact E180 coordinate or original strict membership differs"
            )

    counts, drop, ties, overhang, batches = exact_tile_scan(
        path,
        raw_ids,
        extents,
        data["counts"],
        selected,
        observe_bag=verify_bag,
        observe_batch=observe_batch,
    )
    if (
        len(counts) != 1428
        or counts.sum() != 11436024
        or not np.array_equal(drop, low)
        or not np.array_equal(ties, past_ties)
        or not np.array_equal(counts - drop, handoff["retained_counts"])
        or int(overhang) != observed["source_footprint_overhangs_kept"]
        or int(flags["original_whole_tile_overhang"].sum()) != overhang
        or histogram.sum() + flags["unresolved_any"].sum() != counts.sum()
        or histogram[1568] != flags["accepted_exact_0_50_ties"].sum()
    ):
        raise ValueError(
            "Original training denominator, ties, flags or exact old strict membership differ"
        )
    for mode, r in BOUND.items():
        cuts = np.arange(N + 1)
        mask = class_masks(cuts, np.ones(N + 1, dtype=bool), r)
        if not np.array_equal(
            categories[mode].sum(0), [histogram[i].sum() for i in mask]
        ):
            raise ValueError(
                "Independent global historical count histogram does not reproduce row classes"
            )
    groups, metadata = discover_training_strata(args, pins, counts, drop, formats)
    tally = {
        k: {
            "tiles": int(flag.sum()),
            "slides": int(np.count_nonzero(flag)),
        }
        for k, flag in flags.items()
    }
    result = {
        "experiment": "E204",
        "analysis_lock_sha256": LOCK_SHA,
        "historical_opened_raw_projection": selected["stage"]["raw_tiles_projection"],
        "historical_roi_sample_count": N,
        "strict_minimum_positive_native_samples": KEEP,
        "one_native_shift_replaced_pixels_by_offset_xy": shifts,
        "zero_geometry_and_boundary_scope": geometry,
        "all_training_original_rows": int(counts.sum()),
        "all_training_original_slides": len(counts),
        "already_dropped_by_strict_in_original_CM5": int(drop.sum()),
        "exact_original_ties": int(ties.sum()),
        "raw_filtered_batches": batches,
        "maximum_float64_residual_against_one_minus_zero_fraction": maximum_error,
        "number_of_original_values_with_any_nonzero_float64_residual": int(
            rounding_diff_from_one_minus
        ),
        "used_lattice_absolute_tolerance": TOLERANCE,
        "original_geometry_and_lattice_flags": tally,
        "actual_E176_E199_nominal_observed_score_checks": [18, 18],
        "training_strata_provenance": metadata,
        "bounds": {
            mode: {
                "replaced_samples_bound": r,
                "largest_robust_removal_k": KEEP - 1 - r,
                "smallest_robust_retained_k": KEEP + r,
                "joint_or_axis_groups": {
                    name: stats(
                        group, counts, categories[mode], flags["unresolved_any"]
                    )
                    for name, group in groups.items()
                },
            }
            for mode, r in BOUND.items()
        },
        "new_pixels_or_prediction_rows": 0,
    }
    if (
        args.output.exists()
        or args.output.is_symlink()
        or args.output.parent.stat().st_mode & 0o077
    ):
        raise ValueError("Expect a new owner-only output")
    with TemporaryDirectory(prefix=".e204-", dir=args.output.parent) as temp:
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
        "e187-lock",
        "e187-reader",
        "e176",
        "e199",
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
