"""Compare frozen background calls with native RGB within fixed TIGER reference strata."""

import argparse
import os
from hashlib import sha256
from itertools import product
from math import ceil
from pathlib import Path

import numpy as np

from scripts.ml.audit_e158_tiger_regional_compartments import (
    CLASSES,
    load_frozen_probabilities,
)
from scripts.ml.audit_e161_tiger_held_regions import digest, write_json
from scripts.ml.audit_e163_tiger_l2_footprints import load_support
from scripts.preprocessing.acquire_e161_tiger_roi_pairs import load_pinned
from scripts.preprocessing.prepare_e161_tiger_blind_fields import native_pixels


LOCK_SHA = "4bd13312dbf7ef70bc8d31d5e317991e4a46818a011090cd9e54495d974dcfb1"
METRICS = (
    "mean_native_OD",
    "bright_RGB_fraction",
    "mean_red",
    "mean_green",
    "mean_blue",
)
THRESHOLD = 0.50
MIN_GROUP = 100


def colors(rgb):
    log_ = -np.log((rgb.astype(np.float64) + 1.0) / 256)
    od = log_.mean(axis=1)
    lookup = np.log(256) - np.log(np.arange(1, 257, dtype=np.float64))
    independent = np.sum(lookup[rgb], axis=1) / 3
    max_error = float(np.max(np.abs(od - independent)))
    if max_error > 5e-14 or np.any(od < 0):
        raise ValueError("Independent encoded RGB optical density disagrees")
    return np.column_stack((od, np.all(rgb >= 224, axis=1), rgb)), max_error


def summary(data):
    return {
        "pixels": len(data),
        "metrics": metrics(data.mean(axis=0)) if len(data) else None,
    }


def metrics(values):
    return dict(zip(METRICS, values.tolist(), strict=True))


def strata_stats(strata, n, background, values, *, verify=False):
    pairs = 2 * strata + background
    counts = np.bincount(pairs, minlength=2 * n).reshape(n, 2)
    sums = np.stack(
        [
            np.bincount(pairs, weights=column, minlength=2 * n).reshape(n, 2)
            for column in values.T
        ],
        axis=-1,
    )
    if int(counts.sum()) != len(background) or int(counts[:, 1].sum()) != int(
        background.sum()
    ):
        raise ValueError("Numeric matching strata lost reference pixels")
    error = 0.0
    if verify:
        for cord in np.flatnonzero(counts.ravel()):
            actual = values[pairs == cord]
            i, j = divmod(int(cord), 2)
            if len(actual) != counts[i, j]:
                raise ValueError("Independent direct background stratum count differs")
            delta = np.max(np.abs(actual.mean(axis=0) - sums[i, j] / counts[i, j]))
            error = max(error, float(delta))
        if error > 2e-11:
            raise ValueError(
                "Independent direct mean does not reproduce matching arithmetic"
            )
    return counts, sums, error


def contrast(counts, sums, use, weights):
    matched_bg = int(counts[use, 1].sum())
    matched_control = int(counts[use, 0].sum())
    bg_all = int(counts[:, 1].sum())
    if np.any(use):
        group_means = sums[use] / counts[use, :, None]
        control, bg = np.average(group_means, axis=0, weights=weights)
        stats = {
            "background": metrics(bg),
            "non_background_standardized_to_background_strata": metrics(control),
            "background_minus_non_background": metrics(bg - control),
        }
    else:
        stats = None
    return {
        "adequate_strata": int(use.sum()),
        "adequate_background_pixels": matched_bg,
        "adequate_non_background_pixels": matched_control,
        "inadequate_background_pixels": bg_all - matched_bg,
        "inadequate_non_background_pixels": int(counts[:, 0].sum()) - matched_control,
        "fraction_of_available_background_pixels_matched": matched_bg / bg_all
        if bg_all
        else None,
        "color_comparison": stats,
    }


def model_partition(q, values, prior, labels):
    bg = q[0] >= THRESHOLD
    both_low = (q[1] < THRESHOLD) & (q[2] < THRESHOLD)
    if (
        len(bg) != prior["scored_pixels"]
        or int(both_low.sum()) != prior["both_low_pixels"]
        or int((both_low & bg).sum())
        != prior["alternate_at_gate_by_class"]["background"]
    ):
        raise ValueError(
            "Cannot reproduce E168 nominal background and both-low support"
        )
    winner = q.argmax(axis=0)
    at_gate = q.max(axis=0) >= THRESHOLD
    masks = [(winner == i) & at_gate for i in range(len(labels))]
    at_gate_count = np.bincount(winner[at_gate], minlength=len(labels))
    if np.any(at_gate_count != [mask.sum() for mask in masks]) or int(
        at_gate_count.sum()
    ) != int(at_gate.sum()):
        raise ValueError("Independent winner counts disagree")
    partition = {
        label: summary(values[mask]) for label, mask in zip(labels, masks, strict=True)
    }
    partition["no_class_at_gate"] = summary(values[~at_gate])
    if sum(record["pixels"] for record in partition.values()) != len(bg):
        raise ValueError("Original model channel partition does not close")
    return (
        bg,
        partition,
        {
            "background_gate_with_tumor_or_stroma_also_at_gate": int(
                (bg & ~both_low).sum()
            ),
            "multiple_model_channels_reach_gate": int(
                np.count_nonzero((q >= THRESHOLD).sum(axis=0) > 1)
            ),
        },
    )


def role_statistics(rgb, maps, y, x, bands, prior, geometry, labels):
    values, od_error = colors(rgb[y, x])
    num_bands = len(geometry["authored_edge_band_lower_bounds_um"])
    side = geometry["local_matching_side_px"]
    width, height = rgb.shape[1], rgb.shape[0]
    blocks_x, blocks_y = ceil(width / side), ceil(height / side)
    blocks = (y // side) * blocks_x + x // side
    strata = blocks * num_bands + bands
    n = blocks_x * blocks_y * num_bands
    bg, partition, tie = model_partition(maps[:, y, x], values, prior, labels)
    counts, sums, local_error = strata_stats(strata, n, bg, values, verify=True)
    edge_counts, edge_sums, edge_error = strata_stats(
        bands, num_bands, bg, values, verify=True
    )
    valid = np.all(counts >= MIN_GROUP, axis=1)
    edge_valid = np.all(edge_counts >= MIN_GROUP, axis=1)
    nominal = contrast(counts, sums, valid, counts[valid, 1])
    edge = contrast(edge_counts, edge_sums, edge_valid, edge_counts[edge_valid, 1])
    by_band = []
    for band in range(num_bands):
        group = (np.arange(n) % num_bands) == band
        by_band.append(
            {
                "lower_edge_distance_um": geometry[
                    "authored_edge_band_lower_bounds_um"
                ][band],
                "background_pixels": int(edge_counts[band, 1]),
                "non_background_pixels": int(edge_counts[band, 0]),
                "local_matching_adequate_strata": int(np.count_nonzero(group & valid)),
                "local_matching_background_pixels": int(counts[group & valid, 1].sum()),
                "local_matching_non_background_pixels": int(
                    counts[group & valid, 0].sum()
                ),
            }
        )
    occupied = np.any(counts > 0, axis=1)
    support_profile = {
        "occupied_strata": int(occupied.sum()),
        "inadequate_strata": int(np.count_nonzero(occupied & ~valid)),
        "inadequate_background_only_count": int(
            np.count_nonzero((counts[:, 1] > 0) & (counts[:, 0] == 0))
        ),
        "inadequate_non_background_only_count": int(
            np.count_nonzero((counts[:, 0] > 0) & (counts[:, 1] == 0))
        ),
        "occupied_strata_with_background_below_floor": int(
            np.count_nonzero(occupied & (counts[:, 1] < MIN_GROUP))
        ),
        "occupied_strata_with_non_background_below_floor": int(
            np.count_nonzero(occupied & (counts[:, 0] < MIN_GROUP))
        ),
    }
    per_shift = {}
    steps = geometry["offset_values_pixels"]
    for dx, dy in product(steps, repeat=2):
        if dx == dy == 0:
            per_shift["0,0"] = counts, sums
            continue
        shifted = maps[0, y + dy, x + dx]
        if not np.isfinite(shifted).all():
            raise ValueError("A fixed native lookup leaves the original E161 guard")
        shifted_bg = shifted >= THRESHOLD
        c_, s_, _ = strata_stats(strata, n, shifted_bg, values)
        per_shift[f"{dx},{dy}"] = c_, s_
    common = np.logical_and.reduce(
        [np.all(c >= MIN_GROUP, axis=1) for c, _ in per_shift.values()]
    )
    shift_metrics = {
        key: contrast(c, s, common, counts[common, 1])
        for key, (c, s) in per_shift.items()
    }
    estimates = [
        item["color_comparison"]["background_minus_non_background"]["mean_native_OD"]
        for item in shift_metrics.values()
        if item["color_comparison"]
    ]
    return {
        "pure_scored_reference_pixels": len(values),
        "raw_reference_background": summary(values[bg]),
        "raw_reference_non_background": summary(values[~bg]),
        "reference_optical_density_by_TMEseg_gate": partition,
        "multiple_gate_and_background_overlap": tie,
        "matched_same_tile_and_reference_edge_band": nominal,
        "matched_reference_edge_band_only": edge,
        "edge_band_support_counts": by_band,
        "local_stratum_support": support_profile,
        "same_common_strata_fixed_offset_sensitivity": {
            "offsets": shift_metrics,
            "background_minus_non_background_mean_OD_range": [
                min(estimates),
                max(estimates),
            ]
            if estimates
            else None,
        },
        "verification": {
            "encoded_log_vs_intensity_lookup_max_error": od_error,
            "strata_direct_vs_indexed_mean_max_error": max(local_error, edge_error),
        },
    }


def combine_groups(rows):
    counts = sum(row["pixels"] for row in rows)
    supported = [row for row in rows if row["pixels"]]
    if not supported:
        return {"pixels": counts, "metrics": None}
    weighted = np.average(
        [[r["metrics"][m] for m in METRICS] for r in supported],
        weights=[r["pixels"] for r in supported],
        axis=0,
    )
    return {"pixels": counts, "metrics": metrics(weighted)}


def donor_summary(roles):
    raw = {
        group: combine_groups([r[f"raw_reference_{group}"] for r in roles.values()])
        for group in ("background", "non_background")
    }
    matches = [r["matched_same_tile_and_reference_edge_band"] for r in roles.values()]
    supported = [r for r in matches if r["color_comparison"]]
    qualified = sum(r["adequate_background_pixels"] for r in supported)
    donor = None
    if supported:
        donor = metrics(
            np.average(
                [
                    [
                        r["color_comparison"]["background_minus_non_background"][m]
                        for m in METRICS
                    ]
                    for r in supported
                ],
                weights=[r["adequate_background_pixels"] for r in supported],
                axis=0,
            )
        )
    return {
        "raw_pure_reference": raw,
        "local_matched_background_pixels": qualified,
        "local_matched_background_fraction": qualified / raw["background"]["pixels"]
        if raw["background"]["pixels"]
        else None,
        "same_tile_edge_band_local_matched_background_minus_control": donor,
    }


def run(args):
    lock = load_pinned(args.lock, LOCK_SHA)
    pins = lock["pins"]
    geo = lock["geometry"]
    root = Path(__file__).resolve().parents[2]
    sibling = root / "outputs/mask-error-driven-loop-20261205"
    e163 = load_pinned(
        sibling / "e163-tiger-l2-footprint-lock.json",
        pins["e163_L2_local_extent_lock_sha256"],
    )
    e161 = load_pinned(
        sibling / "e161-tiger-held-regional-replay.json", pins["e161_aggregate_sha256"]
    )
    e168 = load_pinned(
        sibling / "e168-tiger-nine-channel-both-low.json", pins["e168_aggregate_sha256"]
    )
    prepared = load_pinned(
        args.e161 / "prepared/manifest.json", pins["e161_prepared_sha256"]
    )
    acquisition = load_pinned(
        args.e161 / "acquired/acquisition.json", pins["e161_acquisition_sha256"]
    )
    forward = load_pinned(
        args.e168 / "manifest.json", pins["e168_nine_channel_forward_sha256"]
    )
    fields = geo["fields"]
    if (
        list(prepared["fields"]) != fields
        or list(forward["fields"]) != fields
        or e168["forward_manifest_sha256"] != pins["e168_nine_channel_forward_sha256"]
        or prepared["acquisition_sha256"] != pins["e161_acquisition_sha256"]
        or forward["e161_prepared_sha256"] != pins["e161_prepared_sha256"]
        or geo["nominal_spacing_um_xy"] != e161["nominal_spacing_um_xy"]
        or geo["authored_edge_band_lower_bounds_um"]
        != e161["fixed_boundary_band_lower_bounds_um"]
        or [geo["local_matching_side_px"]] * 2
        != e163["footprint_plan"]["extent_xy_native_px"]
        or lock["score"]["background_gate_inclusive"] != THRESHOLD
        or digest(root / "preprocessing/tissue_masks.py")
        != lock["project_detector_context"]["wrapper_sha256"]
        or any(
            p.is_symlink() or p.stat().st_mode & 0o077 for p in (args.e161, args.e168)
        )
    ):
        raise ValueError("Sealed native geometry or model sources differ")
    images = {a["alias"]: a for a in acquisition["assets"] if a["kind"] == "image"}
    analysis = {}
    labels = forward["channels"]
    if labels[:3] != ["background", "tumor", "stroma"] or len(labels) != 9:
        raise ValueError("Unexpected original checkpoint class order")
    for alias in fields:
        g = prepared["fields"][alias]
        owner, reference = load_support(args.e161 / "prepared" / alias, g)
        bias = forward["fields"][alias]
        path = args.e161 / "acquired" / alias / "image.png"
        image = native_pixels(path, images[alias], g["size_xy"], "RGB")
        if (
            sha256(image.tobytes()).hexdigest() != g["native_rgb_sha256"]
            or images[alias]["sha256"] != bias["image_sha256"]
        ):
            raise ValueError("Decoded RGB differs from prior registration")
        q, identities = load_frozen_probabilities(
            args.e168 / alias / "posteriors.npz", bias["new_nine_channel_sha256"]
        )
        if (
            identities != labels
            or q.shape != (9, *owner.shape)
            or not np.array_equal(owner >= 0, np.isfinite(q).all(axis=0))
        ):
            raise ValueError("Exact original posterior geometry differs")
        role_results = {}
        with np.load(
            args.e161 / "prepared" / alias / "region-support.npz", allow_pickle=False
        ) as data:
            for code, role in enumerate(CLASSES, start=1):
                y, x, bands = (data[f"{name}{code}"] for name in ("y", "x", "band"))
                if (
                    np.count_nonzero(reference == code) != len(y)
                    or not np.all(reference[y, x] == code)
                    or np.bincount(bands, minlength=5).tolist()
                    != [
                        a["pixels"]
                        for a in e161["cases"][alias][
                            "geometry_checks_and_denominators"
                        ]["by_class_support"][role]["distance_band_areas"]
                    ]
                ):
                    raise ValueError(
                        "Archived pure support or authored edge denominator differs"
                    )
                prior = e168["pure_E161_reference_by_held_patient"][alias][role]
                role_results[role] = role_statistics(
                    image, q, y, x, bands, prior, geo, labels
                )
        analysis[alias] = {
            "roles": role_results,
            "whole_donor_pure_reference": donor_summary(role_results),
        }
    donor_deltas = [
        row["whole_donor_pure_reference"][
            "same_tile_edge_band_local_matched_background_minus_control"
        ]["mean_native_OD"]
        for row in analysis.values()
        if row["whole_donor_pure_reference"][
            "same_tile_edge_band_local_matched_background_minus_control"
        ]
        is not None
    ]
    receipt = {
        "experiment": "E171",
        "schema_version": 1,
        "analysis_lock_sha256": LOCK_SHA,
        "held_donor_results": analysis,
        "equal_donor_descriptive_primary_mean_OD_difference": {
            "n": len(donor_deltas),
            "mean": np.mean(donor_deltas).item() if donor_deltas else None,
            "range": [min(donor_deltas), max(donor_deltas)] if donor_deltas else None,
        },
        "independent_arithmetic_verified": True,
        "original_RationAI_mask_applied_to_data": False,
        "images_coordinates_or_per_pixel_scores_embedded": False,
    }
    write_json(args.output, receipt)
    print(digest(args.output))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "e161", "e168", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
