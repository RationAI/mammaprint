"""Measure prospective E99 field coverage using a donor's original labels and spot grid."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array
from scipy.spatial import cKDTree

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.evaluate_e99_ilc_masks import (
    CONTEXT,
    COUNT_TOL,
    FOOTPRINT,
    GROUPS,
    LABELS,
    MAX_PAIRS,
    assign_group,
    choose_pairs,
)
from scripts.preprocessing.prepare_e99_ilc_native import (
    box_for_um,
    checked_json,
    palette_and_fractions,
    png_geometry,
    read_spots,
)


SCALE_PROBES = (0.98, 1.0, 1.02)
PREFERRED_PAIRS = 5
SPOT_PITCH_UM = 100.0
SPACERANGER_PREVIEW_MAXIMA = {"tissue_hires_scalef": 2000, "tissue_lowres_scalef": 600}
SAMPLER_MAX_BOXES = 5000
AUX_NAMES = (
    "scalefactors_json.json",
    "tissue_positions_list.csv",
    "tissue_positions_list_annotation.csv",
)


def verified_label_assets(folder, donor, receipts):
    names = (f"{donor}.png", *AUX_NAMES)
    selected = {}
    for path, digest in receipts:
        receipt = checked_json(path, digest)
        for row in receipt.get("members", [receipt]):
            parts = Path(row["member"]).parts
            name = parts[-1]
            if name not in names or (name in AUX_NAMES and donor not in parts[:-1]):
                continue
            if name in selected:
                raise ValueError(f"Ambiguous transfer receipt member for {name}")
            selected[name] = row
    if set(selected) != set(names):
        raise ValueError(
            "The receipt must pin the donor PNG and all three Space Ranger inputs"
        )
    for name, row in selected.items():
        path = folder / name
        if (
            path.stat().st_size != row["uncompressed_member_bytes"]
            or file_digest(path) != row["sha256"]
        ):
            raise ValueError(
                f"Local label asset differs from the transfer receipt: {name}"
            )
    return {name: row["sha256"] for name, row in selected.items()}


def nominal_mpp(spots):
    by_site = {
        (int(row[2]), int(row[3])): np.array([int(row[5]), int(row[4])])
        for row in spots
    }
    if len(by_site) != len(spots):
        raise ValueError("Repeated Visium site coordinates")
    directions = {}
    for dy, dx in ((0, 2), (1, -1), (1, 1)):
        lengths = [
            np.linalg.norm(by_site[y + dy, x + dx] - pos)
            for (y, x), pos in by_site.items()
            if (y + dy, x + dx) in by_site
        ]
        if not lengths or min(lengths) <= 0:
            raise ValueError("The published spot grid cannot establish physical pitch")
        directions[f"{dy},{dx}"] = {
            "adjacent_site_count": len(lengths),
            "median_pixels": float(np.median(lengths)),
        }
    horizontal = directions["0,2"]["median_pixels"]
    if any(
        abs(row["median_pixels"] / horizontal - 1) > 0.02 for row in directions.values()
    ):
        raise ValueError(
            "The candidate's spot grid does not support a ±2% isotropic probe"
        )
    return SPOT_PITCH_UM / horizontal, directions


def predicted_map_step(map_size, scales):
    steps = [
        step
        for step in (1, 2)
        if all(
            round(float(map_size.max() * step * scales[key])) == longest
            for key, longest in SPACERANGER_PREVIEW_MAXIMA.items()
        )
    ]
    if len(steps) != 1:
        raise ValueError(
            "Both Space Ranger scales must imply the same supported full-resolution map step"
        )
    return steps[0]


def spot_centers(spots, areas):
    anchors = {}
    for index, (spot, fractions) in enumerate(zip(spots, areas, strict=True)):
        if spot[1] != "1" or fractions[[4, 5]].sum() <= 0:
            continue
        anchors[f"S{index:05d}"] = {
            "center_fullres_xy": np.array([int(spot[5]) + 0.5, int(spot[4]) + 0.5]),
            "small_spot_group": "tumor_and_stroma"
            if fractions[0] > 0
            else "stroma_without_tumor",
        }
    if len({tuple(row["center_fullres_xy"]) for row in anchors.values()}) != len(
        anchors
    ):
        raise ValueError("Repeated published full-resolution centers")
    return anchors


def sample_areas(anchors, mpp, map_size, map_step, map_path, sampler, scratch):
    half_side = FOOTPRINT / (2 * map_step * mpp)
    boxes = {}
    for alias, anchor in anchors.items():
        center = anchor["center_fullres_xy"] / map_step
        low, high = center - half_side, center + half_side
        if np.all(low >= 0) and np.all(high <= map_size):
            boxes[alias] = np.r_[low, high]
    areas = {}
    box_rows = list(boxes.items())
    for offset in range(0, len(box_rows), SAMPLER_MAX_BOXES):
        chunk = box_rows[offset : offset + SAMPLER_MAX_BOXES]
        plan = scratch / "windows.txt"
        plan.write_text(
            f"{len(chunk)}\n"
            + "\n".join(" ".join(map(str, box)) for _, box in chunk)
            + "\n"
        )
        sampled = scratch / "fractions.csv"
        subprocess.run(
            [
                str(sampler),
                str(map_path),
                str(scratch / "palette.rgb"),
                str(scratch / "unused.index"),
                "1",
                "1",
                "--fractions",
                str(plan),
                str(sampled),
            ],
            check=True,
        )
        values = np.loadtxt(sampled, delimiter=",", ndmin=2)
        if (
            values.shape != (len(chunk), 5)
            or not np.isfinite(values).all()
            or np.any(values < 0)
            or not np.allclose(values.sum(axis=1), 1, atol=1e-10, rtol=0)
        ):
            raise ValueError(
                "Invalid exact area fractions from the original palette-map cells"
            )
        for (alias, _), row in zip(chunk, values, strict=True):
            areas[alias] = {label: float(row[code]) for label, code in LABELS.items()}
    return areas


def interval_group(inner, outer):
    smallest_to_largest_area = (SCALE_PROBES[0] / SCALE_PROBES[-1]) ** 2
    lower = {label: value * smallest_to_largest_area for label, value in inner.items()}
    upper = {label: value / smallest_to_largest_area for label, value in outer.items()}
    lower["in_situ"] = upper["in_situ"]
    low_group, _ = assign_group(lower)
    high_group, _ = assign_group(lower | {"tumor": upper["tumor"]})
    return low_group if low_group == high_group else None


def maximum_pair_count(rows, greedy_count):
    """Certify capped feasibility separately from the order-locked greedy matcher."""
    group_counts = Counter(row["group"] for row in rows.values())
    upper_pairs = min(MAX_PAIRS, *(group_counts[group] for group in GROUPS))
    if greedy_count == upper_pairs:
        return greedy_count
    usable = [row for row in rows.values() if row["group"] in GROUPS]
    points = np.array([row["center_um_xy"] for row in usable])
    limit = FOOTPRINT - COUNT_TOL
    conflicts = cKDTree(points).query_pairs(limit, p=np.inf, output_type="ndarray")
    conflicts = conflicts[
        np.max(np.abs(points[conflicts[:, 0]] - points[conflicts[:, 1]]), axis=1)
        < limit
    ]
    variable = np.arange(len(usable))
    matrix = coo_array(
        (
            np.r_[
                np.ones(conflicts.size),
                np.ones(len(usable)),
                [1 if row["group"] == GROUPS[0] else -1 for row in usable],
            ],
            (
                np.r_[
                    np.repeat(np.arange(len(conflicts)), 2),
                    np.repeat(len(conflicts), len(usable)),
                    np.repeat(len(conflicts) + 1, len(usable)),
                ],
                np.r_[conflicts.ravel(), variable, variable],
            ),
        ),
        shape=(len(conflicts) + 2, len(usable)),
    ).tocsc()
    solution = milp(
        -np.ones(len(usable)),
        integrality=np.ones(len(usable)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(
            matrix,
            np.r_[np.zeros(len(conflicts) + 1), 0],
            np.r_[np.ones(len(conflicts)), 2 * upper_pairs, 0],
        ),
        options={"mip_rel_gap": 0},
    )
    if not solution.success:
        raise RuntimeError(
            f"Could not certify field pairing feasibility: {solution.message}"
        )
    return round(-solution.fun / 2)


def score_geometry(anchors, mpp, native_size, areas, interval_outer=None):
    rows = {}
    small_stroma_tumor = 0
    for alias, anchor in anchors.items():
        center = anchor["center_fullres_xy"]
        context = box_for_um(center, mpp, CONTEXT)
        reason = None
        group = None
        if alias not in areas:
            reason = "map_footprint_incomplete"
        elif np.any(context[:2] < 0) or np.any(context[2:] > native_size):
            reason = "estimated_context_incomplete"
        else:
            if interval_outer is None:
                group, reason = assign_group(areas[alias])
            elif alias not in interval_outer:
                reason = "map_footprint_incomplete"
            else:
                group = interval_group(areas[alias], interval_outer[alias])
                reason = (
                    "interval_bounds_do_not_prove_stratum" if group is None else None
                )
        if (
            alias in areas
            and anchor["small_spot_group"] == "stroma_without_tumor"
            and areas[alias]["tumor"] > COUNT_TOL
        ):
            small_stroma_tumor += 1
        rows[alias] = {
            "group": group,
            "center_um_xy": (center * mpp).tolist(),
            "reason": reason,
        }
    pairs = choose_pairs(rows)
    return (
        {
            "eligible_counts": {
                group: sum(row["group"] == group for row in rows.values())
                for group in GROUPS
            },
            "ineligible_counts": dict(
                Counter(row["reason"] for row in rows.values() if row["reason"])
            ),
            "small_stroma_anchors_with_tumor_in_footprint": small_stroma_tumor
            if interval_outer is None
            else None,
            "e99_greedy_pair_count": len(pairs),
            "maximum_nonoverlap_pairs_capped_at_six": maximum_pair_count(
                rows, len(pairs)
            ),
            "e99_greedy_pair_center_distances_um": [
                row["center_distance_um"] for row in pairs
            ],
        },
        rows,
        pairs,
    )


def run(args):
    if re.fullmatch(r"ST[0-9]+", args.donor) is None:
        raise ValueError("Expected the published ST donor ID")
    receipts = list(zip(args.transfer_receipt, args.receipt_sha256, strict=True))
    hashes = verified_label_assets(args.assets, args.donor, receipts)
    map_path = args.assets / f"{args.donor}.png"
    map_size = np.asarray(png_geometry(map_path))
    spots, published = read_spots(args.assets)
    scales = json.loads((args.assets / AUX_NAMES[0]).read_bytes())
    map_step = predicted_map_step(map_size, scales)
    predicted_native_size = map_size * map_step
    mpp, pitch = nominal_mpp(spots)
    anchors = spot_centers(spots, published)
    if not anchors:
        raise ValueError("No in-tissue, author stroma-positive anchors")
    with TemporaryDirectory(prefix=".e100-label-", dir=args.output.parent) as directory:
        scratch = Path(directory)
        _, registration = palette_and_fractions(
            map_path,
            args.sampler.resolve(),
            scratch,
            (spots, published),
            map_size,
            predicted_native_size,
            scales,
            [],
        )
        measured = {
            factor: sample_areas(
                anchors,
                mpp * factor,
                map_size,
                map_step,
                map_path,
                args.sampler.resolve(),
                scratch,
            )
            for factor in SCALE_PROBES
        }
    scenarios = {
        str(factor): score_geometry(
            anchors, mpp * factor, predicted_native_size, measured[factor]
        )[0]
        for factor in SCALE_PROBES
    }
    stable, _, _ = score_geometry(
        anchors,
        mpp * SCALE_PROBES[0],
        predicted_native_size,
        measured[SCALE_PROBES[-1]],
        interval_outer=measured[SCALE_PROBES[0]],
    )
    summary = {
        "donor": args.donor,
        "status": "prospective_label_coverage_only",
        "source_transfer_receipts_sha256": args.receipt_sha256,
        "source_asset_sha256": hashes,
        "sampler_sha256": file_digest(args.sampler),
        "nominal_fullres_mpp_from_100um_adjacent_visium_spacing": mpp,
        "directional_pitch_checks": pitch,
        "working_geometry": registration,
        "presumed_fullres_size_xy": predicted_native_size.tolist(),
        "presumed_map_pixel_edge_step_fullres": [map_step, map_step],
        "published_preview_maxima_px": SPACERANGER_PREVIEW_MAXIMA,
        "published_anchor_counts": dict(
            Counter(row["small_spot_group"] for row in anchors.values())
        ),
        "score_square_um": FOOTPRINT,
        "estimated_context_square_um": CONTEXT,
        "mpp_multiplier_scenarios": scenarios,
        "guaranteed_across_entire_mpp_multiplier_interval": stable,
        "preferred_minimum_pairs": PREFERRED_PAIRS,
        "preferred_target_met_by_e99_greedy_pairs_at_every_probed_scale": all(
            result["e99_greedy_pair_count"] >= PREFERRED_PAIRS
            for result in scenarios.values()
        ),
        "native_geometry_or_mask_scores_used": False,
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", required=True)
    for name in ("assets", "sampler", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--transfer-receipt", type=Path, action="append", required=True)
    parser.add_argument("--receipt-sha256", action="append", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
