"""Find matched 2 mm fields using only sealed original geometry and mask overlaps."""

import argparse
import json
import os
import stat
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from scripts.ml.audit_e258_contiguous_adverse_layout import (
    FOOTPRINT,
    GEOMETRY_TOL,
    Lattice,
)
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys


WIDTH_UM = 2000
LOCK_SHA = "9c87d8a1e5857e3bd9524fcc95f5d7e5a141d2427f8ba1c86df224bc59ca1e61"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, digest, private=False):
    if private:
        metadata = path.lstat()
        check(
            stat.S_ISREG(metadata.st_mode)
            and stat.S_IMODE(metadata.st_mode) == 0o600
            and metadata.st_uid == os.getuid(),
            "Expected an owner-only input file",
        )
    payload = path.read_bytes()
    check(sha256(payload).hexdigest() == digest, "Input digest mismatch")
    return payload


def histogram(lattice, lo, hi, scores, ends, eligible):
    bin_index = np.searchsorted(
        np.asarray(ends, dtype=scores.dtype), scores, side="left"
    )
    return np.stack(
        [
            lattice.sum_in(lattice.prefix(eligible & (bin_index == i)), lo, hi)
            for i in range(len(ends))
        ],
        axis=1,
    ).astype(np.int64)


def choose_pair(lattice, centers, n, high, low, tissue_hist, cancer_hist):
    well_supported = (n >= 12) & (2 * high >= n)
    targets = np.flatnonzero(well_supported & (2 * low >= high))
    comparators = np.flatnonzero(well_supported & (4 * (high - low) >= 3 * high))
    snapshot = {
        "complete_nonempty_candidate_squares": len(n),
        "minimum_original_tile_support_fields": int(np.count_nonzero(n >= 12)),
        "high_cancer_support_fields": int(well_supported.sum()),
        "target_role_fields": len(targets),
        "comparator_role_fields": len(comparators),
        "same_dose_pairs": 0,
        "same_dose_nonoverlapping_pairs": 0,
        "also_tissue_matched_pairs": 0,
        "also_cancer_fraction_matched_pairs": 0,
        "fully_matched_pairs": 0,
    }
    by_count = {
        count: comparators[n[comparators] == count]
        for count in np.unique(n[comparators])
    }
    ranked = None
    selected = None
    for target in targets:
        same_count = by_count.get(n[target], np.empty(0, dtype=np.int64))
        snapshot["same_dose_pairs"] += len(same_count)
        displacements = (
            lattice.centers_um[centers[same_count]]
            - lattice.centers_um[centers[target]]
        )
        disjoint = np.any(np.abs(displacements) >= WIDTH_UM - GEOMETRY_TOL, axis=1)
        pool = same_count[disjoint]
        snapshot["same_dose_nonoverlapping_pairs"] += len(pool)
        tissue_difference = np.abs(tissue_hist[pool] - tissue_hist[target]).sum(axis=1)
        tissue_ok = 5 * tissue_difference <= n[target]
        pool = pool[tissue_ok]
        tissue_difference = tissue_difference[tissue_ok]
        snapshot["also_tissue_matched_pairs"] += len(pool)
        high_difference = np.abs(high[pool] - high[target])
        high_ok = 20 * high_difference <= n[target]
        pool = pool[high_ok]
        tissue_difference = tissue_difference[high_ok]
        high_difference = high_difference[high_ok]
        snapshot["also_cancer_fraction_matched_pairs"] += len(pool)
        cancer_difference = np.abs(
            cancer_hist[pool] * high[target] - cancer_hist[target] * high[pool, None]
        ).sum(axis=1)
        shared = high[pool] * high[target]
        keep = 5 * cancer_difference <= shared
        snapshot["fully_matched_pairs"] += int(keep.sum())
        for comparator, tissue_diff, high_diff, cancer_diff, divisor in zip(
            pool[keep],
            tissue_difference[keep],
            high_difference[keep],
            cancer_difference[keep],
            shared[keep],
            strict=True,
        ):
            difference = (
                lattice.centers_um[centers[comparator]]
                - lattice.centers_um[centers[target]]
            )
            rank = (
                -Fraction(int(low[target]), int(high[target])),
                -int(low[target]),
                Fraction(int(tissue_diff), 2 * int(n[target])),
                Fraction(int(high_diff), int(n[target])),
                Fraction(int(cancer_diff), 2 * int(divisor)),
                -Fraction(
                    int(high[comparator] - low[comparator]), int(high[comparator])
                ),
                float(difference @ difference),
                int(centers[target]),
                int(centers[comparator]),
            )
            if ranked is None or rank < ranked:
                ranked = rank
                selected = (target, comparator)
    return snapshot, selected, ranked


def select_fields(xy, mpp, tissue, masks):
    lattice = Lattice(xy, mpp)
    candidates = lattice.candidates(WIDTH_UM)
    if candidates is None:
        empty = np.empty(0, dtype=np.int64)
        hist = np.empty((0, 4), dtype=np.int64)
        coverage, _, _ = choose_pair(lattice, empty, empty, empty, empty, hist, hist)
        return coverage, None, None
    centers, lo, hi, n = candidates
    epi, cancer = masks.T
    high_cancer = cancer > 0.90
    low_epithelial = epi <= 0.50
    high = lattice.sum_in(lattice.prefix(high_cancer), lo, hi).astype(np.int64)
    low = lattice.sum_in(lattice.prefix(high_cancer & low_epithelial), lo, hi).astype(
        np.int64
    )
    tissue_hist = histogram(
        lattice, lo, hi, tissue, (0.35, 0.45, 0.50, 1.0), np.ones(len(xy), bool)
    )
    cancer_hist = histogram(
        lattice, lo, hi, cancer, (0.925, 0.95, 0.975, 1.0), high_cancer
    )
    check(
        np.array_equal(tissue_hist.sum(axis=1), n)
        and np.array_equal(cancer_hist.sum(axis=1), high),
        "Field band counts do not conserve original dose",
    )
    coverage, selected, rank = choose_pair(
        lattice, centers, n, high, low, tissue_hist, cancer_hist
    )
    if selected is None:
        return coverage, None, None
    fields = []
    for role, i in zip(
        ("low_epithelial_target", "high_epithelial_comparator"), selected, strict=True
    ):
        location = centers[i]
        membership = lattice.direct_membership(location, WIDTH_UM)
        check(
            int(membership.sum()) == n[i]
            and int((membership & high_cancer).sum()) == high[i]
            and int((membership & high_cancer & low_epithelial).sum()) == low[i],
            "Direct original footprint membership disagrees with prefix counts",
        )
        center = xy[location].astype(float) + FOOTPRINT / 2
        half = WIDTH_UM / 2 / mpp
        bounds = np.r_[center - half, center + half]
        request = np.r_[np.floor(bounds[:2]), np.ceil(bounds[2:])].astype(int)
        fields.append(
            {
                "role": role,
                "matched_tile_count": int(n[i]),
                "high_cancer_count": int(high[i]),
                "low_epithelial_high_cancer_count": int(low[i]),
                "tissue_band_counts": tissue_hist[i].tolist(),
                "high_cancer_bin_counts": cancer_hist[i].tolist(),
                "protected_native_l2_center_xy": center.tolist(),
                "protected_native_l2_continuous_bounds_xyxy": bounds.tolist(),
                "protected_native_l2_outward_request_xyxy": request.tolist(),
                "registered_companion_anchor": {
                    "pyramid_level": 0,
                    "size_xy": [512, 512],
                    "center_source": "Transform the protected L2 center through independently verified native L0 registration.",
                    "minimum_correlation": 0.90,
                    "maximum_shift_l2_px": 2,
                },
            }
        )
    quality = {
        "tile_count_each": int(n[selected[0]]),
        "target_low_epithelial_fraction_of_high_cancer": float(-rank[0]),
        "comparator_high_epithelial_fraction_of_high_cancer": float(-rank[5]),
        "target_high_cancer_fraction": float(high[selected[0]] / n[selected[0]]),
        "comparator_high_cancer_fraction": float(high[selected[1]] / n[selected[1]]),
        "original_tissue_total_variation": float(rank[2]),
        "absolute_high_cancer_fraction_difference": float(rank[3]),
        "high_cancer_bin_total_variation": float(rank[4]),
    }
    return coverage, quality, fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "geometry",
        "requests",
        "e295-receipt",
        "private-output",
        "public-output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    inputs = parser.parse_args()
    lock = json.loads(pinned(inputs.lock, LOCK_SHA))
    pins = lock["inputs_sha256"]
    requests = json.loads(
        pinned(inputs.requests, pins["E295_original_requests"], private=True)
    )
    previous = json.loads(pinned(inputs.e295_receipt, pins["E295_public_receipt"]))
    geometry = pinned(inputs.geometry, pins["E295_original_geometry"], private=True)
    parent = inputs.private_output.parent
    check(
        parent.is_dir()
        and not parent.is_symlink()
        and stat.S_IMODE(parent.stat().st_mode) == 0o700
        and parent.stat().st_uid == os.getuid(),
        "Private output must be written under a mode-0700 directory",
    )
    check(
        not inputs.private_output.exists() and not inputs.public_output.exists(),
        "Output files must be new",
    )
    check(
        requests["private_geometry_sha256"] == pins["E295_original_geometry"]
        and len(requests["requests"]) == len(previous["coverage"]) == 2,
        "The original two-control geometry and requests disagree",
    )
    public_rows, private_rows = [], []
    with np.load(BytesIO(geometry), allow_pickle=False) as archive:
        for index, (request, prior) in enumerate(
            zip(requests["requests"], previous["coverage"], strict=True), start=1
        ):
            alias = request["opaque_geometry_alias"]
            xy, mpp, tissue, masks = (
                archive[f"{alias}_{key}"]
                for key in ("xy", "mpp", "original_tissue_overlap", "production_masks")
            )
            size = request["expected_original_embedding_rows"]
            coordinate = coordinate_digest(native_keys(xy))
            check(
                request["anchor"] == prior["anchor"]
                and len(xy)
                == size
                == prior["original_coordinate_rows"]
                == prior["tiles_with_both_original_production_masks"]
                and coordinate == request["coordinate_digest"]
                and tissue.shape == (size,)
                and masks.shape == (size, 2)
                and mpp.shape == (2,)
                and np.all(np.isfinite(mpp) & (mpp > 0))
                and np.all(np.isfinite(tissue) & (tissue >= 0) & (tissue <= 1))
                and np.all(np.isfinite(masks) & (masks >= 0) & (masks <= 1)),
                "Sealed original input coverage or registration changed",
            )
            support, quality, fields = select_fields(xy, mpp, tissue, masks)
            public_rows.append({"candidate_support": support, "match_quality": quality})
            if fields is not None:
                private_rows.append(
                    {
                        "control_slot": index,
                        "private_original_wsi_locator": request[
                            "private_original_wsi_path_for_optional_later_pixel_review"
                        ],
                        "original_tile_coordinate_digest": coordinate,
                        "original_l2_mpp_xy": mpp.tolist(),
                        "fields": fields,
                    }
                )
    private_payload = {
        "experiment": "E300",
        "lock_sha256": LOCK_SHA,
        "source_pins": pins,
        "not_an_acquisition_authorization": True,
        "readiness_conditions": "Verify source identity, actual WSI bounds, native L0/L2 calibration and centered 512 px anchor before any separately authorized exact crop request.",
        "matched_control_requests": private_rows,
    }
    out = inputs.private_output
    with open(
        out, "x", opener=lambda path, flags: os.open(path, flags, 0o600)
    ) as stream:
        json.dump(private_payload, stream, sort_keys=True, indent=2)
        stream.write("\n")
    aggregate = {
        "experiment": "E300",
        "lock_sha256": LOCK_SHA,
        "verified_original_rows": sum(
            row["expected_original_embedding_rows"] for row in requests["requests"]
        ),
        "scope": {
            "controls": 2,
            "field_width_um": WIDTH_UM,
            "percent_marker_thresholds_as_original": [50, 90],
        },
        "controls_with_match": len(private_rows),
        "controls_abstained": 2 - len(private_rows),
        "matched_fields": 2 * len(private_rows),
        "registered_companion_anchors": 2 * len(private_rows),
        "matching_coverage": sorted(
            public_rows, key=lambda row: json.dumps(row, sort_keys=True)
        ),
        "owner_private_request_sha256": sha256(out.read_bytes()).hexdigest(),
        "image_or_embedding_bodies_read": 0,
        "new_score_evaluations": 0,
    }
    with inputs.public_output.open("x") as stream:
        json.dump(aggregate, stream, sort_keys=True, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
