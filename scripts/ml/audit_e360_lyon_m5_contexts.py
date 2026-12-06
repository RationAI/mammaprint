"""Plan the exact registered M5 contexts and assemble admitted TIFF fragments."""

import argparse
import csv
import gzip
import json
import os
import struct
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from scripts.ml import audit_e347_lyon_m2_nominal_scale as native
from scripts.ml import audit_e348_lyon_m2_spot_scores as scoring
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
)


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "outputs/mask-error-driven-loop-20261205"
LOCK = REPORT / "e360-lyon-m5-context-lock.json"
LOCK_SHA = "9a0ad0e00f7e1437a832f10a571f1ab3725cf2a524c3b4ce97f9eb926c374cd2"
FIT = ("scout_fit", "fit_1", "fit_2")
HOLD = ("holdout_1", "holdout_2")
FIXED_FILES = {
    "e352_result": REPORT / "e352-lyon-m5-label-seal.json",
    "e353_structure": REPORT / "e353-lyon-m5-structural.json",
    "e354_scale": REPORT / "e354-lyon-scale-provenance.json",
    "e356_receipt": REPORT / "e356-lyon-m5-roi-scout.json",
}


def load_lock():
    lock = read(LOCK, LOCK_SHA)
    for key, module in (("e347_worker", native), ("e348_worker", scoring)):
        require(
            hash_file(Path(module.__file__)) == lock["pins"][key],
            "Shared scoring or assembly method changed",
        )
    return lock


def qualified_transform(registration, marks, protocol, pins):
    require(
        registration["experiment"] == "E359"
        and registration["phase"] == "verified_native_orientation_and_translation"
        and registration["native_axis_and_origin_verified"] is True
        and registration["physical_scanner_calibration_verified"] is False
        and registration["selection_sha256"] == pins["e356_receipt"]
        and registration["protocol_sha256"] == pins["e356_source_protocol"]
        and marks["experiment"] == "E356"
        and marks["phase"] == "planned_scout"
        and marks["analysis_center_hull_qualified"] is True,
        "Exact E359 qualified M5 confirmation is required before crop geometry",
    )
    datum = registration["native_xy_from_geo_fullres_col_row"]
    matrix = np.asarray(datum["matrix"], dtype=float)
    offset = scoring.vector(datum["offset_xy"], 2)
    matrix_index = registration["scout_best_matrix_index"]
    matrices = protocol["geometry"]["candidate_matrices_xy_order"]
    require(
        0 <= matrix_index < len(matrices)
        and np.array_equal(matrix, matrices[matrix_index])
        and np.array_equal(matrix @ matrix.T, np.eye(2)),
        "Verified M5 affine is outside the fixed-scale scout geometry",
    )
    scores = registration["scores_by_landmark"]
    residuals = registration["residuals_preview_equivalent_px"]
    require(
        set(scores) == set(residuals) == set(marks["landmarks"]) == set(FIT + HOLD),
        "The exact three fit and two held-out landmark roles changed",
    )
    translations = {
        role: scoring.vector(row["translation_xy_preview_equivalent"], 2)
        for role, row in scores.items()
    }
    translation = np.median([translations[role] for role in FIT], axis=0)
    thresholds = protocol["registration"]
    scale = protocol["source"]["geo_hires_scalef"]
    dest_center = (np.array(protocol["source"]["native_shape_xy"]) - 1) / 2
    preview_center = (np.array(marks["preview_shape_xy"]) - 1) / 2
    expected_offset = dest_center + (translation - matrix @ preview_center) / scale
    require(
        np.array_equal(
            translation, registration["fit_translation_xy_preview_equivalent"]
        )
        and np.allclose(offset, expected_offset, rtol=0, atol=scoring.TOL)
        and scores[FIT[0]]["interior_peak"] is True
        and scores[FIT[0]]["correlation"] >= thresholds["minimum_scout_correlation"]
        and scores[FIT[0]]["within_orientation_margin"]
        >= thresholds["minimum_scout_margin_over_next_position_outside_3_px_chebyshev"],
        "The scout and independent fit do not reconstruct the exact M5 transform",
    )
    for group, cap in (
        (FIT, "maximum_fit_residual_euclidean_preview_equivalent_px"),
        (HOLD, "maximum_each_holdout_residual_euclidean_preview_equivalent_px"),
    ):
        for role in group:
            recovered = float(np.linalg.norm(translations[role] - translation))
            require(
                abs(residuals[role] - recovered) <= scoring.TOL
                and recovered <= thresholds[cap]
                and scores[role]["interior_peak"] is True
                and scores[role]["correlation"]
                >= thresholds["minimum_other_landmark_correlation"],
                "A fixed landmark failed its exact fit or holdout gate",
            )
    require(
        scale == registration["geo_hires_scale"]
        and abs(
            max(residuals[role] for role in HOLD) / scale
            - registration["max_independent_holdout_residual_native_px"]
        )
        <= scoring.TOL,
        "Independent native residual receipt changed",
    )
    return matrix, offset, max(residuals.values()) / scale


def spot_positions(selection, path, matrix, offset):
    spots = (
        selection["exact_near_interface_spots"] + selection["separated_named_controls"]
    )
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    geo = {row[0]: tuple(map(int, row[1:])) for row in rows}
    require(
        len(geo) == len(rows) == 4992
        and len({s["barcode"] for s in spots}) == 4
        and [s["exact_author_name"] for s in spots] == ["Tumour Cells", "Fibrosis"] * 2,
        "Sealed M5 spot identity or order changed",
    )
    positions = []
    for spot in spots:
        tissue, row, col, row_px, col_px = geo[spot["barcode"]]
        require(
            tissue == 1 and [row, col] == spot["geo_array_xy"],
            "Sealed M5 endpoint differs from original GEO lattice",
        )
        positions.append((col_px, row_px))
    xy = np.asarray(positions, dtype=float)
    return xy @ matrix.T + offset + 0.5, xy


def tile_vectors(offset_path, count_path, verified):
    count = verified["tile_count"]
    vectors = []
    for path, tag in ((offset_path, "324"), (count_path, "325")):
        span = verified["first_ifd_tags"][tag]["declared_external_tag_value_range"]
        (receipt,) = [
            row
            for row in verified["ordered_structural_ranges"]
            if row["start"] == span["start"]
        ]
        require(
            span["bytes"] == receipt["bytes"] == 4 * count == path.stat().st_size
            and hash_file(path) == receipt["sha256"],
            "The exact E353 TIFF tile vector changed",
        )
        vectors.append(struct.unpack(f"<{count}I", path.read_bytes()))
    sizes = verified["raw_rgb_layout"]
    offsets, counts = vectors
    require(
        counts == (sizes["per_tile_bytes"],) * count
        and offsets == tuple(sizes["first"] + i * counts[0] for i in range(count))
        and offsets[-1] + counts[-1] == verified["first_ifd_offset"],
        "M5 TIFF storage no longer matches the original complete raw RGB layout",
    )
    return offsets, counts


def geometry_plan(source, spots, centers, landmarks, guard, offsets, counts, lock):
    hull = ConvexHull(landmarks)
    face, intercept = hull.equations[:, :2], hull.equations[:, 2]
    require(
        np.max(centers @ face.T + intercept) < 0,
        "A frozen center escapes the verified M5 landmark hull",
    )
    hypotheses = [
        {"id": name, "multiplier": factor, "mpp_nominal": mpp}
        for name, factor, mpp in zip(
            scoring.SCALES, lock["multipliers"], lock["nominal_mpp"], strict=True
        )
    ]
    contexts = {}
    all_parts = []
    for name, center in zip(native.CONTEXT_IDS, centers, strict=True):
        variants = []
        for h in hypotheses:
            mpp = h["mpp_nominal"]
            lo, hi = scoring.edges(center, mpp)
            box = scoring.outward(lo, hi)
            require(
                np.all(box[:2] >= 0) and np.all(box[2:] <= source["native_shape_xy"]),
                "A whole frozen RGB context exceeds the exact M5 TIFF",
            )
            corners = np.array(list(product(*zip(box[:2], box[2:], strict=True))))
            variants.append(
                {
                    "hypothesis_id": h["id"],
                    "mpp_nominal": mpp,
                    "continuous_bounds_xyxy": np.r_[lo, hi].tolist(),
                    "outward_bounds_xyxy": box.tolist(),
                    "shape_xy": (box[2:] - box[:2]).tolist(),
                    "minimum_hull_signed_native_px": float(
                        np.min(-(corners @ face.T + intercept))
                    ),
                    "within_tiff": True,
                }
            )
        maximum = variants[0]["outward_bounds_xyxy"]
        parts = list(native.context_fragments(maximum, source, offsets, counts))
        contexts[name] = {
            "center_tiff_edge_xy": center.tolist(),
            "maximum_bounds_xyxy": maximum,
            "variants": variants,
            "fragments": parts,
        }
        all_parts.extend(parts)
    support = {}
    primary = lock["primary_diameter_um"] / 2
    optional = lock["secondary_diameter_native_px"] / 2
    primary_ok = author_ok = True
    for name, point in zip(native.SPOT_IDS, spots, strict=True):
        parent = scoring.SPOT_CONTEXT[name]
        max_axis = float(
            np.max(np.abs(point - contexts[parent]["center_tiff_edge_xy"]))
        )
        margin = float(np.min(-(point @ face.T + intercept)))
        variants = []
        for h in hypotheses:
            mpp = h["mpp_nominal"]
            radius = primary / mpp
            native_margin = margin - radius - guard
            core_margin = scoring.CORE_HALF_UM - max_axis * mpp - primary
            primary_ok &= min(native_margin, core_margin) >= 0
            variants.append(
                {
                    "hypothesis_id": h["id"],
                    "radius_native_px": radius,
                    "disk_margin_with_guard_native_px": native_margin,
                    "core_margin_nominal_um": core_margin,
                }
            )
        optional_margin = margin - optional - guard
        optional_core = (
            scoring.CORE_HALF_UM - (max_axis + optional) * hypotheses[-1]["mpp_nominal"]
        )
        author_ok &= min(optional_margin, optional_core) >= 0
        support[name] = {
            "context_id": parent,
            "center_tiff_edge_xy": point.tolist(),
            "disk_center_hull_margin_native_px": margin,
            "variants": variants,
            "author_pixel_disk_margin_with_guard_native_px": optional_margin,
            "author_pixel_disk_min_core_margin_nominal_um": optional_core,
        }
    ranges = native.merge_fragments(all_parts) if primary_ok else []
    for row in ranges:
        row["file"] = row["file"].replace("m2-", "m5-", 1)
    geometry = {
        "experiment": "E360",
        "lock_sha256": LOCK_SHA,
        "source": source,
        "native_reads_qualified": primary_ok,
        "optional_author_px_disk_qualified": author_ok,
        "native_fit_residual_guard_px": guard,
        "mpp_hypotheses": hypotheses,
        "contexts": contexts,
        "spots": support,
        "ranges": ranges,
        "native_range_count": len(ranges),
        "native_bytes": sum(r["bytes"] for r in ranges),
        "unmerged_bytes": sum(p["stop"] - p["start"] for p in all_parts),
        "native_bytes_read": 0,
    }
    if primary_ok:
        scoring.validate_geometry(
            geometry, lock, experiment="E360", geometry_lock_sha256=LOCK_SHA
        )
    return geometry


def plan(args, lock):
    pins = lock["pins"]
    original = {key: read(path, pins[key]) for key, path in FIXED_FILES.items()}
    source_protocol = scoring.private_read(
        args.source_protocol, pins["e356_source_protocol"]
    )
    marks = scoring.private_read(args.landmarks, pins["e356_receipt"])
    registration = scoring.private_read(args.registration, pins["e359_registration"])
    matrix, offset, guard = qualified_transform(
        registration, marks, source_protocol, pins
    )
    source = source_protocol["source"]
    structure = original["e353_structure"]["native_tiff"]
    asset = original["e352_result"]["exact_asset"]
    author_scale = original["e354_scale"]["captures"]["M5"]
    median = author_scale["on_tissue_positions"][
        "nominal_um_per_geo_pixel_from_direction_medians"
    ]
    require(
        source["native_url"] == asset["url"] == structure["url"]
        and source["native_bytes"] == asset["bytes"] == structure["compressed_bytes"]
        and source["archive_md5"]
        == asset["publisher_md5"]
        == structure["publisher_md5"]
        and source["native_shape_xy"] == structure["native_dims_xy"]
        and [source["native_tile_columns"], source["native_tile_rows"]]
        == structure["tile_grid_count_xy"]
        and [source["native_tile_side"]] * 2 == structure["tile_dims_xy"]
        and source["native_first_payload_byte"] == structure["raw_rgb_layout"]["first"]
        and source["native_bytes_per_stored_row"]
        == structure["raw_rgb_layout"]["per_stored_row_bytes"]
        and source["native_last_payload_byte_inclusive"] + 1
        == structure["first_ifd_offset"]
        and source["geo_hires_scalef"]
        == author_scale["display_support"]["space_ranger_values"]["tissue_hires_scalef"]
        and lock["secondary_diameter_native_px"]
        == author_scale["display_support"]["space_ranger_values"][
            "spot_diameter_fullres"
        ]
        and [median * x for x in lock["multipliers"]] == lock["nominal_mpp"]
        and lock["context_side_nominal_um"] == scoring.CONTEXT_UM,
        "Exact native asset or fixed nominal scoring scale changed",
    )
    selection = scoring.private_read(args.roles, pins["e352_roles"])
    require(
        selection["experiment"] == "E352"
        and selection["asset"] == asset
        and hash_file(args.positions) == pins["m5_original_geo_positions"],
        "Exact E352 spot or GEO position provenance changed",
    )
    spots, geo = spot_positions(selection, args.positions, matrix, offset)
    centers = np.vstack(((spots[0] + spots[1]) / 2, spots[2:]))
    geo_centers = np.vstack(((geo[0] + geo[1]) / 2, geo[2:]))
    scale = source["geo_hires_scalef"]
    receipt = original["e356_receipt"]
    require(
        receipt["analysis_center_hull_qualified"] is True
        and receipt["landmarks"] == marks["landmarks"]
        and np.allclose(
            geo_centers * scale,
            receipt["exact_analysis_center_preview_xy"],
            rtol=0,
            atol=scoring.TOL,
        ),
        "Original M5 analysis centers do not match exact E356 support",
    )
    anchors = np.asarray([marks["landmarks"][role]["xy"] for role in FIT + HOLD])
    landmarks_tiff = anchors @ matrix.T / scale + offset + 0.5
    offsets, counts = tile_vectors(args.offsets, args.counts, structure)
    geometry = geometry_plan(
        source, spots, centers, landmarks_tiff, guard, offsets, counts, lock
    )
    return geometry | {
        "e359_native_registration_sha256": pins["e359_registration"],
        "e356_selection_sha256": pins["e356_receipt"],
    }


def assemble(args, lock):
    geometry = scoring.private_read(args.plan, args.plan_sha)
    scoring.validate_geometry(
        geometry, lock, experiment="E360", geometry_lock_sha256=LOCK_SHA
    )
    receipt = scoring.private_read(args.receipt, args.receipt_sha256)
    source = geometry["source"]
    require(
        receipt["geometry_sha256"] == args.plan_sha
        and receipt["source_size"] == source["native_bytes"]
        and receipt["source_url"] == source["native_url"]
        and receipt["source_publisher_md5"] == source["archive_md5"]
        and receipt["body_bytes"] == geometry["native_bytes"],
        "Accepted HTTP 206 receipt belongs to a different source or scope",
    )
    for row in geometry["ranges"]:
        path = args.receipt.parent / row["file"]
        require(
            path.is_file()
            and not path.is_symlink()
            and (path.stat().st_mode & 0o077) == 0,
            "Native fragments must be owner-only original local files",
        )
    native.assemble(args, experiment="E360")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    planner = modes.add_parser("plan")
    for name in (
        "roles",
        "positions",
        "landmarks",
        "source-protocol",
        "registration",
        "offsets",
        "counts",
        "output",
    ):
        planner.add_argument(f"--{name}", type=Path, required=True)
    assembler = modes.add_parser("assemble")
    for name in ("plan", "receipt", "output-dir"):
        assembler.add_argument(f"--{name}", type=Path, required=True)
    assembler.add_argument("--plan-sha", required=True)
    assembler.add_argument("--receipt-sha256", required=True)
    args = parser.parse_args()
    lock = load_lock()
    if args.command == "plan":
        geometry = plan(args, lock)
        with args.output.open("x") as out:
            json.dump(geometry, out, indent=2, allow_nan=False)
            out.write("\n")
    else:
        assemble(args, lock)


if __name__ == "__main__":
    main()
