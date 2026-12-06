"""Verify fixed BEETLE patch geometry using cached metadata receipts only."""

import argparse
import hashlib
import json
import math
import os
from fractions import Fraction
from pathlib import Path


LOCK_SHA = "88f57ffed95956dfcc00c771c31008211d5b655ff3b7285e206b261ed525901d"
PATCH = 448
CORE = 256
TER_CELLS = (4096, 3286)
TER_PITCH = Fraction(254, 1000)
LYON_ROLES = ("tumor_control", "fibrous_control")
LYON_SCALES = ("minus2", "base", "plus2")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_metadata(path, digest, *, private=False):
    require(not path.is_symlink() and path.suffix == ".json" and path.is_file()
            and (not private or path.stat().st_mode & 0o077 == 0),
            "Expected a cached, pinned JSON receipt")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"Cached receipt digest changed for {path.name}")
    return json.loads(raw)


def exists_without_opening(path, *, private=True):
    item = path.stat(follow_symlinks=False)
    require(not path.is_symlink() and path.is_file() and item.st_size > 0
            and (not private or item.st_mode & 0o077 == 0), "Expected an available cached asset path")


def ternopil(args, pins, docs):
    aggregate, geometry, native = docs["e407"], docs["e407_lock"], docs["e399"]
    cases = sorted(pins["e407_per_field_same_primary_and_repeat"])
    require(
        geometry["nominal_native_pitch_quanta"] == 254 and geometry["coordinate_unit_um"] == 0.001
        and geometry["parent_side_quanta"] == 512000 and geometry["center_core_side_quanta"] == CORE * 1000
        and tuple(geometry["native_dimensions_xy"]) == tuple(native["native_rgb_and_mask_dimensions_xy"]) == TER_CELLS
        and native["verified_field_count"] == native["verified_original_normalized_mask_pixel_parity_count"] == 4
        and native["independent_exact_rgb_versus_blind_png_count"] == 4
        and docs["e407_verification"]["exact_core_area_rasters_checked"] == 36
        and docs["e407_verification"]["exact_complete_component_area_arrays_checked"] == 433
        and docs["e416"]["exact_two_raw_cpu_replays_byte_identical"]
        and docs["e419"]["e416_public_readout_sha256"] == "3fcf9fe99e4239f33f6a55f96d9eb2483d6e6f72c1f16d8e36f87a9aead8a2b1",
        "Expected the original exact paired grid and E407/E416/E419 support",
    )
    owner = load_metadata(args.e399_join, pins["e399_join"], private=True)
    by_case = {row["case"]: row for row in owner}
    require(sorted(by_case) == cases == sorted(aggregate["cases"])
            and set(cases) == set(docs["e397"]["provisional_candidate_order"]),
            "Frozen Ternopil public roster or paired receipt differs")
    min_margin = Fraction(10**9)
    extents = set()
    coverage = {}
    for case in cases:
        expected = pins["e407_per_field_same_primary_and_repeat"][case]
        ref = load_metadata(args.e407_first / f"{case}.json", expected, private=True)
        repeat = load_metadata(args.e407_repeat / f"{case}.json", expected, private=True)
        require(ref == repeat and ref["case"] == case and ref["coordinate_unit_um"] == 0.001
                and ref["normalized_native_mask_sha256"] == by_case[case]["normalized_mask_sha256"]
                and len(ref["full_core_arrays_row_major"]) == 9
                and len(ref["center_core_bounds_xyxy_quanta_row_major"]) == 9
                and ref["fraction_denominator_per_1um_cell"] == 1000000,
                "The repeated E407 exact reference manifest differs")
        exists_without_opening(Path(by_case[case]["source_he"]))
        exists_without_opening(Path(by_case[case]["normalized_mask"]))
        exists_without_opening(args.e407_first / ref["exact_area_archive"])
        exists_without_opening(args.e407_repeat / repeat["exact_area_archive"])
        for box in ref["center_core_bounds_xyxy_quanta_row_major"]:
            require(all(box[i + 2] - box[i] == 256000 for i in range(2)), "Original core dimensions changed")
            half = Fraction(PATCH, 2)
            center = tuple(Fraction(box[i] + box[i + 2], 2000) for i in range(2))
            for middle, dim in zip(center, TER_CELLS, strict=True):
                low, high = (middle - half) / TER_PITCH, (middle + half) / TER_PITCH
                span = math.ceil(high) - math.floor(low)
                require(0 <= low < high <= dim and high - low == Fraction(PATCH, 1) / TER_PITCH,
                        "A fixed Ternopil BEETLE patch crosses the registered field")
                min_margin = min(min_margin, low, dim - high)
                extents.add(span)
        prior = aggregate["cases"][case]
        cores = prior["complete_in_fixed_core_deduplicated"]
        require(len(ref["component_reference_arrays"]) == cores["components"]
                and sum(row["native_component_positive_cells"] for row in ref["component_reference_arrays"])
                == cores["native_cells"],
                "Exact complete component area metadata disagrees with E407 aggregate")
        coverage[case] = {
            "planned_448_patch_slots": 9,
            "covered_union_area_quanta2": prior["fixed_union_covered_mask_area_quanta2"],
            "geometrically_uncovered_positive_area_quanta2": prior["fixed_union_uncovered_mask_area_quanta2"],
            "total_author_positive_area_quanta2": prior["total_mask_area_quanta2"],
            "deduplicated_complete_components": cores["components"],
            "deduplicated_complete_component_native_positive_cells": cores["native_cells"],
        }
    count = sum(row["deduplicated_complete_components"] for row in coverage.values())
    native_cells = sum(row["deduplicated_complete_component_native_positive_cells"] for row in coverage.values())
    require(count == 433 and native_cells == 2698421, "Complete component denominator changed")
    covered = sum(row["covered_union_area_quanta2"] for row in coverage.values())
    total = sum(row["total_author_positive_area_quanta2"] for row in coverage.values())
    require(sum(row["geometrically_uncovered_positive_area_quanta2"] for row in coverage.values()) == total - covered,
            "Positive native union area does not close")
    return {
        "fields": 4, "intact_448_patch_slots": 36,
        "expected_missing_contexts_from_geometry": 0,
        "native_outward_patch_axis_sizes_px": sorted(extents),
        "minimum_context_margin_nominal_um": float(min_margin * TER_PITCH),
        "source_native_reported_pitch_um_per_px": float(TER_PITCH),
        "central_output_core_xy_half_open": [96, 96, 352, 352],
        "field_positive_geometry": coverage,
        "fixed_positive_union_pct_of_author_positive_area": 100 * covered / total,
        "total_author_positive_area_mm2": total / 10**12,
        "fixed_positive_union_covered_area_mm2": covered / 10**12,
        "outside_fixed_core_union_author_positive_area_mm2": (total - covered) / 10**12,
        "deduplicated_433_component_positive_area_mm2": float(TER_PITCH**2 * native_cells / 10**6),
        "image_mask_pixel_grid_coincident": True,
        "independent_anatomical_landmark_alignment_verified": False,
        "independent_physical_scanner_pitch_remeasurement_verified": False,
    }


def lyon(args, pins, docs):
    expected = pins["e347_geometry_same_primary_and_repeat"]
    geom = load_metadata(args.e347_geometry, expected, private=True)
    repeat = load_metadata(args.e347_repeat, expected, private=True)
    crop = load_metadata(args.e347_crop_manifest, pins["e347_crop_manifest"], private=True)
    source, quality = docs["e347"], docs["e347_quality"]
    require(
        geom == repeat and geom["native_reads_qualified"] and geom["native_bytes_read"] == 0
        and crop["geometry_sha256"] == source["verification"]["geometry_sha256"] == expected
        and docs["e348_lock"]["e347_exact_crop_manifest_sha256"] == pins["e347_crop_manifest"]
        and crop["transport_receipt_sha256"] == source["verification"]["transport_sha256"]
        and source["verification"]["all_phase_1_context_pixels_match_exact_raw"]
        and quality["registered_reviewed_contexts"] == quality["accepted_contexts"] == 3
        and quality["abstentions"] == 0 and docs["e346"]["confirmation"]["native_axis_and_origin_verified"]
        and source["scored_disk_geometries_fully_inside_verified_hull"]
        and not source["mpp_is_exact_scanner_measurement"]
        and not docs["e346"]["confirmation"]["physical_scanner_calibration_verified"]
        and docs["e341"]["selected_controls_opposite_named_spots_2_pitches"] == [0, 0],
        "Expected fixed locally registered, gradable M2 spots with nominal pitch hypotheses",
    )
    slots = {}
    for role in LYON_ROLES:
        cached = crop["contexts"][role]
        context, spot = geom["contexts"][role], geom["spots"][role]
        origin = context["center_tiff_edge_xy"]
        require(origin == spot["center_tiff_edge_xy"]
                and cached["maximum_bounds_xyxy"] == context["maximum_bounds_xyxy"]
                and cached["native_tile_row_registration_verified"], "Frozen M2 center and source extent differ")
        exists_without_opening(args.e347_crop_manifest.parent / cached["native_context_png"])
        rows = {}
        for scale, prior in zip(LYON_SCALES, source["mpp_hypotheses"], strict=True):
            require(prior["id"] == scale and prior in geom["mpp_hypotheses"], "Cached M2 hypothesis differs")
            pitch = Fraction(str(prior["mpp_nominal"]))
            half = Fraction(PATCH, 2) / pitch
            spans = []
            margins = []
            for i, center in enumerate(origin):
                c = Fraction(str(center))
                lo, hi = math.floor(c - half), math.ceil(c + half)
                left, right = cached["maximum_bounds_xyxy"][i], cached["maximum_bounds_xyxy"][i + 2]
                require(left <= lo < hi <= right, "The 448 µm nominal crop leaves its exact cached native context")
                spans.append(hi - lo)
                margins.extend((lo - left, right - hi))
            source_spot = source["spot_bounds"][role]
            (disk,) = [row for row in source_spot["variants"] if row["hypothesis_id"] == scale]
            require(disk["disk_margin_with_guard_native_px"] > 0 and disk["core_margin_nominal_um"] > 0
                    and source_spot["author_pixel_disk_margin_with_guard_native_px"] > 0
                    and source_spot["author_pixel_disk_min_core_margin_nominal_um"] > 0,
                    "One of the inherited primary/author-native spot disks lost registration support")
            center_margin = spot["disk_center_hull_margin_native_px"] - source["registration_guard_native_px"]
            low_bound, upper_bound = center_margin - math.sqrt(2) * float(half), center_margin - float(half)
            hull = "fully_inside" if low_bound > 0 else "context_extends_outside" if upper_bound < 0 else "unresolved"
            rows[scale] = {
                "native_outward_448_nominal_patch_xy": spans,
                "minimum_cached_context_margin_native_px": min(margins),
                "nominal_55um_disk_margin_inside_registered_hull_with_guard_native_px":
                    disk["disk_margin_with_guard_native_px"],
                "nominal_context_relation_to_landmark_hull_from_bounds": hull,
            }
        slots[role] = rows
    require(sum(map(len, slots.values())) == 6, "Expected two original spots at three scale hypotheses")
    return {
        "role_pairs": 1, "independent_captures": 1, "patch_slots": 6,
        "frozen_separated_spot_roles": ["Tumour Cells", "Fibrosis"],
        "nominal_native_pitch_hypotheses_um_per_px": source["mpp_hypotheses"],
        "expected_missing_contexts_from_geometry": 0,
        "independently_registered_local_landmarks_and_two_holdouts": True,
        "absolute_scanner_calibration_verified": False,
        "nominal_disk_diameter_um": 55,
        "separate_native_author_disk_diameter_px": 200.46125358721372,
        "acceptance_from_cached_blinded_context_review": [3, 3],
        "local_registration_guard_native_px": source["registration_guard_native_px"],
        "roi_scale_geometry": slots,
    }


def resources(docs):
    contract = docs["e427"]["author_loader"]
    require(
        contract["input_output_patch_px"] == [448, 448] and contract["stride_px"] == [224, 224]
        and contract["input_output_save_pitch_um_per_px"] == 1.0 and contract["ignore_index"] == 0
        and contract["source_output_class_order"] ==
            ["Unknown", "Other", "Non_invasive_epithelium", "Invasive_epithelium", "Necrosis"]
        and docs["e431"]["no_learned_checkpoint_or_project_data_opened"]
        and docs["e432_lock"]["source_pins"]["e431_exact_cpu_receipt_sha256"] ==
            "8e9facfa9f9ec96ee5de2af7a9cbe7d560f52a8aed7120ba5d5fe2b4db01c4b6",
        "E427 author contract or E431/E432 lineage changed",
    )
    runs = docs["e431"]["independent_processes"]
    times = [r[k] for r in runs for k in ("first_cpu_batch_seconds", "repeat_cpu_batch_seconds")]
    peak = max(r["process_peak_rss_bytes"] for r in runs)
    checkpoint = docs["e427"]["publisher"]["artifact_exact_bytes"]
    require(checkpoint == docs["e432_lock"]["artifact"]["artifact_exact_bytes"], "Checkpoint contract changed")
    slots = {"ternopil_positive": 36, "lyon_separated_spots_three_scales": 6, "combined": 42}
    return {
        "checkpoint_bytes_pending_compatibility": checkpoint,
        "synthetic_batch_one_patch_seconds_min_max": [min(times), max(times)],
        "synthetic_cpu_peak_rss_bytes_max": peak,
        "future_bounds_exclude_revision_and_learned_checkpoint_loading_overhead": True,
        "slot_counts": slots,
        "nominal_forward_only_seconds_one_pass_estimate": {
            arm: [round(min(times) * n, 2), round(max(times) * n, 2)] for arm, n in slots.items()
        },
        "per_patch_native_contract_input_rgb8_bytes": PATCH**2 * 3,
        "per_patch_raw_float32_softmax_bytes": PATCH**2 * 5 * 4,
        "one_pass_combined_uncompressed_float32_score_bytes": slots["combined"] * PATCH**2 * 5 * 4,
        "two_pass_combined_uncompressed_float32_score_bytes": 2 * slots["combined"] * PATCH**2 * 5 * 4,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("lock", "public", "e399_join", "e407_first", "e407_repeat",
                "e347_geometry", "e347_repeat", "e347_crop_manifest", "output"):
        parser.add_argument("--" + arg.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    lock = load_metadata(args.lock, LOCK_SHA)
    docs = {key: load_metadata(args.public / name, digest)
            for key, (name, digest) in lock["public_receipts"].items()}
    pins = lock["owner_metadata_sha256"]
    proof = {
        "experiment": "E433", "stage": "metadata_geometry_ready_learned_compatibility_pending",
        "protocol_sha256": LOCK_SHA,
        "full_tissue_inference_or_source_array_bodies_opened": False,
        "network_or_cluster_use": False,
        "public_receipts_checked": len(docs),
        "positive_ternopil": ternopil(args, pins, docs),
        "separate_lyon_m2_nominal_control": lyon(args, pins, docs),
        "resources": resources(docs),
        "clinical_or_boundary_specificity_endpoint": False,
    }
    os.umask(0o077)
    with args.output.open("x") as stream:
        json.dump(proof, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
