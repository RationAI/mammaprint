"""Freeze the second Lyon capture's comparison geometry from cached author labels."""

import argparse
import math
import os
from pathlib import Path

from openpyxl import load_workbook

from scripts.ml import audit_e341_lyon_m2_native_structure as e341
from scripts.ml.audit_e336_lyon_spot_sidecars import (
    SHEETS,
    labels_and_positions,
    native_positions,
    orientation,
)


LOCK_SHA = "6bc18354d9c1e228b2099c60af5eb77fcc11614b71364cf4138cf9df39e506af"


def load_inputs(args, lock):
    pins = lock["inputs_sha256"]
    e341.require(
        e341.hash_file(Path(e341.__file__)) == pins["e341_selection_worker"],
        "Original coordinate-only ranking changed",
    )
    catalog = e341.read(args.e329_catalog, pins["e329_catalog"])
    joined = e341.read(args.e336_result, pins["e336_result"])
    old_seal = e341.read(args.e341_result, pins["e341_result"])
    eligible = set(
        joined["capture_candidates_with_adjacent_and_spatially_separated_named_spots"]
    )
    eligible.remove(old_seal["exact_asset"]["capture"])
    archive = min(
        (
            row
            for row in catalog["head_entries"]
            if row["kind"] == "native_tiff" and row["name"] in eligible
        ),
        key=lambda row: (row["content_length"], row["name"]),
    )
    capture = archive["name"]
    asset = {
        "capture": capture,
        "sample": SHEETS[capture].split("_", 1)[0],
        "url": archive["url"],
        "bytes": archive["content_length"],
        "publisher_md5": archive["publisher_md5"],
    }
    e341.require(asset == lock["expected_exact_asset"], "Second exact capture changed")
    sources = {row["basename"]: row for row in joined["source_files"]}
    paths = (
        f"{capture}-annotations.csv.gz",
        f"{capture}-visium_positions.csv.gz",
        "full_resolution_positions.xlsx",
    )
    verified = [sources[name] for name in paths]
    for row in verified:
        path = args.sidecars / row["basename"]
        e341.require(
            path.stat().st_size == row["bytes"]
            and e341.hash_file(path) == row["sha256"],
            "Cached input changed from E336",
        )
    return asset, joined["four_exact_captures"][capture], verified


def seal(args, lock):
    asset, prior, sources = load_inputs(args, lock)
    capture = asset["capture"]
    labels, geo = labels_and_positions(args.sidecars, capture)
    book = load_workbook(
        args.sidecars / "full_resolution_positions.xlsx",
        read_only=True,
        data_only=True,
        keep_links=False,
    )
    try:
        native = native_positions(book, capture)
    finally:
        book.close()
    e341.require(
        set(labels) == set(geo) == set(native), "Author native spot identity changed"
    )
    transform = orientation(capture, geo, native)
    e341.require(
        transform == prior["archive_to_workbook_orientation"],
        "Exact workbook coordinate relation changed",
    )
    index = {row[1:3]: key for key, row in geo.items()}
    tumor = {p for p, k in index.items() if labels[k] == "Tumour Cells"}
    fibrous = {p for p, k in index.items() if labels[k] == "Fibrosis"}
    e341.require(
        (len(tumor), len(fibrous), len(index))
        == (
            prior["single_named_tumor_spots"],
            prior["single_named_fibrous_or_fibrosis_spots"],
            prior["exact_in_tissue_annotation_native_barcode_matches"],
        ),
        "Exact author label counts changed",
    )
    (
        endpoints,
        support,
        controls,
        control_support,
        interface_distance,
        interface_candidates,
        eligible_controls,
    ) = e341.choose_points(tumor, fibrous)

    def describe(point):
        key = index[point]
        return {
            "barcode": key,
            "geo_array_xy": list(point),
            "exact_author_name": labels[key],
            "native_workbook_pixel_axis_values": list(native[key][3:5]),
        }

    ends = [describe(point) for point in endpoints]
    midpoint = [
        sum(pair) / 2
        for pair in zip(
            *(row["native_workbook_pixel_axis_values"] for row in ends), strict=True
        )
    ]
    e341.write(
        args.private_output,
        {
            "experiment": "E352",
            "asset": asset,
            "exact_near_interface_spots": ends,
            "interface_workbook_axis_midpoint": midpoint,
            "separated_named_controls": [describe(point) for point in controls],
            "native_xy_orientation": "Workbook axes require independent registration to the delivered TIFF.",
        },
    )
    return {
        "experiment": "E352",
        "status": "second_capture_named_spot_roles_sealed_before_image",
        "lock_sha256": LOCK_SHA,
        "worker_sha256": e341.hash_file(Path(__file__)),
        "exact_asset": asset,
        "matched_in_tissue_barcodes": len(index),
        "named_tumor_fibrous_counts": [len(tumor), len(fibrous)],
        "cached_source_files": sources,
        "archive_to_workbook_orientation": transform,
        "interface_candidates_with_at_least_three_named_each_in_2_pitches": interface_candidates,
        "selected_interface_neighbor_distance_nominal_pitches": 1,
        "selected_interface_support_tumor_fibrous_2_pitches": support,
        "each_class_spatially_separated_controls_available_before_interface_guard": eligible_controls,
        "selected_control_same_named_support_2_pitches": control_support,
        "selected_controls_opposite_named_spots_2_pitches": [0, 0],
        "selected_control_distance_from_interface_pitches": [
            math.sqrt(x) / 4 for x in interface_distance
        ],
        "selected_control_pair_spacing_pitches": math.sqrt(e341.distance2(*controls))
        / 2,
        "private_selection_sha256": e341.hash_file(args.private_output),
        "coordinate_only_native_scale_estimate": e341.nominal_native_scale(
            index, native
        ),
        "independent_patient_verified": False,
        "verified_tiff_registration": False,
        "verified_scanner_pitch": False,
        "network_requests": 0,
        "image_bytes_read": 0,
        "next_proposed_native_structure_range": e341.byte_range(0, 8, asset["bytes"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e329-catalog",
        "e336-result",
        "e341-result",
        "sidecars",
        "private-output",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    e341.write(args.output, seal(args, e341.read(args.lock, LOCK_SHA)))


if __name__ == "__main__":
    main()
