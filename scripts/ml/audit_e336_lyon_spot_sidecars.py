"""Join the exact E336 public pathology, Visium, and native-coordinate sidecars."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import statistics
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook

from scripts.ml.acquire_e336_lyon_sidecars import (
    LOCK_SHA,
    hash_file,
    pinned_plan,
    private_file,
    require,
    verify_local,
)


SHEETS = {
    "M2": "GSM6592049_M2_CL_like1",
    "M5": "GSM6592052_M5_Unstable3",
    "M13": "GSM6592059_M13_MBC_spindle1",
    "M14": "GSM6592060_M14_MBC_spindle2",
}
TUMOR = {"tumor cells", "tumour cells"}
FIBROUS = {
    "fibrous stroma",
    "fibrosis",
    "fibrosis (peritumoral)",
    "tumor stroma fibrous",
    "tumour stroma fibrous",
}
BARCODE = re.compile(r"[ACGT]{16}-1\Z")


def keyed(rows):
    output = {}
    for barcode, values in rows:
        require(
            isinstance(barcode, str)
            and BARCODE.fullmatch(barcode)
            and barcode not in output,
            "Unexpected or duplicate spatial barcode",
        )
        output[barcode] = values
    return output


def labels_and_positions(root, sample):
    with gzip.open(
        root / f"{sample}-annotations.csv.gz", "rt", encoding="utf-8-sig", newline=""
    ) as stream:
        reader = csv.reader(stream)
        require(
            next(reader) == ["Barcode", "Annotations"],
            "Unexpected author annotation schema",
        )
        anno = keyed((barcode, label.strip()) for barcode, label in reader)
    with gzip.open(
        root / f"{sample}-visium_positions.csv.gz",
        "rt",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        raw = keyed((r[0], tuple(map(int, r[1:]))) for r in csv.reader(stream))
    require(
        len(raw) == 4992
        and all(
            len(r) == 5 and r[0] in (0, 1) and r[1] % 2 == r[2] % 2 and min(r) >= 0
            for r in raw.values()
        ),
        "Unexpected original Visium lattice or position code",
    )
    on_tissue = {k: v for k, v in raw.items() if v[0] == 1}
    require(
        set(anno) == set(on_tissue)
        and len({v[1:3] for v in on_tissue.values()}) == len(on_tissue),
        "Pathology labels differ from the original in-tissue barcode set or grid",
    )
    return anno, on_tissue


def native_positions(workbook, sample):
    rows = workbook[SHEETS[sample]].values
    require(
        next(rows) == ("barcode", "selected", "x", "y", "pixel_x", "pixel_y"),
        "Unexpected author workbook schema",
    )
    native = keyed((r[0], r[1:]) for r in rows)
    require(
        all(
            len(r) == 5 and all(type(v) is int and v >= 0 for v in r) and r[0] == 1
            for r in native.values()
        ),
        "Workbook selected positions are not complete integer tuples",
    )
    return native


def orientation(sample, geo, native):
    if sample in {"M2", "M5"}:
        constants = [{v[i] + native[k][i] for k, v in geo.items()} for i in range(1, 5)]
        require(
            all(len(c) == 1 for c in constants),
            "Expected exact reversal of both archived axes",
        )
        values = [next(iter(c)) for c in constants]
        return {
            "grid": "exact_reversal_both_axes",
            "array_axis_sums": values[:2],
            "pixel_coordinates": "exact_reversal_both_axes",
            "pixel_axis_sums": values[2:],
            "largest_axis_fit_residual_px": 0.0,
        }
    require(
        all(geo[k][1:3] == v[1:3] for k, v in native.items()),
        "Expected direct original grid identities",
    )
    fits = []
    for axis in (3, 4):
        x, y = [geo[k][axis] for k in native], [r[axis] for r in native.values()]
        coef = statistics.linear_regression(x, y)
        residual = max(
            abs(coef.slope * a + coef.intercept - b) for a, b in zip(x, y, strict=True)
        )
        require(
            coef.slope > 0 and residual <= 0.52,
            "Published native coordinates did not support rounded positive scale/offset isometry",
        )
        fits.append(
            {
                "slope": coef.slope,
                "intercept": coef.intercept,
                "max_abs_residual_px": residual,
            }
        )
    require(
        abs(fits[0]["slope"] - fits[1]["slope"]) <= 5e-5,
        "Native full-resolution scale differs across corresponding axes",
    )
    return {
        "grid": "exact_direct",
        "pixel_coordinates": "positive_scale_and_offset",
        "independent_axis_fits": fits,
        "largest_axis_fit_residual_px": max(f["max_abs_residual_px"] for f in fits),
    }


def grid_neighbors(tumor, fibrous, max_pitch):
    # Visium's staggered array has nearest-neighbor offsets (0, ±2) and (±1, ±1).
    # Squared distance in nominal pitch units is (3*dr^2+dc^2)/4.
    offsets = [
        (dr, dc)
        for dr in range(-2 * max_pitch, 2 * max_pitch + 1)
        for dc in range(-2 * max_pitch, 2 * max_pitch + 1)
        if 0 < 3 * dr**2 + dc**2 <= 4 * max_pitch**2 and dr % 2 == dc % 2
    ]
    linked_tumor, linked_fibrous = set(), set()
    edges = 0
    for row, col in tumor:
        for dr, dc in offsets:
            target = row + dr, col + dc
            if target in fibrous:
                linked_tumor.add((row, col))
                linked_fibrous.add(target)
                edges += 1
    return {
        "tumor_spots_with_opposite_label_neighbor": len(linked_tumor),
        "fibrous_spots_with_opposite_label_neighbor": len(linked_fibrous),
        "exact_cross_label_neighbor_edges": edges,
        "tumor_spots_without_opposite_label_neighbor": len(tumor - linked_tumor),
        "fibrous_spots_without_opposite_label_neighbor": len(fibrous - linked_fibrous),
    }


def evaluate(workbook, root, sample):
    labels, geo = labels_and_positions(root, sample)
    native = native_positions(workbook, sample)
    require(
        set(labels) == set(native),
        "Author native workbook and label barcode sets differ",
    )
    transport = orientation(sample, geo, native)
    cancer = {geo[k][1:3] for k, label in labels.items() if label.casefold() in TUMOR}
    fiber = {geo[k][1:3] for k, label in labels.items() if label.casefold() in FIBROUS}
    counts = dict(sorted(Counter(labels.values()).items()))
    return {
        "exact_sheet": SHEETS[sample],
        "exact_in_tissue_annotation_native_barcode_matches": len(labels),
        "named_annotation_counts_blank_key_means_unlabeled": counts,
        "single_named_tumor_spots": len(cancer),
        "single_named_fibrous_or_fibrosis_spots": len(fiber),
        "nominal_lattice_neighborhoods": {
            str(n): grid_neighbors(cancer, fiber, n) for n in (1, 2)
        },
        "archive_to_workbook_orientation": transport,
        "exact_distinct_donor_id_from_sidecars": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "evidence", "sidecars", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    entries = pinned_plan(args.lock, args.evidence)
    receipt = args.sidecars / "sidecar-receipt.json"
    private_file(receipt)
    stage = json.loads(receipt.read_bytes())
    files = {r["basename"]: r for r in stage["files"]}
    require(
        stage["experiment"] == "E336"
        and stage["lock_sha256"] == LOCK_SHA
        and stage["scope_bytes"] == 1_268_951
        and len(files) == len(stage["files"]) == len(entries),
        "Incorrect managed exact sidecar receipt",
    )
    for row in entries:
        require(
            files[row["basename"]]["sha256"]
            == verify_local(args.sidecars / row["basename"], row),
            "Exact sidecar transport checksum differs",
        )
    native = args.sidecars / "full_resolution_positions.xlsx"
    with ZipFile(native) as archive:
        require(
            len(archive.infolist()) <= 256
            and sum(x.file_size for x in archive.infolist()) <= 40_000_000,
            "Unexpected workbook archive extent",
        )
    book = load_workbook(native, read_only=True, data_only=True, keep_links=False)
    try:
        rows = {sample: evaluate(book, args.sidecars, sample) for sample in SHEETS}
    finally:
        book.close()
    eligible = [
        s
        for s, r in rows.items()
        if r["single_named_tumor_spots"]
        and r["single_named_fibrous_or_fibrosis_spots"]
        and r["nominal_lattice_neighborhoods"]["1"]["exact_cross_label_neighbor_edges"]
        and r["nominal_lattice_neighborhoods"]["2"][
            "tumor_spots_without_opposite_label_neighbor"
        ]
        and r["nominal_lattice_neighborhoods"]["2"][
            "fibrous_spots_without_opposite_label_neighbor"
        ]
    ]
    result = {
        "experiment": "E336",
        "lock_sha256": LOCK_SHA,
        "worker_sha256": hash_file(Path(__file__)),
        "managed_sidecar_receipt_sha256": hash_file(receipt),
        "four_exact_captures": rows,
        "capture_candidates_with_adjacent_and_spatially_separated_named_spots": eligible,
        "published_Figure_2C": {
            "caption": "MpBC spindle1",
            "panel": "MpBC spindle2",
            "eligible_fibrous_capture_with_matching_category_support": "M14",
            "published_panel_pixel_identity_verified": False,
        },
        "image_body_bytes_read": 0,
        "network_reads_during_join": 0,
        "source_files": stage["files"],
    }
    with args.output.open("x") as out:
        json.dump(result, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
