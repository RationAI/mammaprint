"""Reduce both frozen models over the same exact author-positive Ternopil area."""

import argparse
import hashlib
import json
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse

from scripts.ml import audit_e407_ternopil_components as e407


REPORT = Path("outputs/mask-error-driven-loop-20261205")
CASES = ("ID0002", "ID0004", "ID0005", "ID0006")
TIL_STATUS = (
    "scored",
    "blank_complete",
    "partial_right",
    "partial_bottom",
    "partial_corner",
)
TIL_CLASSES = ("broad_epithelium", "other", "pooled_stroma")
BEETLE_CLASSES = ("Unknown", "Other", "NIE", "IE", "Necrosis")
TIL_TILE_NATIVE = 50
BEETLE_CELL_QUANTA = 1000


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path, digest):
    require(
        not path.is_symlink() and sha(path) == digest,
        f"Source metadata changed: {path.name}",
    )
    return json.loads(path.read_bytes())


def axis_partition(low, high, pitch, tile_native, step):
    """Split one axis at both model grids while retaining fractional native overlap."""
    tile = pitch * tile_native
    splits = np.union1d(
        np.arange(low, high + 1, step, dtype=np.int64),
        np.arange((low // tile + 1) * tile, high, tile, dtype=np.int64),
    )
    native_begin = low // pitch
    native_end = (high + pitch - 1) // pitch
    native_left = np.arange(native_begin, native_end, dtype=np.int64) * pitch
    left, right = splits[:-1], splits[1:]
    lengths = np.maximum(
        0,
        np.minimum(right[:, None], native_left + pitch)
        - np.maximum(left[:, None], native_left),
    )
    require(
        np.array_equal(lengths.sum(axis=1), right - left),
        "Axis intersections did not conserve all integer coordinate units",
    )
    return (
        slice(native_begin, native_end),
        sparse.csr_matrix(lengths),
        left // tile,
        (left - low) // step,
    )


def native_partition(mask, rect, pitch, tile_native, step):
    """Return exact positive area and both model indexes for each shared rectangle."""
    x0, y0, x1, y1 = map(int, rect)
    h, w = mask.shape
    require(
        0 <= x0 < x1 <= w * pitch
        and 0 <= y0 < y1 <= h * pitch
        and (x1 - x0) % step == (y1 - y0) % step == 0,
        "Expected intact complete BEETLE core pixels on the original native field",
    )
    xs, xop, x_til, x_beetle = axis_partition(x0, x1, pitch, tile_native, step)
    ys, yop, y_til, y_beetle = axis_partition(y0, y1, pitch, tile_native, step)
    area = (xop @ (yop @ mask[ys, xs]).T).T
    return area, (x_til, y_til), (x_beetle, y_beetle)


def probability_checks(scores, count):
    require(
        scores.ndim == 2
        and scores.shape[1] == count
        and scores.dtype == np.float32
        and np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1))
        and np.all(np.abs(scores.sum(axis=1, dtype=np.float64) - 1) <= 2e-6),
        "Unexpected raw scores on the exact assessable support",
    )


def beetle_core_from_patch(probability, patch_lower_xy_um_fraction, core_rect):
    """Validate published source-grid binding and extract the original 256µm core."""
    x0, y0, x1, y1 = map(int, core_rect)
    patch_x, patch_y = map(Fraction, patch_lower_xy_um_fraction)
    require(
        probability.shape == (448, 448, len(BEETLE_CLASSES))
        and probability.dtype == np.float32
        and (x1 - x0, y1 - y0) == (256_000, 256_000)
        and ((patch_x + 96) * 1000, (patch_y + 96) * 1000) == (x0, y0),
        "BEETLE patch or actual output center is displaced from the frozen core",
    )
    central = probability[96:352, 96:352]
    return central


def verify_tilseg_raw_argmax(status, scores, raw_argmax):
    """Verify source raw calls against the same stored channels used by the reducer."""
    require(
        raw_argmax.dtype == np.int8
        and raw_argmax.shape == status.shape
        and scores.shape == (*status.shape, len(TIL_CLASSES)),
        "Unexpected frozen TILseg raw argmax shape",
    )
    scored = status == 0
    require(
        np.array_equal(raw_argmax[scored], scores[scored].argmax(axis=1))
        and np.all(raw_argmax[~scored] == -1),
        "Original source raw argmax differs from frozen TILseg probabilities or status",
    )


def crop_contract(mask, status, first, second, rect, pitch, tile_native, step):
    h, w = mask.shape
    nx, rx = divmod(w, tile_native)
    ny, ry = divmod(h, tile_native)
    expected = (nx + bool(rx), ny + bool(ry))
    x0, y0, x1, y1 = rect
    require(
        mask.dtype == np.bool_
        and status.dtype == np.uint8
        and status.shape == expected
        and first.shape == (*expected, 3)
        and first.dtype == np.float32
        and (
            second is None
            or (
                second.shape == ((y1 - y0) // step, (x1 - x0) // step, 5)
                and second.dtype == np.float32
            )
        ),
        "Native mask or model grid shape/dtype does not match the frozen lattice",
    )
    require(
        np.all(status[:nx, :ny] <= 1)
        and (not rx or np.all(status[nx:, :ny] == 2))
        and (not ry or np.all(status[:nx, ny:] == 3))
        and (not (rx and ry) or status[nx, ny] == 4),
        "TILseg complete or edge statuses differ from the original grid",
    )
    require(
        np.isnan(first[status != 0]).all(),
        "Unscored TILseg tiles contain fabricated scores",
    )


def reduce_core(
    mask, status, tilseg, beetle, rect, pitch=254, tile_native=50, step=1000
):
    crop_contract(mask, status, tilseg, beetle, rect, pitch, tile_native, step)
    weights, (x_til, y_til), (x_beetle, y_beetle) = native_partition(
        mask, rect, pitch, tile_native, step
    )
    require(
        np.all(weights >= 0) and int(weights.sum()) < 2**53,
        "Exact integer area cannot be conserved in the summary",
    )
    til_grid = status[np.ix_(x_til, y_til)].T
    # Columns are assessable and missing evaluation slots for BEETLE.
    availability_column = int(beetle is None)
    ledger = (
        np.bincount(
            2 * til_grid.ravel() + availability_column,
            weights=weights.ravel(),
            minlength=2 * len(TIL_STATUS),
        )
        .astype(np.int64)
        .reshape(len(TIL_STATUS), 2)
    )
    require(
        int(ledger.sum()) == int(weights.sum()) == e407.direct_area(mask, rect, pitch),
        "Exact model support partition failed independent native-area integration",
    )
    cross = np.zeros((2, 2), dtype=np.int64)
    til_mass = beetle_mass = 0.0
    if beetle is not None:
        joint = (weights > 0) & (til_grid == 0)
        til = tilseg[np.ix_(x_til, y_til)].transpose(1, 0, 2)[joint]
        new = beetle[np.ix_(y_beetle, x_beetle)][joint]
        probability_checks(til, 3)
        probability_checks(new, 5)
        area = weights[joint]
        old_top = til.argmax(axis=1) == 0
        new_top = np.isin(new.argmax(axis=1), (2, 3))
        cross = (
            np.bincount(
                2 * old_top.astype(np.int64) + new_top,
                weights=area,
                minlength=4,
            )
            .astype(np.int64)
            .reshape(2, 2)
        )
        til_mass = float(area @ til[:, 0].astype(np.float64))
        beetle_mass = float(area @ new[:, 2:4].sum(axis=1, dtype=np.float64))
    require(int(cross.sum()) == int(ledger[0, 0]), "Epithelial argmax coverage changed")
    return ledger, cross, til_mass, beetle_mass


def summarize(ledger, cross, til_mass, beetle_mass):
    comparable = int(ledger[0, 0])
    return {
        "positive_area_by_tilseg_status_rows_beetle_scored_missing_columns_quanta2": ledger.tolist(),
        "joint_epithelial_argmax_rows_tilseg_no_yes_columns_beetle_no_yes_quanta2": cross.tolist(),
        "author_positive_area_quanta2": int(ledger.sum()),
        "common_scored_author_positive_area_quanta2": comparable,
        "tilseg_broad_epithelium_probability_area_sum_quanta2": til_mass,
        "beetle_nie_plus_ie_probability_area_sum_quanta2": beetle_mass,
        "tilseg_broad_epithelium_mean_on_common": til_mass / comparable
        if comparable
        else None,
        "beetle_nie_plus_ie_mean_on_common": beetle_mass / comparable
        if comparable
        else None,
        "tilseg_raw_epithelial_argmax_share_on_common": int(cross[1, :].sum())
        / comparable
        if comparable
        else None,
        "beetle_raw_epithelial_argmax_share_on_common": int(cross[:, 1].sum())
        / comparable
        if comparable
        else None,
        "beetle_minus_tilseg_raw_epithelial_argmax_share_on_common": (
            int(cross[0, 1]) - int(cross[1, 0])
        )
        / comparable
        if comparable
        else None,
    }


def summarize_many(rows):
    return summarize(
        sum(row[0] for row in rows),
        sum(row[1] for row in rows),
        sum(row[2] for row in rows),
        sum(row[3] for row in rows),
    )


def union_area(mask, rectangles, pitch):
    """Integrate a geometric union after splitting y and merging covered x intervals."""
    cuts = sorted({edge for _, lo, _, hi in rectangles for edge in (lo, hi)})
    total = 0
    for low, high in pairwise(cuts):
        intervals = sorted(
            (left, right)
            for left, y0, right, y1 in rectangles
            if y0 <= low < high <= y1
        )
        merged = []
        for left, right in intervals:
            if merged and left <= merged[-1][1]:
                merged[-1][1] = max(right, merged[-1][1])
            else:
                merged.append([left, right])
        total += sum(
            e407.direct_area(mask, (left, low, right, high), pitch)
            for left, right in merged
        )
    return total


def assignment_mask(mask, cores, references, pitch):
    """Join original component assignments by exact native connected-component IDs."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int8))
    objects = ndimage.find_objects(labels)
    boxes = (
        np.asarray(
            [(x.start, y.start, x.stop, y.stop) for y, x in objects], dtype=np.int64
        ).reshape(-1, 4)
        * pitch
    )
    counts = np.bincount(labels.ravel(), minlength=count + 1)
    assigned, margins, _, _ = e407.component_positions(
        boxes,
        np.asarray(cores),
        (mask.shape[1] * pitch, mask.shape[0] * pitch),
        512_000,
        256_000,
    )
    canonical = {
        label: (int(assigned[label - 1]), int(counts[label]), int(margins[label - 1]))
        for label in np.flatnonzero(assigned >= 0) + 1
    }
    prior = {
        row["native_component_label"]: (
            row["core_index_row_major_zero_based"],
            row["native_component_positive_cells"],
            row["min_margin_coordinate_quanta"],
        )
        for row in references
    }
    require(
        canonical == prior and len(prior) == len(references),
        "Native component IDs or historical E407 assignments changed",
    )
    mapping = np.zeros(count + 1, dtype=np.uint8)
    for label, (core, _, _) in prior.items():
        mapping[label] = core + 1
    return mapping[labels]


def reduce_field(
    mask,
    status,
    tilseg,
    beetle_cores,
    cores,
    assigned,
    pitch=254,
    tile_native=TIL_TILE_NATIVE,
    step=BEETLE_CELL_QUANTA,
):
    """Return per-core, per-case, component and unique-union denominators."""
    require(
        bool(len(cores))
        and len(cores) == len(beetle_cores)
        and assigned.shape == mask.shape
        and assigned.dtype == np.uint8
        and np.all(assigned <= len(cores))
        and not np.any((assigned > 0) & ~mask),
        "Selected component grid differs from the original author mask and slots",
    )
    core_rows, component_rows = [], []
    for index, (bbox, scores) in enumerate(zip(cores, beetle_cores, strict=True), 1):
        core_rows.append(
            reduce_core(mask, status, tilseg, scores, bbox, pitch, tile_native, step)
        )
        component_rows.append(
            reduce_core(
                assigned == index,
                status,
                tilseg,
                scores,
                bbox,
                pitch,
                tile_native,
                step,
            )
        )
    all_cores = summarize_many(core_rows)
    components = summarize_many(component_rows)
    require(
        components["author_positive_area_quanta2"]
        == int(np.count_nonzero(assigned)) * pitch**2,
        "The original assigned components lost or duplicated positive area",
    )
    whole = int(mask.sum()) * pitch**2
    geometric = union_area(mask, cores, pitch)
    assessable_rectangles = [
        box
        for box, scores in zip(cores, beetle_cores, strict=True)
        if scores is not None
    ]
    til_positive = mask & (
        status[
            np.ix_(
                np.arange(mask.shape[1]) // tile_native,
                np.arange(mask.shape[0]) // tile_native,
            )
        ].T
        == 0
    )
    available = union_area(mask, assessable_rectangles, pitch)
    unique_common = union_area(til_positive, assessable_rectangles, pitch)
    require(
        0 <= unique_common <= available <= geometric <= whole
        and geometric <= all_cores["author_positive_area_quanta2"],
        "Unique and duplicated area support do not reconcile",
    )
    return {
        "case_core_instances": all_cores,
        "case_assigned_component_cohort": components,
        "per_core": [
            {
                "core_index_row_major_zero_based": i,
                "full_area_instance": summarize(*row),
                "assigned_component_area": summarize(*assigned_row),
            }
            for i, (row, assigned_row) in enumerate(
                zip(core_rows, component_rows, strict=True)
            )
        ],
        "unique_geometry_without_duplicated_scores": {
            "whole_native_author_positive_area_quanta2": whole,
            "unique_fixed_union_positive_area_quanta2": geometric,
            "outside_fixed_union_uncovered_area_quanta2": whole - geometric,
            "area_instance_overlap_extra_quanta2": all_cores[
                "author_positive_area_quanta2"
            ]
            - geometric,
            "unique_fixed_area_without_beetle_support_quanta2": geometric - available,
            "unique_beetle_available_but_tilseg_unscored_area_quanta2": available
            - unique_common,
            "unique_common_scored_area_coverage_only_quanta2": unique_common,
        },
    }


def brute_fixture(mask, status, old, new, rect, pitch, tile, step):
    """Independent tiny unit-square oracle, deliberately avoiding matrix overlaps."""
    ledger = np.zeros((5, 2), dtype=np.int64)
    cross = np.zeros((2, 2), dtype=np.int64)
    til = beetle = 0.0
    x0, y0, x1, y1 = rect
    for y in range(y0, y1):
        for x in range(x0, x1):
            if not mask[y // pitch, x // pitch]:
                continue
            tx, ty = x // (tile * pitch), y // (tile * pitch)
            ledger[status[tx, ty], int(new is None)] += 1
            if new is not None and status[tx, ty] == 0:
                a = old[tx, ty]
                b = new[(y - y0) // step, (x - x0) // step]
                cross[int(a.argmax() == 0), int(b.argmax() in (2, 3))] += 1
                til += float(a[0])
                beetle += float(b[2]) + float(b[3])
    return ledger, cross, til, beetle


def synthetic():
    pitch, tile, step = 4, 2, 3
    mask = np.array(
        [
            [1, 0, 0, 1, 0],
            [1, 1, 0, 0, 1],
            [0, 0, 1, 1, 0],
            [1, 1, 1, 0, 1],
            [0, 1, 0, 1, 1],
        ],
        dtype=bool,
    )
    # x-first: only three full scored tiles, one blank, and three clipped status types.
    status = np.array([[0, 0, 3], [0, 1, 3], [2, 2, 4]], dtype=np.uint8)
    old = np.full((3, 3, 3), np.nan, dtype=np.float32)
    old[status == 0] = [(0.4, 0.4, 0.2), (0.2, 0.3, 0.5), (0.8, 0.1, 0.1)]
    first, second = (1, 2, 19, 17), (4, 5, 19, 20)
    new = np.broadcast_to(
        np.array([0.3, 0.3, 0.3, 0.0, 0.1], np.float32), (5, 6, 5)
    ).copy()
    new[1::2, ::2] = (0.1, 0.1, 0.4, 0.3, 0.1)
    new[::2, 1::2] = (0.1, 0.1, 0.1, 0.2, 0.5)
    for rect, scores in ((first, new), (second, None)):
        got = reduce_core(mask, status, old, scores, rect, pitch, tile, step)
        want = brute_fixture(mask, status, old, scores, rect, pitch, tile, step)
        require(
            all(np.array_equal(got[i], want[i]) for i in (0, 1))
            and np.allclose(got[2:], want[2:], rtol=0, atol=1e-12),
            "Fractional joint overlap differs from independent unit-square enumeration",
        )
    require(
        reduce_core(np.zeros_like(mask), status, old, None, first, pitch, tile, step)[
            0
        ].sum()
        == 0,
        "No-positive-support fixture failed",
    )
    assigned = np.zeros_like(mask, dtype=np.uint8)
    assigned[1, 1] = 1
    assigned[3, 2] = 2
    check = reduce_field(
        mask, status, old, (new, None), (first, second), assigned, pitch, tile, step
    )
    geom = check["unique_geometry_without_duplicated_scores"]
    once = 0
    twice = 0
    unique_common = 0
    for y, x in np.ndindex(20, 20):
        if not mask[y // pitch, x // pitch]:
            continue
        a, b = [x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in (first, second)]
        once += int(a or b)
        twice += int(a and b)
        unique_common += int(
            a and status[x // (pitch * tile), y // (pitch * tile)] == 0
        )
    require(
        geom["unique_fixed_union_positive_area_quanta2"] == once
        and geom["area_instance_overlap_extra_quanta2"] == twice > 0
        and geom["unique_common_scored_area_coverage_only_quanta2"] == unique_common
        and check["case_assigned_component_cohort"]["author_positive_area_quanta2"]
        == 2 * pitch**2,
        "Unique overlap, original per-core assignment or missing-slot fixture failed",
    )
    area, _, (bx, by) = native_partition(mask, first, pitch, tile, step)
    e407_raster = e407.area_raster(mask, first, step, pitch)
    recovered = np.zeros(e407_raster.shape, dtype=np.int64)
    np.add.at(recovered, (by[:, None], bx[None, :]), area)
    require(
        np.array_equal(e407_raster, recovered),
        "Exact joint partition does not recombine to original E407 per-cell areas",
    )
    fixed_mask = np.zeros((12, 12), dtype=bool)
    fixed_mask[(0, 1, 3, 5, 7), (0, 1, 3, 5, 7)] = True
    fixed_pitch = 64_000
    fixed_cores = e407.grid((768_000, 768_000), 512_000, 256_000)
    reference = [
        {
            "native_component_label": label,
            "core_index_row_major_zero_based": core,
            "native_component_positive_cells": 1,
            "min_margin_coordinate_quanta": 64_000,
        }
        for label, core in ((2, 0), (3, 4), (4, 8))
    ]
    reconciled = assignment_mask(fixed_mask, fixed_cores, reference, fixed_pitch)
    require(
        np.count_nonzero(reconciled) == 3
        and reconciled[(3, 5, 7), (3, 5, 7)].tolist() == [1, 5, 9],
        "Fixed historical assignment must retain the original one-core winners",
    )
    raw_argmax = np.full(status.shape, -1, dtype=np.int8)
    raw_argmax[status == 0] = (0, 2, 0)
    verify_tilseg_raw_argmax(status, old, raw_argmax)
    patch = np.zeros((448, 448, 5), dtype=np.float32)
    patch[96, 96, 2], patch[351, 351, 3] = 0.125, 0.375
    signed_edge = ("-135/1000", "789/1000")
    core_rect = (95_865, 96_789, 351_865, 352_789)
    central = beetle_core_from_patch(patch, signed_edge, core_rect)
    require(
        central[0, 0, 2] == 0.125 and central[-1, -1, 3] == 0.375,
        "Central score axes or indexing shifted",
    )
    try:
        beetle_core_from_patch(patch, signed_edge, (95_866, 96_789, 351_866, 352_789))
    except ValueError:
        pass
    else:
        raise ValueError("A one-unit BEETLE grid displacement was accepted")
    return {
        "independent_unit_square_intersections": True,
        "independent_union_overlap_and_geometric_uncovered": True,
        "one_quantum_displacement_rejected": True,
        "original_per_core_component_assignment_no_duplicate_area": True,
        "projection_reconciles_to_each_original_e407_micrometer_cell": True,
        "raw_argmax_ties_and_unscored_preserved": True,
        "missing_and_no_positive_support_explicit": True,
        "zero_assumed_negative_reference_area": True,
        "real_pixels_masks_or_scores_opened": False,
    }


def verify_metadata(lock, e399_path, e407_dir, e416_raw_receipt):
    inputs = lock["metadata_pins"]
    e433 = read(REPORT / "e433-distilled-beetle-native-readiness.json", inputs["e433"])
    e416 = read(REPORT / "e416-tilseg-native-components.json", inputs["e416"])
    e407_receipt = read(REPORT / "e407-ternopil-tumor-components.json", inputs["e407"])
    private_e416 = read(e416_raw_receipt, inputs["e416_raw_receipt"])
    bindings = {
        row["case"]: row for row in read(e399_path, inputs["e399_private_reader_join"])
    }
    e433_positive = e433["positive_ternopil"]
    require(
        e433_positive["intact_448_patch_slots"] == 36
        and e433_positive["central_output_core_xy_half_open"] == [96, 96, 352, 352]
        and e416["raw_cpu_receipt_sha256"] == inputs["e416_raw_receipt"]
        and e416["exact_two_raw_cpu_replays_byte_identical"]
        and e407_receipt["nominal_native_pitch_quanta"] == 254
        and set(bindings) == set(CASES)
        and set(private_e416["completed_cases"]) == set(CASES),
        "Frozen E433 / E416 source scope changed",
    )
    result = {}
    for case in CASES:
        ref = read(e407_dir / f"{case}.json", inputs["e407_private_reference"][case])
        prior = e407_receipt["cases"][case]
        raw = private_e416["completed_cases"][case]
        til_field = e416["cases"][case]
        beetle_field = e433_positive["field_positive_geometry"][case]
        require(
            ref["normalized_native_mask_sha256"]
            == bindings[case]["normalized_mask_sha256"]
            and raw["source_jpeg_sha256"] == bindings[case]["source_he_sha256"]
            and len(ref["center_core_bounds_xyxy_quanta_row_major"])
            == beetle_field["planned_448_patch_slots"]
            == 9
            and ref["fraction_denominator_per_1um_cell"] == BEETLE_CELL_QUANTA**2
            and len(ref["component_reference_arrays"])
            == prior["complete_in_fixed_core_deduplicated"]["components"]
            == beetle_field["deduplicated_complete_components"]
            and prior["complete_component_retained_area_quanta2"]
            == beetle_field["deduplicated_complete_component_native_positive_cells"]
            * e407_receipt["nominal_native_pitch_quanta"] ** 2
            == til_field["e407_complete_components_selected"]["native_area_cells"]
            * e407_receipt["nominal_native_pitch_quanta"] ** 2
            and prior["fixed_union_covered_mask_area_quanta2"]
            == beetle_field["covered_union_area_quanta2"]
            and prior["fixed_union_uncovered_mask_area_quanta2"]
            == beetle_field["geometrically_uncovered_positive_area_quanta2"]
            and prior["total_mask_area_quanta2"]
            == beetle_field["total_author_positive_area_quanta2"]
            and raw["complete_scored_tiles"]
            == til_field["tile_counts_by_status"]["scored"]
            and raw["complete_blank_tiles"]
            == til_field["tile_counts_by_status"]["blank_complete"],
            "Case geometry or exact mask/tile metadata linkage changed",
        )
        result[case] = {
            "registered_core_instances": len(
                ref["center_core_bounds_xyxy_quanta_row_major"]
            ),
            "complete_components": len(ref["component_reference_arrays"]),
            "fixed_union_covered_author_positive_area_quanta2": (
                beetle_field["covered_union_area_quanta2"]
            ),
            "outside_fixed_union_author_positive_area_quanta2": (
                beetle_field["geometrically_uncovered_positive_area_quanta2"]
            ),
            "native_tile_status_counts_checked_against_frozen_receipt": {
                "complete_scored_tiles": raw["complete_scored_tiles"],
                "complete_blank_tiles": raw["complete_blank_tiles"],
            },
        }
    require(
        sum(row["complete_components"] for row in result.values()) == 433,
        "Frozen assigned component count changed",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--e399-join", type=Path, required=True)
    parser.add_argument("--e407-metadata-dir", type=Path, required=True)
    parser.add_argument("--e416-metadata-receipt", type=Path, required=True)
    args = parser.parse_args()
    lock = read(args.lock, args.lock_sha256)
    worker_sha256 = sha(Path(__file__))
    require(
        lock["experiment"] == "E436" and lock["worker_sha256"] == worker_sha256,
        "Reducer differs from the frozen E436 worker",
    )
    print(
        json.dumps(
            {
                "experiment": "E436",
                "mode": "metadata_and_synthetic_fixtures_only",
                "scope_lock_sha256": args.lock_sha256,
                "worker_sha256": worker_sha256,
                "geometry_fixtures": synthetic(),
                "source_metadata_by_case": verify_metadata(
                    lock,
                    args.e399_join,
                    args.e407_metadata_dir,
                    args.e416_metadata_receipt,
                ),
            },
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
