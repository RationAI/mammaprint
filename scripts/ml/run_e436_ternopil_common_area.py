"""Verify and replay the frozen E436 reduction on the two exact local score passes."""

import argparse
import hashlib
import json
import math
import os
import stat
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml import audit_e407_ternopil_components as native_area
from scripts.ml import audit_e436_ternopil_common_area as frozen


ROOT = frozen.REPORT
SCOPE_SHA = "b7c3046a013fecbf8a0f2d777fb7f08339e0ed111e34ede342f86b6b565593ce"
REDUCER_SHA = "861a64ab27a874795d1800620b4d71802bc76490b45b8766be4c185e1c172961"
E435_RESULT_SHA = "71193343df307cf3d98f2db827def5cb195ba051881fe69a74aa9f0c324e1aa1"
E435_RECEIPT_SHA = "98cc4b80cc111f3c889f055960e1bc33d794b285a8cab9b2c91e7355d2042111"
E435_WORKER_SHA = "e2ee0a3dc7d9f3b02315c095c0bfd35ea6ab22d8f48a63068374be3a15e921fb"
E432_CHECKPOINT_SHA = "12c09250e9d9198b7d7174c42be07f64301bc01c15bb53449e9835335e302857"
E432_LOADED_STATE_SHA = (
    "a3a2cf845241a4e410e24e45b6914744d4eb122e3c271916a919d3a400bfcef3"
)
NATIVE_DIMS = (4096, 3286)
PITCH = 254
AREA = "positive_area_by_tilseg_status_rows_beetle_scored_missing_columns_quanta2"
CROSS = "joint_epithelial_argmax_rows_tilseg_no_yes_columns_beetle_no_yes_quanta2"
TIL_MASS = "tilseg_broad_epithelium_probability_area_sum_quanta2"
BEETLE_MASS = "beetle_nie_plus_ie_probability_area_sum_quanta2"
COMMON = "common_scored_author_positive_area_quanta2"
DELTA = "beetle_minus_tilseg_raw_epithelial_argmax_share_on_common"
CASE_GROUPS = ("case_core_instances", "case_assigned_component_cohort")


def owner(path, *, directory=False):
    info = path.stat(follow_symlinks=False)
    expected_type = stat.S_ISDIR if directory else stat.S_ISREG
    frozen.require(
        expected_type(info.st_mode)
        and info.st_uid == os.getuid()
        and info.st_mode & 0o077 == 0,
        "Expected an exact owner-only E436 source or output directory",
    )


def private_json(path, digest):
    owner(path)
    return frozen.read(path, digest)


def private_file(path, digest):
    owner(path)
    frozen.require(frozen.sha(path) == digest, "Pinned E436 source body digest changed")
    return path


def verify_contract():
    lock = frozen.read(ROOT / "e436-ternopil-common-area-lock.json", SCOPE_SHA)
    frozen.require(
        lock["worker_sha256"] == REDUCER_SHA == frozen.sha(Path(frozen.__file__)),
        "Previously frozen E436 geometry and reducer changed",
    )
    result = frozen.read(
        ROOT / "e435-distilled-beetle-native-readout-result.json", E435_RESULT_SHA
    )
    frozen.require(
        result["raw_owner_receipt_sha256_both_passes"] == E435_RECEIPT_SHA
        and result["exact_owner_raw_file_and_reduction_byte_parity"]
        and result[
            "independent_native_union_core_component_and_disk_area_arithmetic_verified"
        ]
        and result["slot_counts"]["ternopil"] == {"scored": 36, "missing": 0},
        "Frozen E435 run did not reproduce the authorized exact score scope",
    )
    return lock, result


def read_beetle_receipt(root, result, lock):
    owner(root, directory=True)
    owner(root / "raw", directory=True)
    receipt = private_json(root / "score-receipt.private.json", E435_RECEIPT_SHA)
    contract = receipt["raw_probability_contract"]
    cases = {
        f"ternopil-{case}-core-{index:02d}"
        for case in frozen.CASES
        for index in range(9)
    }
    frozen.require(
        receipt["experiment"] == "E435"
        and receipt["protocol_sha256"] == result["protocol_sha256"]
        and receipt["worker_sha256"] == E435_WORKER_SHA
        and receipt["e433_proof_sha256"] == lock["metadata_pins"]["e433"]
        and receipt["e432_strict_assigned_tensor_digest"] == E432_LOADED_STATE_SHA
        and receipt["checkpoint_sha256"] == E432_CHECKPOINT_SHA
        and contract
        == {
            "shape_y_x_channel": [448, 448, 5],
            "dtype": "float32",
            "channels": list(frozen.BEETLE_CLASSES),
            "leading_tie": "lowest_channel_index",
        }
        and len(receipt["slots"]) == 42
        and {key for key in receipt["slots"] if key.startswith("ternopil-")} == cases,
        "Original learned runtime, output axes or frozen Ternopil score slots differ",
    )
    return receipt


def read_mask(source_row):
    path = private_file(
        Path(source_row["normalized_mask"]), source_row["normalized_mask_sha256"]
    )
    with Image.open(path) as image:
        normalized = np.asarray(image)
        frozen.require(
            image.mode == "L"
            and image.size == NATIVE_DIMS
            and image.getexif().get(274, 1) == 1
            and np.all((normalized == 0) | (normalized == 255)),
            "Original exact positive-label mask grid changed",
        )
        return normalized == 255


def read_tilseg(root, case, raw_info):
    path = private_file(root / f"{case}.npz", raw_info["tile_archive_sha256"])
    with np.load(path, allow_pickle=False) as archive:
        frozen.require(
            len(archive.files) == 3
            and set(archive.files) == {"status", "probabilities", "raw_argmax"},
            "Original TILseg score archive changed",
        )
        status, scores, calls = (
            archive[key] for key in ("status", "probabilities", "raw_argmax")
        )
    frozen.verify_tilseg_raw_argmax(status, scores, calls)
    frozen.probability_checks(scores[status == 0], len(frozen.TIL_CLASSES))
    frozen.require(
        int((status == 0).sum()) == raw_info["complete_scored_tiles"]
        and int((status == 1).sum()) == raw_info["complete_blank_tiles"],
        "TILseg availability does not match the original status receipt",
    )
    return status, scores, calls


def read_beetle_cores(root, receipt, case, source_row, reference, reference_sha):
    bindings = receipt["read_sha256"]["ternopil"][case]
    boxes = reference["center_core_bounds_xyxy_quanta_row_major"]
    frozen.require(
        bindings["native_positive_mask_sha256"] == source_row["normalized_mask_sha256"]
        and bindings["native_source_rgb_sha256"] == source_row["source_he_sha256"]
        and bindings["archive_metadata_sha256"] == reference_sha
        and bindings["exact_area_archive_sha256"]
        == reference["exact_area_archive_sha256"],
        "The original E435 source could not be joined to exact TILseg and author areas",
    )
    scores = []
    for index, box in enumerate(boxes):
        slot_id = f"ternopil-{case}-core-{index:02d}"
        slot = receipt["slots"][slot_id]
        frozen.require(
            slot["source_rgb_sha256"] == source_row["source_he_sha256"]
            and slot["core_bounds_xyxy_quanta"] == box
            and Fraction(slot["source_native_pitch_um_fraction"])
            == Fraction(PITCH, 1000),
            "Exact source or native axes of the Ternopil score changed",
        )
        if slot["state"] == "missing":
            frozen.require(
                slot["reason"] == "invalid_author_probability_contract"
                and not any(key.startswith("raw_") for key in slot),
                "A missing frozen BEETLE slot acquired a score",
            )
            scores.append(None)
            continue
        name = f"raw/{slot_id}.npy"
        frozen.require(
            slot["state"] == "scored" and slot["raw_file"] == name,
            "The exact frozen Ternopil raw score path changed",
        )
        path = private_file(root / name, slot["raw_file_sha256"])
        data = np.load(path, allow_pickle=False)
        frozen.require(
            hashlib.sha256(np.ascontiguousarray(data).view(np.uint8)).hexdigest()
            == slot["raw_probability_sha256"],
            "The stored E435 raw probability tensor did not reproduce",
        )
        core = frozen.beetle_core_from_patch(
            data, slot["patch_lower_xy_um_fraction"], box
        )
        frozen.probability_checks(core.reshape(-1, 5), len(frozen.BEETLE_CLASSES))
        scores.append(core.copy())
    return scores


def native_values(tiles, shape):
    """Expand the old native-grid values directly to source pixel coordinates."""
    ygrid = np.arange(shape[0]) // frozen.TIL_TILE_NATIVE
    xgrid = np.arange(shape[1]) // frozen.TIL_TILE_NATIVE
    return tiles[np.ix_(xgrid, ygrid)].T


def independent_core(mask, statuses, calls, til_probabilities, new, bounds, primary):
    """Cross-check integer partitions by projecting source status masks independently."""
    x0, y0, x1, y1 = bounds
    sx, sy = x0 // PITCH, y0 // PITCH
    tx, ty = (x1 + PITCH - 1) // PITCH, (y1 + PITCH - 1) // PITCH
    sl = np.s_[sy:ty, sx:tx]
    base = mask[sl]
    native_status = statuses[sl]
    areas = np.zeros((len(frozen.TIL_STATUS), 2), dtype=np.int64)
    cross = np.zeros((2, 2), dtype=np.int64)
    column = int(new is None)
    all_scored = base & (native_status == 0)
    for status in range(len(frozen.TIL_STATUS)):
        for_status = base & (native_status == status)
        projected = native_area.area_raster(
            for_status,
            bounds,
            frozen.BEETLE_CELL_QUANTA,
            PITCH,
            native_offset_xy=(sx, sy),
        )
        areas[status, column] = int(projected.sum())
        if status == 0 and not column:
            comparable_density = projected
    til_mass = beetle_mass = 0.0
    if new is not None:
        new_top = np.isin(new.argmax(axis=-1), (2, 3))
        til_top = calls[sl] == 0
        for old_call in (0, 1):
            joint = native_area.area_raster(
                all_scored & (til_top == bool(old_call)),
                bounds,
                frozen.BEETLE_CELL_QUANTA,
                PITCH,
                native_offset_xy=(sx, sy),
            )
            cross[old_call, 0] = joint[~new_top].sum()
            cross[old_call, 1] = joint[new_top].sum()
        xa = native_area.native_overlap(mask.shape[1], PITCH, x0, x1)[sx:tx]
        ya = native_area.native_overlap(mask.shape[0], PITCH, y0, y1)[sy:ty]
        til_mass = float(
            ya
            @ (np.where(all_scored, til_probabilities[sl], 0).astype(np.float64) @ xa)
        )
        beetle_mass = float(
            np.sum(comparable_density * new[..., 2:4].sum(axis=-1, dtype=np.float64))
        )
    frozen.require(
        np.array_equal(areas, primary[AREA])
        and np.array_equal(cross, primary[CROSS])
        and math.isclose(til_mass, primary[TIL_MASS], rel_tol=1e-12, abs_tol=1e-6)
        and math.isclose(
            beetle_mass, primary[BEETLE_MASS], rel_tol=1e-12, abs_tol=1e-6
        ),
        "Independent original-output raster support or soft means differ",
    )


def verify_case(mask, assigned, status, scores, calls, cores, new, result):
    status_native = native_values(status, mask.shape)
    calls_native = native_values(calls, mask.shape)
    probability_native = native_values(scores[..., 0], mask.shape)
    for index, bounds in enumerate(cores):
        primary = result["per_core"][index]
        independent_core(
            mask,
            status_native,
            calls_native,
            probability_native,
            new[index],
            bounds,
            primary["full_area_instance"],
        )
        independent_core(
            assigned == index + 1,
            status_native,
            calls_native,
            probability_native,
            new[index],
            bounds,
            primary["assigned_component_area"],
        )


def pool(cases, group):
    rows = [case[group] for case in cases.values()]
    return frozen.summarize(
        sum(np.asarray(row[AREA], dtype=np.int64) for row in rows),
        sum(np.asarray(row[CROSS], dtype=np.int64) for row in rows),
        math.fsum(row[TIL_MASS] for row in rows),
        math.fsum(row[BEETLE_MASS] for row in rows),
    )


def readout(args):
    lock, previous = verify_contract()
    pins = lock["metadata_pins"]
    e416_path = args.e416_root / "receipt.json"
    frozen.verify_metadata(lock, args.e399_join, args.e407_dir, e416_path)
    owner(args.e416_root, directory=True)
    e416 = private_json(e416_path, pins["e416_raw_receipt"])
    by_case = {
        row["case"]: row
        for row in private_json(args.e399_join, pins["e399_private_reader_join"])
    }
    e435 = read_beetle_receipt(args.e435_root, previous, lock)
    cases = {}
    for case in frozen.CASES:
        ref_sha = pins["e407_private_reference"][case]
        reference = private_json(args.e407_dir / f"{case}.json", ref_sha)
        mask = read_mask(by_case[case])
        status, old, calls = read_tilseg(
            args.e416_root, case, e416["completed_cases"][case]
        )
        new = read_beetle_cores(
            args.e435_root, e435, case, by_case[case], reference, ref_sha
        )
        cores = reference["center_core_bounds_xyxy_quanta_row_major"]
        refs = reference["component_reference_arrays"]
        assigned = frozen.assignment_mask(mask, cores, refs, PITCH)
        result = frozen.reduce_field(mask, status, old, new, cores, assigned)
        verify_case(mask, assigned, status, old, calls, cores, new, result)
        historic = previous["ternopil_source_positive_area"]["fields"][case]
        frozen.require(
            result["case_core_instances"]["author_positive_area_quanta2"]
            == historic["core_area_instances"]["expected_positive_area_units"]
            and result["case_assigned_component_cohort"]["author_positive_area_quanta2"]
            == historic["assigned_complete_components"]["all"][
                "expected_positive_area_units"
            ]
            and len(refs)
            == historic["assigned_complete_components"]["all"]["components"]
            and result["unique_geometry_without_duplicated_scores"][
                "unique_fixed_union_positive_area_quanta2"
            ]
            == historic["fixed_core_union_geometry"]["covered_union_area_quanta2"],
            "Original whole-core, deduplicated and native support did not reconcile",
        )
        cases[case] = {
            **result,
            "registered_core_instances": len(cores),
            "scored_beetle_slots": sum(item is not None for item in new),
            "assigned_components": len(refs),
        }
    unique = "unique_geometry_without_duplicated_scores"
    return {
        "experiment": "E436",
        "scope_lock_sha256": SCOPE_SHA,
        "frozen_reducer_sha256": REDUCER_SHA,
        "adapter_sha256": frozen.sha(Path(__file__)),
        "e416_matched_owner_receipt_sha256": pins["e416_raw_receipt"],
        "e435_formal_result_sha256": E435_RESULT_SHA,
        "e435_matched_owner_receipt_sha256": E435_RECEIPT_SHA,
        "matched_tilseg_status_rows": list(frozen.TIL_STATUS),
        "beetle_availability_columns": ["scored", "missing"],
        "joint_raw_epithelial_argmax_axis_order": ["no", "yes"],
        "area_unit_mm2": 1e-12,
        "independent_status_and_argmax_projection_verified_for_36_cores_and_assigned_components": True,
        "rgb_or_lyon_raw_opened": False,
        "pooled_core_instances": pool(cases, CASE_GROUPS[0]),
        "pooled_assigned_component_cohort": pool(cases, CASE_GROUPS[1]),
        "pooled_unique_geometry_coverage_only": {
            key: sum(case[unique][key] for case in cases.values())
            for key in cases[frozen.CASES[0]][unique]
        },
        "equal_donor_median_raw_retention_share_difference": {
            group: float(np.median([case[group][DELTA] for case in cases.values()]))
            for group in CASE_GROUPS
        },
        "source_subject_count": len(cases),
        "registered_core_instances": sum(
            case["registered_core_instances"] for case in cases.values()
        ),
        "assigned_components": sum(
            case["assigned_components"] for case in cases.values()
        ),
        "by_case": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e399-join", type=Path, required=True)
    parser.add_argument("--e407-dir", type=Path, required=True)
    parser.add_argument("--e416-root", type=Path, required=True)
    parser.add_argument("--e435-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    owner(args.out.parent, directory=True)
    os.umask(0o077)
    result = readout(args)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
