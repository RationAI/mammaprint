"""Bound geometric effects of the released TIAger opening on author tumor labels."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from scripts.ml import audit_e398_tiger_oracle_opening as released
from scripts.ml import audit_e407_ternopil_components as reference


LOCK_SHA = "35d0ba096c8557b2098efc9701249f86311c35d4cc9c972bf528c9fb6da6b6e5"
CELL_AREA = 1_000_000
PITCH = 254
CORE_SLICE = (slice(128, 384), slice(128, 384))
SIZE_EDGES = (0, 100 * CELL_AREA, 400 * CELL_AREA)
SIZE_KEYS = ("lt100_um2", "100_to_lt400_um2", "ge400_um2")
BAND_EDGES = (0, 2, 5, 15)
BAND_KEYS = ("lt2_um", "2_to_lt5_um", "5_to_lt15_um", "ge15_um")
RULES = ("full_support", "any_overlap")
OPENINGS = ("translation_adjusted_10x10", "released_raw_10x10")
CASES = ("ID0002", "ID0004", "ID0005", "ID0006")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, digest, *, private=False):
    require(
        not path.is_symlink()
        and (not private or path.stat().st_mode & 0o077 == 0)
        and sha(path) == digest,
        f"Input changed for {path.name}",
    )
    return path


def total_rows(rows):
    return {
        key: total_rows([r[key] for r in rows])
        if isinstance(value, dict)
        else sum(r[key] for r in rows)
        for key, value in rows[0].items()
    }


def binary_from_area(area, rule):
    if rule == "full_support":
        return area == CELL_AREA
    require(rule == "any_overlap", "Unexpected rasterization")
    return area > 0


def area_measurement(area, input_core, output_core, center_distances):
    removed = input_core & ~output_core
    appeared = output_core & ~input_core
    bands = np.searchsorted(BAND_EDGES, center_distances, side="right") - 1
    tiers = {
        "mixed_author_unclassified": (area > 0) & (area < CELL_AREA),
        "wholly_author_positive": area == CELL_AREA,
        "wholly_unclassified": area == 0,
    }
    return {
        "author_positive_area_quanta2": int(area.sum()),
        "input_selected_author_area_quanta2": int(area[input_core].sum()),
        "output_author_area_quanta2": int(area[output_core].sum()),
        "output_unclassified_area_quanta2": int((CELL_AREA - area[output_core]).sum()),
        "new_unclassified_area_quanta2": int((CELL_AREA - area[appeared]).sum()),
        "input_author_area_removed_quanta2": int(area[removed].sum()),
        "new_author_positive_area_quanta2": int(area[appeared].sum()),
        "removed_input_cells_by_exact_cell_support": {
            name: int((removed & tier).sum()) for name, tier in tiers.items()
        },
        "new_output_cells_by_exact_cell_support": {
            name: int((appeared & tier).sum()) for name, tier in tiers.items()
        },
        "removed_input_author_area_by_raster_center_boundary_band_quanta2": {
            name: int(area[removed & (bands == index)].sum())
            for index, name in enumerate(BAND_KEYS)
        },
    }


def core_openings(native, rect, prior_core):
    # TIAger opens the 512-cell input before retaining the central 256 cells.
    # The core is 128 cells from the parent border, so the 10-cell E398 halo holds.
    parent_box = rect + np.array([-128000, -128000, 128000, 128000])
    fraction = reference.area_raster(native, parent_box, 1000, PITCH)
    require(
        fraction.shape == (512, 512)
        and np.array_equal(fraction[CORE_SLICE], prior_core),
        "Full parent and exact E407 core are not on the same lattice",
    )
    halo = np.zeros_like(fraction, dtype=bool)
    halo[10:-10, 10:-10] = True
    require(halo[CORE_SLICE].all(), "Opening core exceeds full-input halo")
    maps, measurements, shift = {}, {}, {}
    for rule in RULES:
        pred = binary_from_area(fraction, rule)
        raw, balanced, _, _, _ = released.opening(pred, halo)
        require(
            np.array_equal(raw[CORE_SLICE], balanced[127:383, 127:383]),
            "Exact raw shift failed in a fixed core",
        )
        distance = ndimage.distance_transform_edt(pred)[CORE_SLICE]
        maps[rule] = {OPENINGS[0]: balanced[CORE_SLICE], OPENINGS[1]: raw[CORE_SLICE]}
        measurements[rule] = {
            name: area_measurement(prior_core, pred[CORE_SLICE], output, distance)
            for name, output in maps[rule].items()
        }
        raw_only = raw[CORE_SLICE] & ~balanced[CORE_SLICE]
        balanced_only = balanced[CORE_SLICE] & ~raw[CORE_SLICE]
        shift[rule] = {
            "raw_only_author_area_quanta2": int(prior_core[raw_only].sum()),
            "raw_only_unclassified_area_quanta2": int(
                (CELL_AREA - prior_core[raw_only]).sum()
            ),
            "adjusted_only_author_area_quanta2": int(prior_core[balanced_only].sum()),
            "adjusted_only_unclassified_area_quanta2": int(
                (CELL_AREA - prior_core[balanced_only]).sum()
            ),
        }
    for kind in OPENINGS:
        require(
            np.all(maps[RULES[0]][kind] <= maps[RULES[1]][kind]),
            "Opening is not monotone across exact raster support bounds",
        )
    return maps, measurements, shift


def isolated_seed(component_area, rule):
    binary = binary_from_area(component_area, rule).astype(np.uint8)
    eroded = cv2.erode(
        binary,
        released.KERNEL,
        anchor=(5, 5),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return bool(eroded.any())


def by_component(arrays, records, cores):
    metrics = []
    for r in records:
        area = arrays[r["exact_area_array"]]
        core_i = r["core_index_row_major_zero_based"]
        x0, y0, x1, y1 = r["core_cells_xyxy_half_open"]
        n = r["native_component_positive_cells"] * PITCH**2
        require(
            area.shape == (y1 - y0, x1 - x0) and area.sum() == n,
            "Native component reference shape or area differs",
        )
        retained = {
            rule: {
                kind: int(area[cores[core_i][rule][kind][y0:y1, x0:x1]].sum())
                for kind in OPENINGS
            }
            for rule in RULES
        }
        require(
            all(
                0 <= retained[RULES[0]][kind] <= retained[RULES[1]][kind] <= n
                for kind in OPENINGS
            ),
            "Component retained area violates exact support bounds",
        )
        metrics.append(
            {
                "native_area_quanta2": n,
                "retained_area_quanta2": retained,
                "isolated_seed": {rule: isolated_seed(area, rule) for rule in RULES},
            }
        )
    return metrics


def summarize_components(rows):
    def summary(group):
        result = {
            "components": len(group),
            "native_area_quanta2": sum(r["native_area_quanta2"] for r in group),
        }
        for kind in OPENINGS:
            record = {}
            for rule in RULES:
                kept = [v["retained_area_quanta2"][rule][kind] for v in group]
                record[rule] = {
                    "erased_components": sum(k == 0 for k in kept),
                    "partially_retained_components": sum(
                        0 < k < r["native_area_quanta2"]
                        for k, r in zip(kept, group, strict=True)
                    ),
                    "fully_retained_components": sum(
                        k == r["native_area_quanta2"]
                        for k, r in zip(kept, group, strict=True)
                    ),
                    "retained_native_area_quanta2": sum(kept),
                    "components_with_isolated_10x10_seed": sum(
                        v["isolated_seed"][rule] for v in group
                    ),
                    "union_overlap_survives_without_isolated_seed": sum(
                        k > 0 and not v["isolated_seed"][rule]
                        for k, v in zip(kept, group, strict=True)
                    ),
                }
            stable_erased = record[RULES[1]]["erased_components"]
            stable_present = len(group) - record[RULES[0]]["erased_components"]
            record["raster_stability"] = {
                "erased_even_with_any_overlap": stable_erased,
                "retained_even_with_full_support": stable_present,
                "partial_cell_dependent_survival": len(group)
                - stable_erased
                - stable_present,
            }
            result[kind] = record
        result["component_erasure_status_changed_by_raw_placement"] = {
            rule: sum(
                (r["retained_area_quanta2"][rule][OPENINGS[0]] > 0)
                != (r["retained_area_quanta2"][rule][OPENINGS[1]] > 0)
                for r in group
            )
            for rule in RULES
        }
        return result

    result = {"all": summary(rows)}
    for i, key in enumerate(SIZE_KEYS):
        low = SIZE_EDGES[i]
        high = SIZE_EDGES[i + 1] if i + 1 < len(SIZE_EDGES) else float("inf")
        result[key] = summary(
            [r for r in rows if low <= r["native_area_quanta2"] < high]
        )
    return result


def fixture():
    released.fixture()
    fractions = np.zeros((80, 80), dtype=np.int64)
    fractions[21:31, 24:34] = CELL_AREA
    fractions[21, 24] = 100_000
    fractions[31:40, 45:54] = CELL_AREA
    halo = np.zeros_like(fractions, dtype=bool)
    halo[10:-10, 10:-10] = True
    full, any_overlap = (
        released.opening(binary_from_area(fractions, r), halo)[1] for r in RULES
    )
    require(
        full.sum() == 0
        and any_overlap.sum() == 100
        and not any_overlap[31:40, 45:54].any(),
        "Partial cell and undersized island fixtures failed",
    )


def execute(args, rules):
    pinned(Path(released.__file__), rules["e398_worker_sha256"])
    pinned(Path(reference.__file__), rules["e407_worker_sha256"])
    pinned(args.e398, rules["e398_result_sha256"])
    old = json.loads(pinned(args.e407, rules["e407_result_sha256"]).read_bytes())
    operator = json.loads(
        pinned(
            args.operator_join, rules["e399_operator_join_sha256"], private=True
        ).read_bytes()
    )
    require(
        tuple(sorted(r["case"] for r in operator)) == CASES, "Unexpected frozen cases"
    )
    fixture()
    cases, pooled_components, pooled_cores, pooled_shift = {}, [], [], []
    for r in sorted(operator, key=lambda x: x["case"]):
        case = r["case"]
        spec = json.loads(
            pinned(
                args.e407_reference / f"{case}.json",
                rules["e407_case_geometry_json_sha256"][case],
                private=True,
            ).read_bytes()
        )
        require(
            spec["case"] == case
            and spec["normalized_native_mask_sha256"] == r["normalized_mask_sha256"]
            and spec["fraction_denominator_per_1um_cell"] == CELL_AREA
            and spec["coordinate_unit_um"] == 0.001,
            "E407 fractional reference provenance differs",
        )
        coords = np.array(spec["center_core_bounds_xyxy_quanta_row_major"])
        require(
            np.array_equal(
                coords, reference.grid((4096 * PITCH, 3286 * PITCH), 512000, 256000)
            ),
            "E407 fixed core geometry changed",
        )
        pinned(Path(r["original_mask"]), r["original_mask_sha256"], private=True)
        with Image.open(
            pinned(
                Path(r["normalized_mask"]), r["normalized_mask_sha256"], private=True
            )
        ) as image:
            require(
                image.mode == "L" and image.size == (4096, 3286),
                "Native mask geometry differs",
            )
            raw = np.asarray(image)
        require(
            np.logical_or(raw == 0, raw == 255).all(),
            "Input mask was not canonical binary",
        )
        native = raw == 255
        core_maps, core_measurements, shift_measurements = [], [], []
        with np.load(
            pinned(
                args.e407_reference / spec["exact_area_archive"],
                spec["exact_area_archive_sha256"],
                private=True,
            ),
            allow_pickle=False,
        ) as arrays:
            for rect, key in zip(
                coords, spec["full_core_arrays_row_major"], strict=True
            ):
                maps, core_row, shift_row = core_openings(native, rect, arrays[key])
                core_maps.append(maps)
                core_measurements.append(core_row)
                shift_measurements.append(shift_row)
            components = by_component(
                arrays, spec["component_reference_arrays"], core_maps
            )
        require(
            len(components)
            == old["cases"][case]["complete_in_fixed_core_deduplicated"]["components"]
            and sum(r["native_area_quanta2"] for r in components)
            == old["cases"][case]["complete_component_retained_area_quanta2"],
            "Frozen exact reference component denominator differs",
        )
        pooled_components.extend(components)
        pooled_cores.extend(core_measurements)
        pooled_shift.extend(shift_measurements)
        cases[case] = {
            "components": summarize_components(components),
            "core_instances": total_rows(core_measurements),
            "raw_vs_adjusted_shift": total_rows(shift_measurements),
        }
    require(
        len(pooled_components) == 433 and len(pooled_cores) == 36,
        "Frozen pooled denominators differ",
    )
    return {
        "experiment": "E409",
        "lock_sha256": LOCK_SHA,
        "worker_sha256": sha(Path(__file__)),
        "opencv_version": cv2.__version__,
        "coordinate_unit_um": 0.001,
        "component_size_bands_original_nominal_area": list(SIZE_KEYS),
        "core_instance_count": len(pooled_cores),
        "raw_displacement_cells_xy_verified_every_core": [1, 1],
        "monotone_full_to_any_support_verified_every_core": True,
        "fractional_reference_match_exact_every_core": True,
        "source_rgb_or_model_opened": False,
        "pooled_components": summarize_components(pooled_components),
        "pooled_core_instances": total_rows(pooled_cores),
        "pooled_raw_vs_adjusted_shift": total_rows(pooled_shift),
        "cases": cases,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "e398", "e407", "operator-join", "e407-reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    rules = json.loads(pinned(args.lock, LOCK_SHA).read_bytes())
    result = execute(args, rules)
    with args.output.open("x") as output:
        output.write(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
