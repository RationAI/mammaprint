"""Create a location-private native component ledger from frozen E407/E409 geometry."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from scripts.ml import audit_e409_ternopil_tumor_opening as opening


LOCK_SHA = "864c7707a299122d98471d9b9375ea272ff4c976739c3c9f92fe6e147d6c4204"


def native_shapes(mask):
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int8))
    y, x = np.nonzero(mask)
    selected = labels[y, x]
    n = np.bincount(selected, minlength=count + 1)
    sx = np.bincount(selected, weights=2 * x + 1, minlength=count + 1).astype(np.int64)
    sy = np.bincount(selected, weights=2 * y + 1, minlength=count + 1).astype(np.int64)
    opening.require(
        int(n.sum()) * max(mask.shape) * 2 < 2**53,
        "Exact centroid sums exceed numeric capacity",
    )
    return n, sx, sy, ndimage.find_objects(labels)


def separated_pair(target, control):
    a, b = target["native_positive_cells"], control["native_positive_cells"]
    if max(a, b) > 2 * min(a, b):
        return False
    ac, bc = (
        target["twice_centroid_numerator_xy"],
        control["twice_centroid_numerator_xy"],
    )
    dx, dy = (ax * b - bx * a for ax, bx in zip(ac, bc, strict=True))
    if opening.PITCH**2 * (dx**2 + dy**2) < (110000 * (2 * a * b)) ** 2:
        return False
    al, at, ar, ab = target["native_bounds_xyxy_half_open"]
    bl, bt, br, bb = control["native_bounds_xyxy_half_open"]
    gap_x, gap_y = max(al - br, bl - ar, 0), max(at - bb, bt - ab, 0)
    return opening.PITCH**2 * (gap_x**2 + gap_y**2) >= 55_000**2


def pair_summary(rows):
    adjusted, raw = opening.OPENINGS

    def outcome(r, support, branch):
        return r["retained_area_quanta2"][support][branch]

    candidate = [
        r
        for r in rows
        if r["native_area_quanta2"] >= 100 * opening.CELL_AREA
        and outcome(r, "any_overlap", adjusted) == 0
    ]
    reference = [r for r in rows if outcome(r, "full_support", adjusted) > 0]
    links = [(t, c) for t in candidate for c in reference if separated_pair(t, c)]
    robust = [
        (t, c)
        for t, c in links
        if outcome(t, "any_overlap", raw) == 0 and outcome(c, "full_support", raw) > 0
    ]
    return {
        "target_ge100_erased_even_any_overlap_adjusted": len(candidate),
        "e407_complete_nonzero_full_support_adjusted_controls": len(reference),
        "targets_with_size_and_separation_matched_control": len(
            {t["native_label"] for t, _ in links}
        ),
        "possible_control_target_pairs": len(links),
        "matched_targets_stable_in_both_opening_placements": len(
            {t["native_label"] for t, _ in robust}
        ),
        "possible_pairs_stable_in_both_opening_placements": len(robust),
        "pairs_with_control_fully_untrimmed_under_full_support": sum(
            outcome(c, "full_support", adjusted) == c["native_area_quanta2"]
            for _, c in links
        ),
        "pairs_with_control_fully_untrimmed_under_any_overlap": sum(
            outcome(c, "any_overlap", adjusted) == c["native_area_quanta2"]
            for _, c in links
        ),
    }


def case_ledger(source, spec, private_ref):
    path = opening.pinned(
        Path(source["normalized_mask"]), source["normalized_mask_sha256"], private=True
    )
    with Image.open(path) as image:
        native = np.asarray(image) == 255
    components, centers_x, centers_y, extents = native_shapes(native)
    records = spec["component_reference_arrays"]
    cores = []
    area_archive = opening.pinned(
        private_ref / spec["exact_area_archive"],
        spec["exact_area_archive_sha256"],
        private=True,
    )
    with np.load(area_archive, allow_pickle=False) as arrays:
        for box, key in zip(
            spec["center_core_bounds_xyxy_quanta_row_major"],
            spec["full_core_arrays_row_major"],
            strict=True,
        ):
            mapped, _, _ = opening.core_openings(native, np.asarray(box), arrays[key])
            cores.append(mapped)
        observations = opening.by_component(arrays, records, cores)
    rows = []
    for r, observation in zip(records, observations, strict=True):
        label = r["native_component_label"]
        count = int(components[label])
        yr, xr = extents[label - 1]
        opening.require(
            count == r["native_component_positive_cells"]
            and count * opening.PITCH**2 == observation["native_area_quanta2"],
            "Native component identity changed",
        )
        rows.append(
            {
                "native_label": label,
                "native_positive_cells": count,
                "native_bounds_xyxy_half_open": [xr.start, yr.start, xr.stop, yr.stop],
                "twice_centroid_numerator_xy": [
                    int(centers_x[label]),
                    int(centers_y[label]),
                ],
                "centroid_native_pixel_edge_xy": [
                    int(centers_x[label]) / (2 * count),
                    int(centers_y[label]) / (2 * count),
                ],
                "assigned_core_index": r["core_index_row_major_zero_based"],
                **observation,
            }
        )
    return rows, opening.summarize_components(observations)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "ledger-lock",
        "opening-lock",
        "opening-result",
        "operator-join",
        "e407-reference",
        "output",
    ):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    supplement = json.loads(opening.pinned(args.ledger_lock, LOCK_SHA).read_bytes())
    rules = json.loads(
        opening.pinned(
            args.opening_lock, supplement["base_protocol_sha256"]
        ).read_bytes()
    )
    opening.pinned(Path(opening.__file__), supplement["base_worker_sha256"])
    result = json.loads(args.opening_result.read_bytes())
    opening.require(
        result["lock_sha256"] == opening.LOCK_SHA
        and result["worker_sha256"] == supplement["base_worker_sha256"],
        "E409 outcome receipt changed",
    )
    operator = json.loads(
        opening.pinned(
            args.operator_join, rules["e399_operator_join_sha256"], private=True
        ).read_bytes()
    )
    cases, feasibility = {}, {}
    for row in sorted(operator, key=lambda x: x["case"]):
        case = row["case"]
        path = args.e407_reference / f"{case}.json"
        spec = json.loads(
            opening.pinned(
                path, rules["e407_case_geometry_json_sha256"][case], private=True
            ).read_bytes()
        )
        components, aggregate = case_ledger(row, spec, args.e407_reference)
        opening.require(
            aggregate == result["cases"][case]["components"],
            "Ledger did not exactly reproduce E409 component summaries",
        )
        cases[case] = {
            "operator_alias": row["alias"],
            "normalized_mask_sha256": row["normalized_mask_sha256"],
            "components": components,
        }
        feasibility[case] = pair_summary(components)
    ledger = {
        "experiment": "E409",
        "private_reference_geometry_only": True,
        "opening_aggregate_sha256": opening.sha(args.opening_result),
        "supplement_lock_sha256": LOCK_SHA,
        "nominal_native_pitch_um": 0.254,
        "area_quanta2_per_um2": opening.CELL_AREA,
        "same_field_pair_feasibility": feasibility,
        "cases": cases,
    }
    with args.output.open("x") as output:
        output.write(
            json.dumps(ledger, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    print(json.dumps(feasibility, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
