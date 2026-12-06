"""Summarize the frozen TILseg scored author components and matched pairs."""

import argparse
import math
import os
from pathlib import Path
from statistics import median

from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "outputs/mask-error-driven-loop-20261205"
LOCK_NAME = "e419-tilseg-small-component-lock.json"
LOCK_SHA = "1dfc9702e2c2e89443a7242a1056b66dcd859ad3168f6b4721ad7084c728a51c"


def private_read(path, pin):
    require(
        (path.stat().st_mode & 0o077) == 0 and not path.is_symlink(),
        "Expected an exact private input",
    )
    return read(path, pin)


def measured(components):
    areas = [item["native_area_by_tile_status_cells"]["scored"] for item in components]
    means = [item["weighted_broad_epithelium_mean"] for item in components]
    scored = sum(areas)
    total = sum(item["native_area_cells"] for item in components)
    require(
        all((n > 0) == (p is not None) for n, p in zip(areas, means, strict=True))
        and 0 <= scored <= total,
        "Component continuous score was inconsistent with scored support",
    )
    argmax = sum(
        item["raw_argmax_native_positive_area_cells"]["broad_epithelium"]
        for item in components
    )
    require(0 <= argmax <= scored, "Raw epithelial area exceeds the scored denominator")
    return {
        "components": len(components),
        "scored_components": sum(n > 0 for n in areas),
        "native_positive_cells": total,
        "scored_native_positive_cells": scored,
        "unavailable_native_positive_cells": total - scored,
        "native_positive_cells_raw_epithelium_argmax": argmax,
        "epithelium_argmax_fraction_on_scored_support": argmax / scored
        if scored
        else None,
        "area_weighted_mean_epithelium": (
            math.fsum(n * p for n, p in zip(areas, means, strict=True) if p is not None)
            / scored
            if scored
            else None
        ),
        "equal_component_median_epithelium": median(p for p in means if p is not None)
        if scored
        else None,
    }


def row_with_context(item, reading, native_pixel_um):
    stats = measured([item])
    return {
        "native_component_area_um2": item["native_area_cells"] * native_pixel_um**2,
        "scored_native_positive_cells": stats["scored_native_positive_cells"],
        "area_weighted_mean_epithelium": stats["area_weighted_mean_epithelium"],
        "epithelium_argmax_fraction_on_scored_support": stats[
            "epithelium_argmax_fraction_on_scored_support"
        ],
        "closed_blind_center_read": reading["central_pattern"],
        "closed_blind_center_gradable": reading["detail_gradable"],
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("public-readout", "private-readout", "view-binding", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--public-readout-sha256", required=True)
    parser.add_argument("--private-readout-sha256", required=True)
    args = parser.parse_args()
    lock = read(REPORT / LOCK_NAME, LOCK_SHA)
    public = read(args.public_readout, args.public_readout_sha256)
    private = private_read(args.private_readout, args.private_readout_sha256)
    views = private_read(args.view_binding, lock["e411_private_view_binding_sha256"])[
        "owner_only_role_and_source_mapping"
    ]
    closed = read(
        REPORT / "e414-ternopil-opening-blind-review.json",
        lock["e414_closed_aggregate_sha256"],
    )["source_cases"]
    require(
        public["exact_two_raw_cpu_replays_byte_identical"] is True
        and public["uses_no_outside_label_negatives"] is True
        and public["lock_sha256"]
        == private["lock_sha256"]
        == lock["e416_protocol_sha256"]
        and set(views) == set(closed) == set(private["cases"]) == set(public["cases"]),
        "Expected only the exact frozen learned score readback and original cases",
    )
    strata = {"lt_100_um2": [], "100_to_lt_400_um2": [], "ge_400_um2": []}
    pairs, fields, all_items = {}, {}, []
    pitch = lock["scale_nominal_um_per_native_px"]
    a, b = [v * 1_000_000 for v in lock["areas_um2"]]
    native_cell_area = round(pitch * 1000) ** 2
    for case in sorted(views):
        items = private["cases"][case]["component_stats_by_native_label"]
        labels = {row["native_component_label"]: row for row in items}
        expected = public["cases"][case]["e407_complete_components_selected"]
        fields[case] = measured(items)
        require(
            len(items) == len(labels) == public["cases"][case]["components_total"]
            and fields[case]["native_positive_cells"] == expected["native_area_cells"]
            and fields[case]["scored_native_positive_cells"]
            == expected["native_area_by_tile_status_cells"]["scored"]
            and fields[case]["native_positive_cells_raw_epithelium_argmax"]
            == expected["raw_argmax_native_positive_area_cells"]["broad_epithelium"]
            and abs(
                fields[case]["area_weighted_mean_epithelium"]
                - expected["weighted_broad_epithelium_mean"]
            )
            < 1e-12,
            "Private exact area and probability sums differ from the frozen public experiment",
        )
        all_items.extend(items)
        for item in items:
            area = item["native_area_cells"] * native_cell_area
            if area < a:
                strata["lt_100_um2"].append(item)
            elif area < b:
                strata["100_to_lt_400_um2"].append(item)
            else:
                strata["ge_400_um2"].append(item)
        pairs[case] = {}
        for role, binding in views[case]["role_mapping"].items():
            item = labels[binding["component_native_label"]]
            require(
                item["native_area_cells"] * native_cell_area
                == binding["exact_component_native_area_quanta2"],
                "The originally matched source component area changed",
            )
            reading = closed[case]["matched_views"][role]
            pairs[case][role] = row_with_context(item, reading, pitch)
    require(len(all_items) == 433, "The original complete-component roster changed")
    write(
        args.output,
        {
            "experiment": "E419",
            "protocol_sha256": LOCK_SHA,
            "worker_sha256": hash_file(Path(__file__)),
            "e416_public_readout_sha256": args.public_readout_sha256,
            "e416_private_readout_sha256": args.private_readout_sha256,
            "pooled": measured(all_items),
            "size_bins": {name: measured(items) for name, items in strata.items()},
            "fields": fields,
            "frozen_pairs": pairs,
            "new_model_forwards": 0,
            "h_and_e_pixels_read": 0,
        },
    )


if __name__ == "__main__":
    main()
