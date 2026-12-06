"""Replay TIAger's released square opening on the three sealed TIGER label masks."""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import shapely
from scipy.ndimage import maximum_filter, minimum_filter

from scripts.ml import audit_e158_tiger_regional_compartments as geometry
from scripts.ml import audit_e161_tiger_held_regions as held
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)
from scripts.preprocessing import prepare_e161_tiger_blind_fields as released


LOCK_SHA = "19eaa2054d19ca82737cfbc7852f7aaa153112900ca92af99d5b9a9010173020"
ROOT = Path("outputs/mask-error-driven-loop-20261205")
KERNEL = np.ones((10, 10))


def opening(foreground, halo):
    pred = np.uint8(foreground > 0.20)
    original = cv2.morphologyEx(pred, cv2.MORPH_OPEN, KERNEL).astype(bool)
    independent = maximum_filter(
        minimum_filter(pred, size=10, mode="constant", cval=1),
        size=10,
        mode="constant",
        cval=0,
    )
    erosion = cv2.erode(pred, KERNEL, anchor=(5, 5))
    balanced = cv2.dilate(erosion, KERNEL, anchor=(4, 4)).astype(bool)
    zero = cv2.morphologyEx(
        pred, cv2.MORPH_OPEN, KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)
    replicate = cv2.morphologyEx(
        pred, cv2.MORPH_OPEN, KERNEL, borderType=cv2.BORDER_REPLICATE
    ).astype(bool)
    require(
        np.array_equal(independent, original)
        and np.array_equal(original[halo], zero[halo])
        and np.array_equal(original[halo], replicate[halo])
        and np.array_equal(
            np.roll(original, (-1, -1), axis=(0, 1))[halo], balanced[halo]
        )
        and not np.any(balanced & halo & ~foreground),
        "Independent default arithmetic, full-input halo or anchor checks disagree",
    )
    return original, balanced, erosion.astype(bool), zero, replicate


def fixture():
    mask = np.zeros((80, 80), bool)
    mask[21:48, 26:59] = True
    halo = np.zeros_like(mask)
    halo[10:-10, 10:-10] = True
    default, balanced, _, _, _ = opening(mask, halo)
    require(
        np.array_equal(default, np.roll(mask, (1, 1), axis=(0, 1)))
        and np.array_equal(mask, balanced),
        "Even-kernel placement fixture changed",
    )
    return {
        "fixture_sides_xy_um": [33, 27],
        "original_anchor_shift_xy_um": [1, 1],
        "original_lost_pixels": int(np.count_nonzero(mask & ~default)),
        "original_new_pixels": int(np.count_nonzero(default & ~mask)),
        "balanced_lost_pixels": int(np.count_nonzero(mask & ~balanced)),
    }


def rasterize(region, references, x, y):
    shapes = {"roi": region} | references
    masks = {}
    for name, shape in shapes.items():
        shapely.prepare(shape)
        pixels = shapely.contains_xy(shape, x[None, :], y[:, None])
        geometry.check_region_raster(shape, pixels, x, y)
        masks[name] = pixels
    roi = masks.pop("roi")
    return roi, {name: mask & roi for name, mask in masks.items()}


def blocks_all(subgrid):
    height, width = subgrid.shape
    return (
        subgrid[: height // 2 * 2, : width // 2 * 2]
        .reshape(height // 2, 2, width // 2, 2)
        .all(axis=(1, 3))
    )


def enrollment(field, original_lock, native, raster):
    native_roi, labels = native
    counts = np.sum(np.stack(list(labels.values())), axis=0)
    metadata = field["selected_metadata"]
    require(
        metadata["label_qualified"]
        and metadata["exact_roi_bbox_match"]
        and int((labels[geometry.CLASSES[0]] & labels[geometry.CLASSES[1]]).sum())
        == metadata["raw_joint_tumor_stroma_overlap_pixels"],
        "Original authored ROI or independent overlap count changed",
    )
    parts = original_lock["geometry_policy"]
    owner, _ = held.model_grid(raster.shape[1], raster.shape[0])
    results = {}
    for name, code in parts["class_codes"].items():
        stable = held.context_stable(labels[name] & (counts == 1) & (owner >= 0))
        total, agree = int(stable.sum()), int((stable & (raster == code)).sum())
        require(
            total == metadata["stable_exclusive_context_pixel_centers_by_class"][name]
            and total >= parts["required_stable_e160_exclusive_pixel_centers_per_class"]
            and agree / total
            >= parts["stable_exclusive_nominal_release_mask_minimum_agreement"],
            "Native XML and released scalar alignment gate did not reproduce",
        )
        results[name] = {"stable_centers": total, "raster_agree_centers": agree}
    confirmed = native_roi & (counts == 1) & labels[geometry.CLASSES[0]] & (raster == 1)
    return results, confirmed


def area_measurement(source, output, domain):
    eligible = int((source & domain).sum())
    lost = int((source & ~output & domain).sum())
    new = int((~source & output & domain).sum())
    return {
        "original_tumor_area_um2": eligible,
        "retained_original_tumor_area_um2": eligible - lost,
        "lost_original_tumor_area_um2": lost,
        "new_positive_area_um2": new,
        "lost_original_tumor_fraction": lost / eligible if eligible else None,
    }


def by_component(foreground, halo, default, balanced, eroded):
    count, labels = cv2.connectedComponents(foreground.astype(np.uint8), connectivity=8)
    original = np.bincount(labels[foreground], minlength=count)[1:]
    core = np.bincount(labels[foreground & halo], minlength=count)[1:]
    both = {
        "default": np.bincount(labels[foreground & halo & default], minlength=count)[
            1:
        ],
        "anchor_balanced": np.bincount(
            labels[foreground & halo & balanced], minlength=count
        )[1:],
    }
    seed = np.bincount(labels[eroded & foreground], minlength=count)[1:] > 0
    complete = original == core
    require(
        original.sum() == foreground.sum()
        and np.array_equal(both["anchor_balanced"][complete] > 0, seed[complete]),
        "Component area closure or square seed equivalence failed",
    )
    groups = {
        "all": complete,
        "area_0_to_lt100_um2": complete & (original < 100),
        "area_100_to_lt400_um2": complete & (original >= 100) & (original < 400),
        "area_at_least_400_um2": complete & (original >= 400),
        "without_a_10_by_10_square_seed": complete & ~seed,
        "with_a_10_by_10_square_seed": complete & seed,
    }
    result = {}
    for name, group in groups.items():
        result[name] = {
            "original_components": int(group.sum()),
            "original_area_um2": int(original[group].sum()),
        } | {
            kind: {
                "components_fully_lost": int((group & (kept == 0)).sum()),
                "components_partially_lost": int(
                    (group & (kept > 0) & (kept < original)).sum()
                ),
                "original_area_lost_um2": int((original[group] - kept[group]).sum()),
            }
            for kind, kept in both.items()
        }
    return {
        "full_components_inside_halo": result,
        "edge_censored_components": int((~complete).sum()),
        "edge_censored_original_area_um2": int(original[~complete].sum()),
    }


def boundaries(shape, source, halo, x, y, default, balanced, lower_bounds):
    yy, xx = np.where(source & halo)
    distance, checked, error = geometry.boundary_distance(shape, x[xx], y[yy])
    bands = np.searchsorted(lower_bounds, distance * 0.5, side="right") - 1
    result = []
    for band, lower in enumerate(lower_bounds):
        subset = bands == band
        n = int(subset.sum())
        lost = int(np.count_nonzero(~default[yy[subset], xx[subset]]))
        balanced_lost = int(np.count_nonzero(~balanced[yy[subset], xx[subset]]))
        result.append(
            {
                "lower_um_inclusive": lower,
                "original_tumor_area_um2": n,
                "default_area_lost_um2": lost,
                "anchor_balanced_area_lost_um2": balanced_lost,
            }
        )
    return {
        "bands": result,
        "independent_exact_segment_checks": checked,
        "max_segment_distance_difference_native_px": float(error),
    }


def evaluate_field(lock, original_lock, field, groups, record, directory):
    private = field["roi"]
    x0, y0, x1, y1 = private["roi_xyxy_on_released_grid"]
    w, h = private["roi_shape_xy"]
    require((w, h) == (x1 - x0, y1 - y0), "Exact source region dimensions changed")
    raster = released.native_pixels(directory / "mask.png", record["mask"], (w, h), "L")
    xml = field["source_xml"]
    region, reference = geometry.xml_regions(
        geometry.hashed_bytes(Path(xml["archive_path"]), xml["sha256"]),
        (x0, y0, x1, y1),
        groups,
        local_tissue_only=True,
    )
    native = rasterize(
        region, reference, x0 + np.arange(w) + 0.5, y0 + np.arange(h) + 0.5
    )
    checks, native_confirmed = enrollment(field, original_lock, native, raster)
    x, y = x0 + 1 + 2 * np.arange(w // 2), y0 + 1 + 2 * np.arange(h // 2)
    roi, maps = rasterize(region, reference, x, y)
    available = roi & blocks_all(native[0])
    foreground = maps[geometry.CLASSES[0]] & available
    confirmed = foreground & blocks_all(native_confirmed)
    halo = minimum_filter(available, size=21, mode="constant", cval=0)
    require(foreground.any() and (foreground & halo).any(), "Empty tumor label support")
    default, balanced, eroded, zero, replicate = opening(foreground, halo)
    coverage = {
        "whole_complete_native_pixel_blocks": int(available.sum()),
        "inside_full_input_halo": int(halo.sum()),
        "dropped_partial_1um_edge_cells_xy": [w % 2, h % 2],
        "authored_union_area_um2_in_halo": int((foreground & halo).sum()),
        "scalar_and_exclusive_xml_agreement_area_um2_in_halo": int(
            (confirmed & halo).sum()
        ),
    }
    return {
        "original_0p5um_enrollment": checks,
        "coverage": coverage,
        "whole_roi_default": area_measurement(foreground, default, available),
        "whole_roi_zero": area_measurement(foreground, zero, available),
        "whole_roi_replicate": area_measurement(foreground, replicate, available),
        "whole_roi_padding_pixel_differences_vs_default": {
            "zero": int(((zero != default) & available).sum()),
            "replicate": int(((replicate != default) & available).sum()),
        },
        "common_halo_default": area_measurement(foreground, default, halo),
        "common_halo_anchor_balanced": area_measurement(foreground, balanced, halo),
        "matched_exclusive_support_halo_default": area_measurement(
            foreground, default, halo & confirmed
        ),
        "matched_exclusive_support_halo_anchor_balanced": area_measurement(
            foreground, balanced, halo & confirmed
        ),
        "components": by_component(foreground, halo, default, balanced, eroded),
        "authored_contour_boundary": boundaries(
            reference[geometry.CLASSES[0]],
            foreground,
            halo,
            x,
            y,
            default,
            balanced,
            lock["boundary_bands_um"],
        ),
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "scope", "acquired", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    lock = read(args.lock, LOCK_SHA)
    pins = lock["pins"]
    require(
        all(
            hash_file(Path(module.__file__)) == pins[key]
            for module, key in (
                (geometry, "e158_geometry_worker"),
                (held, "e161_geometry_worker"),
                (released, "e161_receipt_worker"),
            )
        )
        and hash_file(ROOT / "e391-invasive-island-stroma-release-audit.md")
        == pins["e391_release_audit"],
        "Original verified geometry or published method receipt changed",
    )
    read(ROOT / "e160-tiger-family-label-gate.json", pins["e160_aggregate"])
    read(ROOT / "e161-tiger-held-regional-replay.json", pins["e161_geometry_receipt"])
    original_lock = read(
        ROOT / "e161-tiger-held-regional-replay-lock.json", pins["e161_geometry_lock"]
    )
    require(
        original_lock["e160_selected_scope_sha256"] == pins["e160_private_scope"]
        and original_lock["geometry_policy"]["native_nominal_spacing_um_xy"]
        == [0.5, 0.5],
        "Original selection or nominal author scale changed",
    )
    scope = geometry.hashed_json(args.scope, pins["e160_private_scope"])
    chosen = scope["selected"]
    require(
        len(chosen)
        == len({row["alias"] for row in chosen})
        == len({row["source_xml"]["sha256"] for row in chosen})
        == 3
        and len({row["institution"] for row in chosen}) == 2,
        "Original distinct donor metadata did not reproduce",
    )
    records = released.verify_receipt(
        args.acquired, original_lock, scope, pins["e161_transfer_receipt"]
    )
    verified_fixture = fixture()
    results = {
        alias: evaluate_field(
            lock, original_lock, field, groups, records[alias], args.acquired / alias
        )
        for alias, field, groups in zip(
            original_lock["field_aliases"],
            chosen,
            original_lock["geometry_policy"]["allowed_reference_groups_by_field"],
            strict=True,
        )
    }
    write(
        args.output,
        {
            "experiment": "E398",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": hash_file(Path(__file__)),
            "verified_distinct_donor_families": len(chosen),
            "verified_distinct_source_institutions": 2,
            "geometry_only": True,
            "original_native_label_nominal_um_per_axis": 0.5,
            "applied_opening_nominal_um_per_axis": 1,
            "opencv_runtime": cv2.__version__,
            "placement_fixture": verified_fixture,
            "results_by_existing_donor_alias": results,
        },
    )


if __name__ == "__main__":
    main()
