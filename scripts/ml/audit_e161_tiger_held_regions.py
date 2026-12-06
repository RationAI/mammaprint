"""Verify three locked native TIGER ROIs and summarize fixed regional scores."""

import argparse
import json
import os
import tempfile
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
import shapely
from scipy.ndimage import minimum_filter

from scripts.ml.audit_e158_tiger_regional_compartments import (
    CLASSES,
    area,
    boundary_distance,
    check_region_raster,
    hashed_bytes,
    load_frozen_probabilities,
    regional_scores,
    validate_probabilities,
    verified_owner,
    xml_regions,
)
from scripts.preprocessing.acquire_e161_tiger_roi_pairs import LOCK_SHA, load_pinned
from scripts.preprocessing.prepare_e161_tiger_blind_fields import (
    native_pixels,
    verify_receipt,
)


FIELD_CHANNELS = ["tumor", "stroma", "inflam"]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def axis_starts(size):
    if size < 512:
        raise ValueError("A native 512-pixel window is unavailable")
    starts = list(range(0, size - 511, 448))
    if starts[-1] != size - 512:
        starts.append(size - 512)
    return starts


def model_grid(width, height):
    starts = [(x, y) for y in axis_starts(height) for x in axis_starts(width)]
    owner = np.full((height, width), -1, dtype=np.int16)
    priority = np.full_like(owner, -1)
    offsets = np.arange(32, 480, dtype=np.int16)
    margin = np.minimum(offsets + 1, 512 - offsets)
    quality = np.minimum(margin[:, None], margin[None, :])
    for i, (x, y) in enumerate(starts):
        target = np.s_[y + 32 : y + 480, x + 32 : x + 480]
        better = quality > priority[target]
        priority[target][better] = quality[better]
        owner[target][better] = i
    verified_owner(owner, starts, width, height)
    return owner, starts


def context_stable(mask):
    observed = minimum_filter(mask, size=3, mode="constant", cval=0).astype(bool)
    h, w = mask.shape
    pad = np.pad(mask, 1)
    independent = np.logical_and.reduce(
        [pad[dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3)]
    )
    if not np.array_equal(independent, observed):
        raise ValueError("Independent nine-shift support differs")
    return observed


def field_geometry(lock, selected, groups, records, asset_dir, dest):
    roi = selected["roi"]
    bounds = roi["roi_xyxy_on_released_grid"]
    x0, y0, x1, y1 = bounds
    w, h = roi["roi_shape_xy"]
    policy = lock["geometry_policy"]
    spacing = policy["native_nominal_spacing_um_xy"]
    if spacing != [0.5, 0.5] or (w, h) != (x1 - x0, y1 - y0):
        raise ValueError("Expected fixed nominal native geometry")
    rgb = native_pixels(asset_dir / "image.png", records["image"], (w, h), "RGB")
    raster = native_pixels(asset_dir / "mask.png", records["mask"], (w, h), "L")
    if not {1, 2}.issubset(np.unique(raster)):
        raise ValueError("Both predeclared scalar tissue codes are required")
    xml = selected["source_xml"]
    raw = hashed_bytes(Path(xml["archive_path"]), xml["sha256"])
    region, reference = xml_regions(raw, bounds, groups, local_tissue_only=True)
    x, y = x0 + np.arange(w) + 0.5, y0 + np.arange(h) + 0.5
    shapely.prepare(region)
    roi_inside = shapely.contains_xy(region, x[None, :], y[:, None])
    check_region_raster(region, roi_inside, x, y)
    occupancy = {}
    for name in sorted(reference):
        shape = reference[name]
        shapely.prepare(shape)
        mask = shapely.contains_xy(shape, x[None, :], y[:, None])
        check_region_raster(shape, mask, x, y)
        occupancy[name] = roi_inside & mask
    memberships = np.sum(np.stack(list(occupancy.values())), axis=0)
    tumor, stroma = (occupancy[k] for k in CLASSES)
    joint = tumor & stroma
    prior = selected["selected_metadata"]
    if int(joint.sum()) != prior["raw_joint_tumor_stroma_overlap_pixels"]:
        raise ValueError("E160 original tumor and stroma XML overlap changed")
    pure = np.where(memberships == 1, tumor.astype(np.uint8) + 2 * stroma, 0).astype(
        np.uint8
    )
    owner, starts = model_grid(w, h)

    enrollment = {}
    for name, code in policy["class_codes"].items():
        stable = context_stable((pure == code) & (owner >= 0))
        total = int(stable.sum())
        agreed = int(np.count_nonzero(stable & (raster == code)))
        if total != prior["stable_exclusive_context_pixel_centers_by_class"][name]:
            raise ValueError(f"E160 stable XML enrollment differs for {name}: {total}")
        if total < policy["required_stable_e160_exclusive_pixel_centers_per_class"]:
            raise ValueError(f"Underpowered E160 stable XML enrollment for {name}")
        agreement = agreed / total
        enrollment[name] = {
            "stable_xml_context_pixels": total,
            "same_grid_release_matches": agreed,
            "same_grid_release_disagreements": total - agreed,
            "same_grid_release_agreement": agreement,
        }
    checks_pass = all(
        v["same_grid_release_agreement"]
        >= policy["stable_exclusive_nominal_release_mask_minimum_agreement"]
        for v in enrollment.values()
    )
    if not checks_pass:
        raise ValueError(
            f"Nominal XML and release raster registration gate failed: {enrollment}"
        )

    nominal = (pure > 0) & (pure == raster)
    model_support = context_stable(owner >= 0)
    scored = nominal & model_support
    reasons = {
        "outside_authored_roi": ~roi_inside,
        "unannotated_in_xml_roi": roi_inside & (memberships == 0),
        "composite_xml_regions": memberships > 1,
        "other_non_target_xml_only": (memberships == 1) & (pure == 0),
        "pure_xml_release_disagreement": (pure > 0) & ~nominal,
        "matched_pure_class_without_all_offsets_model_support": nominal
        & ~model_support,
        "scored_pure_regions": scored,
    }
    if not np.all(np.sum(np.stack(list(reasons.values())), axis=0) == 1):
        raise ValueError("Geometry support categories are not a disjoint partition")
    pixel_area = spacing[0] * spacing[1]
    metrics = {
        "independent_scanline_checks": len(reference) + 1,
        "stable_enrollment_and_registration_separate_from_primary": enrollment,
        "disjoint_rectangle_accounting": {
            key: area(cells.sum(), pixel_area) for key, cells in reasons.items()
        },
        "direct_tumor_stroma_composite_excluded": area(joint.sum(), pixel_area),
        "released_scalar_label_codes": [int(v) for v in np.unique(raster)],
        "by_class_support": {},
    }
    bins = lock["scorer"]["distance_band_lower_bounds_um"]
    arrays = {"raster": raster}
    for code, name in enumerate(CLASSES, start=1):
        yy, xx = np.where(scored & (pure == code))
        if not len(yy):
            raise ValueError(f"Primary class lacks exact common support: {name}")
        distance, checked, error = boundary_distance(reference[name], x[xx], y[yy])
        labels = np.searchsorted(bins, distance * spacing[0], side="right") - 1
        metrics["by_class_support"][name] = {
            "pure_xml_before_release_and_context_checks": area(
                np.count_nonzero(pure == code), pixel_area
            ),
            "pure_and_released_aligned_before_context_check": area(
                np.count_nonzero(nominal & (pure == code)), pixel_area
            ),
            "score_domain": area(len(xx), pixel_area),
            "distance_to_authored_class_edge_independent_samples": checked,
            "max_native_pixel_distance_math_error": error,
            "distance_band_areas": [
                area(n, pixel_area) for n in np.bincount(labels, minlength=len(bins))
            ],
        }
        arrays.update(
            {
                f"y{code}": yy.astype(np.int32),
                f"x{code}": xx.astype(np.int32),
                f"band{code}": labels.astype(np.uint8),
            }
        )
    dest.mkdir()
    np.save(dest / "owner.npy", owner, allow_pickle=False)
    np.savez(dest / "region-support.npz", **arrays)
    return {
        "size_xy": [w, h],
        "patch_starts_xy": starts,
        "owner_sha256": digest(dest / "owner.npy"),
        "support_sha256": digest(dest / "region-support.npz"),
        "image_sha256": records["image"]["sha256"],
        "native_rgb_sha256": sha256(rgb.tobytes()).hexdigest(),
        "released_mask_sha256": records["mask"]["sha256"],
        "xml_sha256": xml["sha256"],
        "institution": selected["institution"],
        "metrics": metrics,
    }


def prepare(args, lock):
    scope = load_pinned(args.scope, lock["e160_selected_scope_sha256"])
    assets = verify_receipt(args.acquired, lock, scope, args.acquisition_sha256)
    if args.output.exists() or args.output.parent.stat().st_mode & 0o077:
        raise ValueError("Expected fresh destination in owner-private directory")
    with tempfile.TemporaryDirectory(
        prefix=".locked-regions-", dir=args.output.parent
    ) as temp:
        stage = Path(temp) / "prepared"
        stage.mkdir()
        fields = {}
        for alias, selected, groups in zip(
            lock["field_aliases"],
            scope["selected"],
            lock["geometry_policy"]["allowed_reference_groups_by_field"],
            strict=True,
        ):
            fields[alias] = field_geometry(
                lock,
                selected,
                groups,
                assets[alias],
                args.acquired / alias,
                stage / alias,
            )
            print(
                f"{alias} exact native geometry and two-valued region verification passed.",
                flush=True,
            )
        out = {
            "lock_sha256": LOCK_SHA,
            "scope_sha256": lock["e160_selected_scope_sha256"],
            "acquisition_sha256": args.acquisition_sha256,
            "fields": fields,
        }
        write_json(stage / "manifest.json", out)
        stage.rename(args.output)
    print(digest(args.output / "manifest.json"))


def held_summary(fields):
    def equal_donor(values):
        observed = [value for value in values if value is not None]
        if not observed:
            return {"n": 0, "total": len(values), "mean": None, "range": None}
        return {
            "n": len(observed),
            "total": len(values),
            "mean": float(np.mean(observed)),
            "range": [min(observed), max(observed)],
        }

    reference = [field["regional_descriptive_scores"] for field in fields.values()]
    summary = {}
    for role in CLASSES:
        nominal = [scores["nominal"][role] for scores in reference]
        paired = [
            None
            if a["distance_bands"][0] is None or a["distance_bands"][-1] is None
            else a["distance_bands"][0]["opposite_only_rate"]
            - a["distance_bands"][-1]["opposite_only_rate"]
            for a in nominal
        ]
        summary[role] = {
            "whole_role": {
                key: equal_donor([a[key] for a in nominal])
                for key in ("target_gate_recall", "opposite_only_rate", "neither_rate")
            },
            "whole_role_mean_tumor_minus_stroma": equal_donor(
                [a["soft"]["tumor_minus_stroma"]["mean"] for a in nominal]
            ),
            "distance_band_opposite_only_rate": [
                equal_donor(
                    [
                        None
                        if a["distance_bands"][i] is None
                        else a["distance_bands"][i]["opposite_only_rate"]
                        for a in nominal
                    ]
                )
                for i in range(len(nominal[0]["distance_bands"]))
            ],
            "paired_near_minus_interior_opposite_only": equal_donor(paired),
            "near_more_opposite_only_than_interior": sum(
                (value is not None and value > 0) for value in paired
            ),
        }
    summary["equal_class_macro_recall_equal_donor"] = equal_donor(
        [
            scores["equal_class_macro_rates"]["target_gate_recall"]
            for scores in reference
        ]
    )
    return summary


def evaluate(args, lock):
    prepared = load_pinned(args.prepared / "manifest.json", args.prepared_sha256)
    forward = load_pinned(args.forward / "manifest.json", args.forward_sha256)
    if (
        prepared["lock_sha256"] != LOCK_SHA
        or forward["lock_sha256"] != LOCK_SHA
        or forward["prepared_sha256"] != args.prepared_sha256
        or forward["e158_reference_parity_sha256"]
        != lock["e158_exact_aggregate_sha256"]
    ):
        raise ValueError("Forward receipt lineage differs from locked native geometry")
    aliases = lock["field_aliases"]
    if list(prepared["fields"]) != aliases or list(forward["fields"]) != aliases:
        raise ValueError("Exact donor coverage changed")
    fields = {}
    for alias in aliases:
        bind = prepared["fields"][alias]
        field = forward["fields"][alias]
        if (
            field["image_sha256"] != bind["image_sha256"]
            or field["owner_sha256"] != bind["owner_sha256"]
            or field["passes"] != len(bind["patch_starts_xy"])
        ):
            raise ValueError(f"Out-of-lock forward geometry for {alias}")
        base = args.prepared / alias
        for key, filename in (
            ("owner_sha256", "owner.npy"),
            ("support_sha256", "region-support.npz"),
        ):
            if digest(base / filename) != bind[key]:
                raise ValueError(f"Frozen support changed for {alias}")
        owner = np.load(base / "owner.npy", allow_pickle=False)
        maps, channels = load_frozen_probabilities(
            args.forward / alias / "posteriors.npz", field["posterior_sha256"]
        )
        if channels != FIELD_CHANNELS:
            raise ValueError("Frozen-output channel order changed")
        validate_probabilities(maps, owner)
        with np.load(base / "region-support.npz", allow_pickle=False) as support:
            scopes = [
                (name, support[f"y{code}"], support[f"x{code}"], support[f"band{code}"])
                for code, name in enumerate(CLASSES, start=1)
            ]
            bands = lock["scorer"]["distance_band_lower_bounds_um"]
            spacing = lock["geometry_policy"]["native_nominal_spacing_um_xy"]
            metrics = regional_scores(maps, support["raster"], scopes, bands, spacing)
        fields[alias] = {
            "geometry_checks_and_denominators": bind["metrics"],
            "regional_descriptive_scores": metrics,
        }
    result = {
        "experiment": "E161",
        "scope": lock["publication"],
        "case_count": len(fields),
        "nominal_spacing_um_xy": spacing,
        "fixed_boundary_band_lower_bounds_um": bands,
        "lock_sha256": LOCK_SHA,
        "preparation_manifest_sha256": args.prepared_sha256,
        "forward_manifest_sha256": args.forward_sha256,
        "forward_runtime": forward["runtime"],
        "e155_e158_exact_cached_parity_sha256": forward["e158_reference_parity_sha256"],
        "cases": fields,
        "equal_donor_summary": held_summary(fields),
        "private_raw_source_or_region_arrays_embedded": False,
    }
    write_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="op", required=True)
    for op, paths, digests in [
        ("prepare", ("lock", "scope", "acquired", "output"), ("acquisition",)),
        (
            "evaluate",
            ("lock", "prepared", "forward", "output"),
            ("prepared", "forward"),
        ),
    ]:
        sub = ops.add_parser(op)
        for name in paths:
            sub.add_argument(f"--{name}", type=Path, required=True)
        for name in digests:
            sub.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    lock = load_pinned(args.lock, LOCK_SHA)
    if args.op == "prepare":
        prepare(args, lock)
    else:
        evaluate(args, lock)


if __name__ == "__main__":
    main()
