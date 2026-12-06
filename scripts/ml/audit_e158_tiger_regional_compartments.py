"""Audit fixed tumor/stroma region scores on the sealed one-field TIGER replay."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import shapely
from PIL import Image
from scipy.ndimage import minimum_filter
from shapely.geometry import Polygon


LOCK_SHA = "a2157448dc759c2858824cf507a454abff76847f30c3a6eda0e23267baa40588"
FORWARD_MANIFEST_SHA = (
    "0c6cd5da774a8a802bd2a8770d24b67fc50a4ed7dafaff7fd4e3439a05e25fd6"
)
CLASSES = ("invasive tumor", "tumor-associated stroma")
ROLES = {*CLASSES, "healthy glands", "rest"}
REFERENCE_GROUPS = {*ROLES, "roi", "lymphocytes and plasma cells"}
STAGE = ("tumor_only", "stroma_only", "both", "neither")
OFFSETS = tuple(itertools.product((-1, 0, 1), repeat=2))
TOL = 1e-10


def hashed_bytes(path, wanted):
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError(f"Expected owner-private native input: {path.name}")
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != wanted:
        raise ValueError(f"Changed native input digest: {path.name}")
    return contents


def hashed_json(path, wanted):
    return json.loads(hashed_bytes(path, wanted))


def load_frozen_probabilities(archive, wanted):
    raw = hashed_bytes(archive, wanted)
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        if set(data.files) != {"probabilities", "channels"}:
            raise ValueError("Unexpected probability snapshot layout")
        return data["probabilities"], data["channels"].tolist()


def xml_regions(raw, expected, groups=REFERENCE_GROUPS, *, local_tissue_only=False):
    upper = raw.upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise ValueError("Unexpected entity in sealed toolkit annotation")
    root = ElementTree.fromstring(raw)
    if root.tag != "ASAP_Annotations" or {
        node.get("Name") for node in root.findall("./AnnotationGroups/Group")
    } != set(groups):
        raise ValueError("Unexpected authored reference groups")
    pieces = {role: [] for role in set(groups) - {"lymphocytes and plasma cells"}}
    for node in root.findall("./Annotations/Annotation"):
        role = node.attrib["PartOfGroup"]
        if role not in groups:
            raise ValueError("Unexpected XML reference geometry")
        if local_tissue_only and role not in pieces:
            continue
        if node.attrib["Type"] != "Polygon":
            raise ValueError("Unexpected XML reference geometry")
        if role not in pieces:
            continue
        coords = node.findall("./Coordinates/Coordinate")
        if len(coords) < 3 or list(range(len(coords))) != [
            int(c.attrib["Order"]) for c in coords
        ]:
            raise ValueError("Authored polygons lost their exact ordering")
        xy = [
            (
                Fraction(c.attrib["X"].replace(",", ".")),
                Fraction(c.attrib["Y"].replace(",", ".")),
            )
            for c in coords
        ]
        p = Polygon([(float(x), float(y)) for x, y in xy])
        if local_tissue_only:
            left, top, right, bottom = p.bounds
            x0, y0, x1, y1 = expected
            if role == "roi" and p.bounds != tuple(expected):
                continue
            if role != "roi" and not (
                left < x1 and right > x0 and top < y1 and bottom > y0
            ):
                continue
        if not p.is_valid or p.is_empty:
            raise ValueError("Malformed polygon")
        exact_area = (
            abs(
                sum(
                    x * Y - X * y
                    for (x, y), (X, Y) in zip(xy, xy[1:] + xy[:1], strict=True)
                )
            )
            / 2
        )
        if abs(p.area - float(exact_area)) > TOL * max(1, p.area):
            raise ValueError("Vector polygon and independent area disagree")
        pieces[role].append(p)
    for role, values in pieces.items():
        if role in CLASSES and not values:
            raise ValueError("Missing either authored reference region")
    (roi,) = [p for p in pieces["roi"] if p.bounds == tuple(expected)]
    return roi, {
        name: shapely.union_all(v) for name, v in pieces.items() if name != "roi"
    }


def verified_owner(owner, starts, w, h):
    # Independent exhaustive window voting on original native geometry. The
    # quality margin uses the same fixed crop and earlier-ordinal tie priority.
    quality = np.full((len(starts), h, w), -1, dtype=np.int16)
    ix = np.arange(32, 480)
    profile = np.minimum(ix + 1, 512 - ix)
    overlap_quality = np.minimum(profile[:, None], profile[None, :])
    for i, (x, y) in enumerate(starts):
        if not (0 <= x <= w - 512 and 0 <= y <= h - 512):
            raise ValueError("Original E155 context left native RGB support")
        quality[i, y + 32 : y + 480, x + 32 : x + 480] = overlap_quality
    assigned = quality.argmax(axis=0)
    assigned[quality.max(axis=0) < 0] = -1
    if not np.array_equal(owner, assigned):
        raise ValueError("Original TMEseg overlap ownership does not reproduce")
    if not np.all(owner[32:-32, 32:-32] >= 0) or owner[owner >= 0].size != (w - 64) * (
        h - 64
    ):
        raise ValueError("Original context crop is not the fixed center rectangle")


def ring_raster(vertices, x, y):
    """Scanline even-odd polygon raster independent of GEOS center containment."""
    ends = np.asarray(vertices, dtype=np.float64)
    x0, y0 = ends[:-1].T
    x1, y1 = ends[1:].T
    inside = np.zeros((len(y), len(x)), dtype=bool)
    on_boundary = np.zeros_like(inside)
    xa = np.searchsorted(x, ends[:, 0].min(), side="left")
    xb = np.searchsorted(x, ends[:, 0].max(), side="right")
    for j in np.flatnonzero((y >= ends[:, 1].min()) & (y <= ends[:, 1].max())):
        pixel_y = y[j]
        crossing = (y0 > pixel_y) != (y1 > pixel_y)
        hit_x = x0[crossing] + (pixel_y - y0[crossing]) * (
            x1[crossing] - x0[crossing]
        ) / (y1[crossing] - y0[crossing])
        inside[j, xa:xb] = (
            np.searchsorted(np.sort(hit_x), x[xa:xb], side="right") + len(hit_x)
        ) % 2 == 1
        # Horizontal edges and vertices at sample rows do not both contribute
        # to ray parity, but every exact edge sample must be excluded.
        for edge in np.flatnonzero(
            (pixel_y >= np.minimum(y0, y1)) & (pixel_y <= np.maximum(y0, y1))
        ):
            if y0[edge] == y1[edge]:
                lower, upper = sorted((x0[edge], x1[edge]))
                on_boundary[j, (x >= lower) & (x <= upper)] = True
            else:
                hit = x0[edge] + (pixel_y - y0[edge]) * (x1[edge] - x0[edge]) / (
                    y1[edge] - y0[edge]
                )
                nearest = np.searchsorted(x, hit - TOL)
                if nearest < len(x) and abs(x[nearest] - hit) <= TOL:
                    on_boundary[j, nearest] = True
    return inside & ~on_boundary, on_boundary


def check_region_raster(geometry, primary, x, y):
    result = np.zeros_like(primary)
    parts = (
        shapely.get_parts(geometry)
        if geometry.geom_type == "MultiPolygon"
        else [geometry]
    )
    for part in parts:
        if part.is_empty:
            continue
        cells, _ = ring_raster(part.exterior.coords, x, y)
        for hole in part.interiors:
            excluded, edges = ring_raster(hole.coords, x, y)
            cells &= ~(excluded | edges)
        result |= cells
    if not np.array_equal(result, primary):
        raise ValueError(
            "Independent XML scanline raster disagrees with primary membership"
        )


def boundary_distance(geom, px, py):
    boundary = geom.boundary
    pts = shapely.points(px, py)
    distance = shapely.distance(pts, boundary)
    index = np.unique(np.linspace(0, len(px) - 1, num=48).astype(int))
    segments = [np.asarray(part.coords) for part in shapely.get_parts(boundary)]
    lo = np.concatenate([r[:-1] for r in segments])
    hi = np.concatenate([r[1:] for r in segments])
    delta = hi - lo
    norm = np.sum(delta**2, axis=1)
    nonempty = norm > 0
    worst = 0.0
    for i in index:
        start = np.array([px[i], py[i]]) - lo
        alpha = np.divide(
            np.sum(start * delta, axis=1), norm, out=np.zeros_like(norm), where=nonempty
        ).clip(0, 1)
        direct = np.linalg.norm(start - alpha[:, None] * delta, axis=1).min()
        worst = max(worst, abs(direct - distance[i]))
    if worst > TOL or not np.isfinite(distance).all():
        raise ValueError("Independent point-to-segment distance disagrees")
    return distance, len(index), worst


def area(cells, pixel_area):
    return {"pixels": int(cells), "nominal_area_mm2": float(cells * pixel_area / 1e6)}


def raster_load(path, wanted, shape):
    raw = hashed_bytes(path, wanted)
    with Image.open(BytesIO(raw)) as im:
        if im.size[::-1] != shape or im.mode != "L" or im.format != "PNG":
            raise ValueError(
                "Released tissue PNG no longer has the same scalar geometry"
            )
        values = np.asarray(im)
    alt = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if not np.array_equal(values, alt) or set(np.unique(values)) != {0, 1, 2}:
        raise ValueError("Two raster decoders or official class inventory disagree")
    return values


def geometry_inputs(args, lock):
    key = lock["assets"]
    root = args.e155_dir
    w, h = key["width"], key["height"]
    protocol = hashed_json(
        root / "input-analysis-lock.private.json",
        key["e155_acquisition_protocol_sha256"],
    )
    bounds = protocol["native_xyxy"]
    border_x, border_y = bounds[:2]
    spacing = key["nominal_spacing_um_xy"]
    if (
        protocol["source_xml_sha256"] != key["source_xml_sha256"]
        or (bounds[2] - border_x, bounds[3] - border_y) != (w, h)
        or spacing != [0.5, 0.5]
    ):
        raise ValueError("Expected the pinned native TIGER ROI grid")
    with Image.open(
        BytesIO(hashed_bytes(root / "image.png", key["source_rgb_sha256"]))
    ) as image:
        if image.mode != "RGB" or image.format != "PNG" or image.size != (w, h):
            raise ValueError("Original native H&E header changed")
        image.verify()
    raster = raster_load(
        root / "mask.png", key["released_scalar_tissue_mask_sha256"], (h, w)
    )
    geometry_lock = hashed_json(
        root / "geolock/geometry-lock.private.json",
        key["original_geometry_lock_sha256"],
    )
    if (
        geometry_lock["input_lock_sha256"] != key["e155_acquisition_protocol_sha256"]
        or geometry_lock["image_sha256"] != key["source_rgb_sha256"]
        or geometry_lock["asset_shape"] != [w, h]
    ):
        raise ValueError(
            "Archived forward geometry differs from the original H&E and bounds"
        )
    prior = hashed_json(
        root / "geolock/geometry-aggregate.json",
        geometry_lock["geometry_aggregate_sha256"],
    )
    if not prior.get("geometry_threshold_passed"):
        raise ValueError(
            "Original E155 did not establish exact usable reference registration"
        )
    quality = hashed_bytes(
        root / "geolock/owner.private.npy", geometry_lock["owner_sha256"]
    )
    owner = np.load(BytesIO(quality), allow_pickle=False)
    if owner.shape != (h, w) or len(geometry_lock["patch_starts_xy"]) != 9:
        raise ValueError("Original inference geometry changed")
    verified_owner(owner, geometry_lock["patch_starts_xy"], w, h)
    roi, reference = xml_regions(
        hashed_bytes(args.xml, key["source_xml_sha256"]), bounds
    )
    x = border_x + np.arange(w, dtype=float) + 0.5
    y = border_y + np.arange(h, dtype=float) + 0.5
    roi_bool = shapely.contains_xy(roi, x[None, :], y[:, None])
    check_region_raster(roi, roi_bool, x, y)
    occupancy = {}
    for name in sorted(reference):
        shape = reference[name]
        mask = shapely.contains_xy(shape, x[None, :], y[:, None])
        check_region_raster(shape, mask, x, y)
        occupancy[name] = roi_bool & mask
    memberships = np.sum(np.stack(list(occupancy.values())), axis=0)
    tumor, stroma = (occupancy[k] for k in CLASSES)
    joint = tumor & stroma
    prior_dimensions = prior["asset_summary"]
    if int(joint.sum()) != prior_dimensions[
        "xml_tumor_stroma_overlap_pixels"
    ] or np.bincount(raster[joint], minlength=3).tolist() != [
        prior_dimensions["release_label_codes_in_xml_overlap"].get(str(k), 0)
        for k in (0, 1, 2)
    ]:
        raise ValueError("Exact composite support differs from E155")
    context = minimum_filter(owner >= 0, size=3, mode="constant", cval=0).astype(bool)
    pure = np.where(memberships == 1, tumor.astype(np.uint8) + 2 * stroma, 0).astype(
        np.uint8
    )
    for code, role in enumerate(CLASSES, start=1):
        stable = minimum_filter(pure == code, size=3, mode="constant", cval=0).astype(
            bool
        )
        check = prior["registration_stability"][role]
        if (
            int(stable.sum()) != check["stable_exclusive_xml_cells"]
            or abs(
                np.mean(raster[stable] == code)
                - check["stable_exclusive_nominal_mask_agreement"]
            )
            > TOL
        ):
            raise ValueError(
                "The fixed stable-exclusive reference geometry failed E155 parity"
            )
    recognized = pure > 0
    stage = recognized & (pure == raster)
    assessment = stage & context
    reasons = {
        "outside_authored_roi": ~roi_bool,
        "unannotated_in_xml_roi": roi_bool & (memberships == 0),
        "composite_xml_regions": memberships > 1,
        "other_healthy_or_rest_xml_only": (memberships == 1) & ~recognized,
        "pure_xml_release_disagreement": recognized & ~stage,
        "matched_pure_class_without_all_offsets_model_support": stage & ~context,
        "scored_pure_regions": assessment,
    }
    if not np.all(np.sum(np.stack(list(reasons.values())), axis=0) == 1):
        raise ValueError("Native support categories do not partition the rectangle")
    pixel_area = spacing[0] * spacing[1]
    result = {
        "disjoint_rectangle_accounting": {
            k: area(v.sum(), pixel_area) for k, v in reasons.items()
        },
        "direct_tumor_stroma_composite_excluded": area(joint.sum(), pixel_area),
        "by_class_support": {},
        "direct_raster_verification": {
            "independent_scanline_checks": len(reference) + 1,
            "original_E155_tumor_stroma_composite_parity": True,
            "original_E155_stable_exclusive_mask_parity": True,
            "all_original_inference_ownership_pixels_reproduced": True,
            "native_scalar_raster_independent_decoders_equal": True,
        },
    }
    scopes = []
    bins = np.array(lock["scores"]["fixed_bands_um"], dtype=float)
    for code, name in enumerate(CLASSES, start=1):
        yy, xx = np.where(assessment & (pure == code))
        if not len(yy):
            raise ValueError("No exact common reference support for either pure class")
        distance, verified, worst = boundary_distance(reference[name], x[xx], y[yy])
        labels = np.searchsorted(bins, distance * spacing[0], side="right") - 1
        result["by_class_support"][name] = {
            "pure_xml_before_release_and_context_checks": area(
                np.count_nonzero(pure == code), pixel_area
            ),
            "pure_and_released_aligned_before_context_check": area(
                np.count_nonzero(stage & (pure == code)), pixel_area
            ),
            "score_domain": area(len(xx), pixel_area),
            "pure_area_excluded_release_disagreement": area(
                np.count_nonzero((pure == code) & ~stage), pixel_area
            ),
            "pure_matched_area_excluded_model_context": area(
                np.count_nonzero((pure == code) & stage & ~context), pixel_area
            ),
            "distance_to_authored_class_edge_independent_samples": verified,
            "max_native_pixel_distance_math_error": worst,
            "distance_band_areas": [
                area(n, pixel_area) for n in np.bincount(labels, minlength=len(bins))
            ],
        }
        scopes.append((name, yy, xx, labels))
    return owner, raster, result, scopes


def score_class(t, s, code):
    if not len(t):
        return None
    t_hit, s_hit = t >= 0.5, s >= 0.5
    bins = t_hit.astype(np.uint8) + 2 * s_hit
    grouped = np.bincount(bins, minlength=4)
    independent = [
        np.count_nonzero(~t_hit & ~s_hit),
        np.count_nonzero(t_hit & ~s_hit),
        np.count_nonzero(~t_hit & s_hit),
        np.count_nonzero(t_hit & s_hit),
    ]
    if grouped.tolist() != independent or sum(independent) != len(t):
        raise ValueError("Independent classification counts fail exact raster closure")
    contrast = t.astype(np.float64) - s
    return {
        "pixels": len(t),
        "soft": {
            k: {"mean": float(v.mean(dtype=np.float64)), "median": float(np.median(v))}
            for k, v in (("tumor", t), ("stroma", s), ("tumor_minus_stroma", contrast))
        },
        "fixed_gate_pixels": {
            "neither": int(grouped[0]),
            "tumor_only": int(grouped[1]),
            "stroma_only": int(grouped[2]),
            "both": int(grouped[3]),
        },
        "target_gate_recall": float((grouped[code] + grouped[3]) / len(t)),
        "opposite_only_rate": float(grouped[3 - code] / len(t)),
        "neither_rate": float(grouped[0] / len(t)),
    }


def class_threshold_metrics(results, pixel_area):
    result = {}
    for i, name in enumerate(CLASSES):
        target, other = results[name], results[CLASSES[1 - i]]
        column = STAGE[i]
        hits = target["fixed_gate_pixels"][column] + target["fixed_gate_pixels"]["both"]
        false = other["fixed_gate_pixels"][column] + other["fixed_gate_pixels"]["both"]
        predicted = hits + false
        result[name] = {
            "fixed_probability_threshold": 0.5,
            "reference_area": area(target["pixels"], pixel_area),
            "predicted_area_on_combined_pure_support": area(predicted, pixel_area),
            "intersection_area": area(hits, pixel_area),
            "opposite_reference_false_positive_area": area(false, pixel_area),
            "missed_reference_area": area(target["pixels"] - hits, pixel_area),
            "recall": hits / target["pixels"],
            "opposite_class_specificity": 1 - false / other["pixels"],
            "dice_within_common_pure_support": 2
            * hits
            / (target["pixels"] + predicted),
        }
    return result


def macro_class_rates(class_rows):
    if any(row is None for row in class_rows):
        return None
    return {
        key: float(np.mean([row[key] for row in class_rows]))
        for key in ("target_gate_recall", "opposite_only_rate", "neither_rate")
    }


def lookup_and_score(args, lock, owner, raster, scopes):
    k = lock["assets"]
    root = args.e155_dir
    forward = hashed_json(root / "forward/manifest.json", FORWARD_MANIFEST_SHA)
    if (
        forward["archive_sha256"] != k["source_posterior_archive_sha256"]
        or forward["geometry_lock_sha256"] != k["original_geometry_lock_sha256"]
        or forward["reference_image_sha256"] != k["source_rgb_sha256"]
        or forward["channels"] != {"tumor": 1, "stroma": 2, "inflam": 3}
        or forward["input_scale_nominal_um"] != 0.5
        or forward["outer_context_cropped_px"] != 32
        or forward["passes"] != 9
        or not forward["no_resize_of_native_rgb"]
    ):
        raise ValueError("Exact original posterior projection receipt does not agree")
    maps, channels = load_frozen_probabilities(
        root / "forward/posteriors.private.npz", k["source_posterior_archive_sha256"]
    )
    if channels != ["tumor", "stroma", "inflam"]:
        raise ValueError("Original posterior channel order changed")
    validate_probabilities(maps, owner)
    return regional_scores(
        maps,
        raster,
        scopes,
        lock["scores"]["fixed_bands_um"],
        k["nominal_spacing_um_xy"],
    )


def validate_probabilities(maps, owner):
    if (
        maps.shape != (3, *owner.shape)
        or maps.dtype != np.float32
        or not np.array_equal(np.isfinite(maps).all(axis=0), owner >= 0)
        or not np.isnan(maps[:, owner < 0]).all()
        or np.any((maps[:, owner >= 0] < 0) | (maps[:, owner >= 0] > 1))
        or np.any(maps[:, owner >= 0].sum(axis=0) > 1 + 1e-6)
    ):
        raise ValueError("Original softmax projection or valid native support changed")


def regional_scores(maps, raster, scopes, bins_um, spacing_um_xy):
    bands = len(bins_um)
    by_shift = {}
    reference_checks = {}
    for dx, dy in OFFSETS:
        key = f"{dx},{dy}"
        case = {}
        reference_checks[key] = {}
        for code, (name, yy, xx, labels) in enumerate(scopes, start=1):
            t, s = maps[:2, yy + dy, xx + dx]
            block = score_class(t, s, code)
            block["distance_bands"] = [
                score_class(t[labels == i], s[labels == i], code) for i in range(bands)
            ]
            if (
                sum(b["pixels"] for b in block["distance_bands"] if b is not None)
                != block["pixels"]
            ):
                raise ValueError(
                    "Boundary bins changed the fixed reference area denominator"
                )
            case[name] = block
            reference_checks[key][name] = float(
                np.mean(raster[yy + dy, xx + dx] == code)
            )
        by_shift[key] = case
    p_area = np.prod(spacing_um_xy)
    original = by_shift["0,0"]
    compact = {
        "nominal": original,
        "released_raster_agreement_on_fixed_support_all_offsets": reference_checks,
    }
    compact["fixed_threshold_map_area_metrics"] = class_threshold_metrics(
        original, p_area
    )
    compact["equal_class_macro_rates"] = macro_class_rates(
        [original[role] for role in CLASSES]
    )
    compact["equal_class_macro_rates_by_distance_band"] = [
        macro_class_rates([original[role]["distance_bands"][j] for role in CLASSES])
        for j in range(bands)
    ]
    compact["alignment_sensitivity_ranges"] = {}
    for name in CLASSES:
        entries = [b[name] for b in by_shift.values()]
        record = {
            key: [min(b[key] for b in entries), max(b[key] for b in entries)]
            for key in ("target_gate_recall", "opposite_only_rate", "neither_rate")
        }
        contrast = [b["soft"]["tumor_minus_stroma"]["mean"] for b in entries]
        record["mean_tumor_minus_stroma_range"] = [min(contrast), max(contrast)]
        record["distance_band_sensitivity"] = []
        for j in range(bands):
            candidates = [e["distance_bands"][j] for e in entries]
            if candidates[0] is None:
                record["distance_band_sensitivity"].append(None)
            else:
                record["distance_band_sensitivity"].append(
                    {
                        key: [
                            min(p[key] for p in candidates),
                            max(p[key] for p in candidates),
                        ]
                        for key in (
                            "target_gate_recall",
                            "opposite_only_rate",
                            "neither_rate",
                        )
                    }
                )
        compact["alignment_sensitivity_ranges"][name] = record
    return compact


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "e155-dir", "xml", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    raw = args.lock.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK_SHA:
        raise ValueError("E158 preanalysis lock changed")
    lock = json.loads(raw)
    owner, raster, verification, scopes = geometry_inputs(args, lock)
    scores = lookup_and_score(args, lock, owner, raster, scopes)
    out = {
        "experiment": "E158",
        "scope": lock["scope"],
        "analysis_lock_sha256": LOCK_SHA,
        "original_frozen_tmeseg_source_sha256": lock["assets"][
            "source_posterior_archive_sha256"
        ],
        "case_count": 1,
        "nominal_spacing_um_xy": lock["assets"]["nominal_spacing_um_xy"],
        "fixed_boundary_band_lower_bounds_um": lock["scores"]["fixed_bands_um"],
        "fixed_rectangle_geometry_and_denominators": verification,
        "regional_descriptive_scores": scores,
        "new_inference_or_transfer": False,
        "raw_images_masks_polygons_probabilities_or_cell_scores_embedded": False,
    }
    with args.output.open("x") as handle:
        json.dump(out, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
