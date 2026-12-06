"""Join sealed H&E observations to exact, evaluated E161 support and scores."""

from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import shapely

from scripts.ml.audit_e158_tiger_regional_compartments import (
    CLASSES,
    hashed_bytes,
    load_frozen_probabilities,
    score_class,
    validate_probabilities,
    xml_regions,
)
from scripts.ml.audit_e161_tiger_held_regions import (
    FIELD_CHANNELS,
    LOCK_SHA as E161_LOCK_SHA,
    context_stable,
)

REGION_LOCK_SHA = "99ba532a34c741bc1d73bc89b64926d8641c1c3cb265c405aae148d0bf71349d"
PREPARED_SHA = "3b6db1f3e36fd62044ce9d255413c599de5b6a2f28a0d9b74aadd9668617e0d1"
MINIMUM_PIXELS = 100
PIXEL_AREA_MM2 = 0.25 / 1e6


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_verified(path: Path, expected: str, *, decimals: bool = False):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Sealed source changed: {path.name}")
    return json.loads(raw, parse_float=Decimal) if decimals else json.loads(raw)


def rectangle(observation: dict, width: int, height: int) -> list[int]:
    """Cover the original continuous rectangle with half-open native pixel cells."""
    if ("box" in observation) == ("point" in observation):
        raise ValueError("A locked observation must define exactly one box or point")
    if "box" in observation:
        source = observation["box"]
        if len(source) != 4 or any(not 0 <= v <= 1 for v in source):
            raise ValueError("Invalid locked normalized box")
        left, top, right, bottom = (
            v * side for v, side in zip(source, (width, height) * 2, strict=True)
        )
    else:
        source = observation["point"]
        if len(source) != 2 or any(not 0 <= v <= 1 for v in source):
            raise ValueError("Invalid locked normalized point")
        x, y = source[0] * width, source[1] * height
        left, top, right, bottom = x - 64, y - 64, x + 64, y + 64
    bounds = [
        max(0, math.floor(left)),
        max(0, math.floor(top)),
        min(width, math.ceil(right)),
        min(height, math.ceil(bottom)),
    ]
    if not (left < right and top < bottom and
            bounds[0] < bounds[2] and bounds[1] < bounds[3]):
        raise ValueError("Empty locked region after clipping")
    return bounds


def compartment_support(raw, bounds, groups, raster, owner):
    """Reconstruct the archived E161 disjoint geometry without opening any PNG."""
    roi, reference = xml_regions(raw, bounds, groups, local_tissue_only=True)
    x0, y0 = bounds[:2]
    h, w = raster.shape
    x = x0 + np.arange(w) + 0.5
    y = y0 + np.arange(h) + 0.5
    shapely.prepare(roi)
    in_roi = shapely.contains_xy(roi, x[None, :], y[:, None])
    occupants = {}
    for name, shape in reference.items():
        shapely.prepare(shape)
        occupants[name] = in_roi & shapely.contains_xy(shape, x[None, :], y[:, None])
    memberships = np.sum(np.stack(list(occupants.values())), axis=0)
    tumor, stroma = (occupants[k] for k in CLASSES)
    pure = np.where(memberships == 1, tumor.astype(np.uint8) + 2 * stroma, 0)
    agrees = (pure > 0) & (pure == raster)
    full_context = context_stable(owner >= 0)
    reasons = {
        "outside_authored_roi": ~in_roi,
        "unannotated_in_xml_roi": in_roi & (memberships == 0),
        "composite_xml_regions": memberships > 1,
        "other_non_target_xml_only": (memberships == 1) & (pure == 0),
        "pure_xml_release_disagreement": (pure > 0) & ~agrees,
        "matched_pure_class_without_all_offsets_model_support": agrees & ~full_context,
        "scored_pure_regions": agrees & full_context,
    }
    if not np.all(np.sum(np.stack(list(reasons.values())), axis=0) == 1):
        raise ValueError("E161 geometry does not partition the native ROI")
    return reasons, pure


def quantify(tumor, stroma, code: int):
    pixels = len(tumor)
    if pixels < MINIMUM_PIXELS:
        return {"eligible_pixels": pixels, "status": "insufficient support", "agreement": None}
    scored = score_class(tumor, stroma, code)
    gates = scored["fixed_gate_pixels"]
    target_only = gates["tumor_only" if code == 1 else "stroma_only"]
    target = target_only + gates["both"]
    opposite = gates["stroma_only" if code == 1 else "tumor_only"]
    return {
        "eligible_pixels": pixels,
        "status": "quantified",
        "agreement": {
            "target_pixels": target,
            "opposite_only_pixels": opposite,
            "both_pixels": gates["both"],
            "neither_pixels": gates["neither"],
            "target_rate": scored["target_gate_recall"],
            "opposite_only_rate": scored["opposite_only_rate"],
        },
    }


def summarize_region(observation, width, height, reasons, sources, edge_split, maps):
    left, top, right, bottom = rectangle(observation, width, height)
    window = np.s_[top:bottom, left:right]
    area = (right - left) * (bottom - top)
    counts = {name: int(mask[window].sum()) for name, mask in reasons.items()}
    if sum(counts.values()) != area:
        raise ValueError("Per-observation geometry counts do not close")
    classes = {}
    for code, (name, y, x, band) in enumerate(sources, start=1):
        chosen = (x >= left) & (x < right) & (y >= top) & (y < bottom)
        near = chosen & (band < edge_split)
        far = chosen & (band >= edge_split)
        if int(near.sum()) + int(far.sum()) != int(chosen.sum()):
            raise ValueError("Per-observation class distance counts do not close")
        classes[name] = {
            label: quantify(*maps[:2, y[selection], x[selection]], code)
            for label, selection in (
                ("whole_rectangle", chosen),
                ("less_than_15_um", near),
                ("at_least_15_um", far),
            )
        }
    total = sum(v["whole_rectangle"]["eligible_pixels"] for v in classes.values())
    if total != counts["scored_pure_regions"]:
        raise ValueError("E161 eligible coordinates disagree with the region partition")
    return {
        "observation": observation["label"],
        "source_shape": "box" if "box" in observation else "point window",
        "covering_native_xyxy": [left, top, right, bottom],
        "rectangle_pixels": area,
        "eligible_pixels": total,
        "eligible_fraction": total / area,
        "eligible_nominal_mm2": total * PIXEL_AREA_MM2,
        "support_partition_pixels": counts,
        "class_agreement": classes,
    }


def audit_field(alias, reader, prepared_dir, geometry, xml_record, bounds, groups,
                forward_dir, scored, evaluated, edge_split, bands):
    root = prepared_dir / alias
    for name, expected in (("owner.npy", geometry["owner_sha256"]),
                           ("region-support.npz", geometry["support_sha256"])):
        if digest(root / name) != expected:
            raise ValueError(f"E161 frozen support changed for {alias}")
    if (scored["image_sha256"] != geometry["image_sha256"] or
            scored["owner_sha256"] != geometry["owner_sha256"] or
            xml_record["sha256"] != geometry["xml_sha256"]):
        raise ValueError(f"E161 source changed for {alias}")
    w, h = geometry["size_xy"]
    if (w, h) != (bounds[2]-bounds[0], bounds[3]-bounds[1]):
        raise ValueError("Pinned label and prepared raster geometry differ")
    owner = np.load(root / "owner.npy", allow_pickle=False)
    maps, channels = load_frozen_probabilities(
        forward_dir / alias / "posteriors.npz", scored["posterior_sha256"]
    )
    if channels != FIELD_CHANNELS:
        raise ValueError("E161 model channel order changed")
    validate_probabilities(maps, owner)
    sources = []
    with np.load(root / "region-support.npz", allow_pickle=False) as frozen:
        raster = frozen["raster"]
        if raster.shape != (h, w) or owner.shape != (h, w):
            raise ValueError("Prepared E161 arrays changed shape")
        xml = hashed_bytes(Path(xml_record["archive_path"]), xml_record["sha256"])
        reasons, pure = compartment_support(xml, bounds, groups, raster, owner)
        e161 = geometry["metrics"]
        for reason, mask in reasons.items():
            if mask.sum() != e161["disjoint_rectangle_accounting"][reason]["pixels"]:
                raise ValueError(f"Full-field E161 geometry category differs for {alias}")
        for code, name in enumerate(CLASSES, start=1):
            y, x, band = (frozen[f"{k}{code}"] for k in ("y", "x", "band"))
            yy, xx = np.where(reasons["scored_pure_regions"] & (pure == code))
            if (not np.array_equal(y, yy) or not np.array_equal(x, xx)
                    or len(y) != len(band) or np.any(band >= len(bands))):
                raise ValueError(f"Full-field E161 eligible coordinates differ for {alias}")
            band_counts = [b["pixels"] for b in e161["by_class_support"][name]["distance_band_areas"]]
            if np.bincount(band, minlength=len(bands)).tolist() != band_counts:
                raise ValueError(f"Full-field E161 eligible bands differ for {alias}")
            observed = score_class(*maps[:2, y, x], code)
            verified = evaluated["regional_descriptive_scores"]["nominal"][name]
            if (observed["pixels"] != verified["pixels"] or
                    observed["fixed_gate_pixels"] != verified["fixed_gate_pixels"]):
                raise ValueError(f"Full-field E161 verified prediction counts differ for {alias}")
            sources.append((name, y, x, band))
    union = np.zeros((h, w), dtype=bool)
    regions = []
    for observation in reader["regions"]:
        row = summarize_region(observation, w, h, reasons, sources, edge_split, maps)
        regions.append(row)
        left, top, right, bottom = row["covering_native_xyxy"]
        union[top:bottom, left:right] = True
    return {
        "note_sha256": reader["note_sha256"],
        "native_size_xy_px": [w, h],
        "region_count": len(regions),
        "summed_eligible_region_pixels_with_repeats": sum(r["eligible_pixels"] for r in regions),
        "unique_eligible_pixels_in_union_of_regions": int((union & reasons["scored_pure_regions"]).sum()),
        "regions": regions,
    }


def run(args):
    readers = read_verified(args.region_lock, REGION_LOCK_SHA, decimals=True)["readers"]
    lock = read_verified(args.e161_lock, E161_LOCK_SHA)
    scope = read_verified(args.scope, lock["e160_selected_scope_sha256"])
    prepared = read_verified(args.prepared / "manifest.json", PREPARED_SHA)
    forward = read_verified(args.forward / "manifest.json", args.forward_sha256)
    evaluated = read_verified(args.e161_result, args.e161_result_sha256)
    if (prepared["lock_sha256"] != E161_LOCK_SHA or forward["lock_sha256"] != E161_LOCK_SHA
            or prepared["scope_sha256"] != lock["e160_selected_scope_sha256"]
            or forward["prepared_sha256"] != PREPARED_SHA
            or evaluated["preparation_manifest_sha256"] != PREPARED_SHA
            or evaluated["forward_manifest_sha256"] != args.forward_sha256
            or evaluated["lock_sha256"] != E161_LOCK_SHA):
        raise ValueError("Forward, regional verification and prepared geometry lineage differ")
    aliases = lock["field_aliases"]
    notes = dict(args.note)
    if (len(notes) != len(args.note) or set(notes) != set(aliases) or
            [r["alias"] for r in readers] != aliases or
            list(prepared["fields"]) != aliases or list(forward["fields"]) != aliases or
            list(evaluated["cases"]) != aliases):
        raise ValueError("Locked E162 note and E161 field rosters differ")
    for reader in readers:
        note = Path(notes[reader["alias"]])
        if (note.is_symlink() or note.parent.stat().st_mode & 0o077
                or digest(note) != reader["note_sha256"]):
            raise ValueError(f"Sealed owner-private note differs for {reader['alias']}")
    bands = lock["scorer"]["distance_band_lower_bounds_um"]
    if bands != [0, 2, 5, 15, 30] or lock["scorer"]["threshold"] != 0.50:
        raise ValueError("Fixed E161 scorer changed")
    if lock["geometry_policy"]["native_nominal_spacing_um_xy"] != [0.50, 0.50]:
        raise ValueError("Fixed 128-pixel point-area spacing changed")
    output = {}
    for alias, reader, selected, groups in zip(
        aliases, readers, scope["selected"], lock["geometry_policy"]["allowed_reference_groups_by_field"],
        strict=True,
    ):
        output[alias] = audit_field(
            alias, reader, args.prepared, prepared["fields"][alias], selected["source_xml"],
            selected["roi"]["roi_xyxy_on_released_grid"], groups, args.forward,
            forward["fields"][alias], evaluated["cases"][alias], bands.index(15), bands,
        )
    if sum(r["region_count"] for r in output.values()) != 29:
        raise ValueError("One or more prespecified observations were omitted")
    result = {
        "experiment": "E162",
        "region_lock_sha256": REGION_LOCK_SHA,
        "e161_lock_sha256": E161_LOCK_SHA,
        "prepared_manifest_sha256": PREPARED_SHA,
        "forward_manifest_sha256": args.forward_sha256,
        "verified_e161_result_sha256": args.e161_result_sha256,
        "region_count": 29,
        "case_count": len(output),
        "threshold": 0.50,
        "nominal_spacing_um": 0.50,
        "minimum_eligible_pixels_per_class_or_band_for_quantification": MINIMUM_PIXELS,
        "notes_read_blind_and_sealed_before_model_scores": True,
        "pixel_and_region_aggregation_only_within_donor": True,
        "geometry_validation": "Reconstructed source XML/released-raster partition exactly agrees with sealed E161 geometry and all class coordinates, edge bands and whole-field gate counts.",
        "cases": output,
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("region-lock", "e161-lock", "scope", "prepared", "forward", "e161-result", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--forward-sha256", required=True)
    parser.add_argument("--e161-result-sha256", required=True)
    parser.add_argument("--note", nargs=2, metavar=("ALIAS", "FILENAME"), action="append", required=True)
    run(parser.parse_args())
