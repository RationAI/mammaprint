"""Prepare and score the fixed Bari nucleus centers from a verified local handoff."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.stats import rankdata

from scripts.ml import (
    beetle_roi_inference,
    run_e94_mask_inference,
    run_skrede_tumour_field_pilot,
)
from scripts.ml.evaluate_e94_mask_retention import CONTEXT, FOOTPRINT, SPACING
from scripts.ml.prepare_tcga_mask_reference_fields import resize_area_axis


LOCK_SHA = "94b68bc418327b4d252b4cbcc94246989d29d238ee6906953c8fff4abc899d2b"
E308_PIXEL_PLAN_SHA = "50b74064b5bb141a1f90341a0ef652219c5cd517a13226769f6fe397ce1b788c"
CLASSES = ("Tumor-Nucleus", "Nucleus")
PUBLIC_ENTRIES = (1, 4)
CORE_UM = 217.5


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return sha256(payload).hexdigest()


def read(path, pin):
    content = path.read_bytes()
    check(digest(content) == pin, "Locked file digest changed")
    return json.loads(content)


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def index_rows(rows, field):
    keys = [row[field] for row in rows]
    check(
        tuple(sorted(keys)) == PUBLIC_ENTRIES,
        "Expected exactly the two original public field entries",
    )
    return dict(zip(keys, rows, strict=True))


def select_centers(raw, reference):
    size = reference["native_slide"]["dimensions_xy"]
    pitch = np.asarray(reference["native_slide"]["microns_per_pixel_xy"])
    original = reference["geometry_candidate"]
    center = np.asarray(original["center_xy_px"])
    bounds = np.r_[center - CORE_UM / (2 * pitch), center + CORE_UM / (2 * pitch)]
    check(
        np.all(
            np.abs(bounds - original["assessment_continuous_bounds_xyxy_px"]) <= 5.1e-5
        ),
        "Calculated core differs from authored geometry",
    )

    counts = Counter()
    groups = defaultdict(list)
    for row in raw:
        label, box = row["class"], tuple(row["native_l0_xyxy"])
        a, b, c, d = box
        check(
            label in CLASSES and 0 <= a < c <= size[0] and 0 <= b < d <= size[1],
            "Original box label or source extent differs",
        )
        counts[label] += 1
        groups[box].append(label)
    check(
        counts == reference["parsed_rectangle_counts"],
        "Original class denominators differ",
    )
    originals = sum(len(v) - len(set(v)) for v in groups.values())
    conflicts = sum(len(set(v)) > 1 for v in groups.values())
    check(
        originals == reference["duplicate_exact_labeled_rectangles"]
        and conflicts == reference["exact_geometry_class_conflicts"],
        "Original duplicate or conflict denominator differs",
    )
    clean = Counter()
    eligible = Counter()
    edges = Counter()
    coords = []
    labels = []
    for (a, b, c, d), names in groups.items():
        if len(set(names)) != 1:
            continue
        label = names[0]
        clean[label] += 1
        x0, y0, x1, y1 = bounds
        if a >= x0 and b >= y0 and c <= x1 and d <= y1:
            eligible[label] += 1
            coords.append(((a + c) / 2, (b + d) / 2))
            labels.append(label)
        elif max(a, x0) < min(c, x1) and max(b, y0) < min(d, y1):
            edges[label] += 1
    check(
        clean == reference["unambiguous_unique_rectangle_counts"]
        and eligible == original["fully_contained_unambiguous_unique_boxes"]
        and edges == original["additional_edge_intersecting_unambiguous_unique_boxes"],
        "Original locked support changed",
    )
    at_center = defaultdict(set)
    for xy, label in zip(coords, labels, strict=True):
        at_center[xy].add(label)
    return {
        "center_l0_xy": center,
        "l0_pitch_xy": pitch,
        "centers_l0": np.asarray(coords),
        "labels": np.asarray(labels),
        "support": {
            "raw_box_counts": dict(counts),
            "exact_duplicate_labeled_rectangles": originals,
            "exact_rectangles_with_class_conflicts": conflicts,
            "fully_contained_unique_counts": dict(eligible),
            "edge_intersecting_excluded_counts": dict(edges),
            "eligible_boxes_sharing_a_center": len(coords) - len(at_center),
            "eligible_distinct_centers_with_both_classes": sum(
                len(v) > 1 for v in at_center.values()
            ),
        },
    }


def e304_fields(args, pins):
    reference = index_rows(
        read(args.reference, pins["e304_reference_sha256"])["entries"],
        "qupath_entry_id",
    )
    locations = read(args.boxes, pins["e304_parsed_boxes_sha256"])
    check(
        locations["e304_receipt_sha256"] == pins["e304_reference_sha256"],
        "Box export lineage changed",
    )
    box_rows = index_rows(locations["entries"], "public_qupath_entry")
    fields = {}
    for entry, row in box_rows.items():
        check(
            row["annotation_member_sha256"]
            == reference[entry]["annotation_member"]["sha256"],
            "Original annotation-member hash changed",
        )
        fields[entry] = select_centers(row["boxes"], reference[entry])
    return fields


def check_handoff(args, pins, fields):
    routes = index_rows(
        read(args.e307, pins["e307_source_geometry_sha256"])["entries"],
        "public_qupath_entry",
    )
    structural = index_rows(
        read(args.e308_structure, pins["e308_structural_receipt_sha256"]), "entry"
    )
    manifest = read(args.crop_manifest, args.crop_manifest_sha256)
    quality = read(args.blind_quality, args.blind_quality_sha256)
    receipt = read(args.e308_receipt, manifest["e308_receipt_sha256"])
    check(
        manifest["schema"] == 1
        and quality["schema"] == 1
        and quality["crop_manifest_sha256"] == args.crop_manifest_sha256
        and quality["score_blind"] is True
        and quality["source_roles_blinded"] is True
        and receipt["schema"] == 1
        and receipt["preflight_plan_sha256"] == E308_PIXEL_PLAN_SHA,
        "Expected a committed reconstruction and independently bound blind quality seal",
    )
    crops = index_rows(manifest["fields"], "public_qupath_entry")
    validations = index_rows(quality["fields"], "public_qupath_entry")
    reconstruction = index_rows(receipt["fields"], "public_qupath_entry")
    for entry, field in fields.items():
        route, crop, mark, validated = (
            routes[entry],
            crops[entry],
            structural[entry],
            reconstruction[entry],
        )
        eligibility = validations[entry]
        png = Path(crop["png"])
        expected_shape = route["context_enclosing_level_1_dimensions_wh_px"]
        check(
            png.name == str(png)
            and png.suffix == ".png"
            and crop["level1_bounds_xyxy"]
            == route["context_enclosing_level_1_bounds_xyxy_px"]
            and crop["source_header_sha256"] == mark["header_sha256"]
            and all(
                crop[key] == validated[key]
                for key in ("png_sha256", "level1_bounds_xyxy", "source_header_sha256")
            )
            and validated["rgb_dimensions_xy"] == expected_shape
            and validated["native_origin_registration_pass"] is True,
            "Crop lineage, dimensions or origin departed from the exact scope",
        )
        check(
            eligibility["png_sha256"] == crop["png_sha256"]
            and eligibility["pass"] is True
            and eligibility["architecture_and_nuclei_evaluable"] is True
            and eligibility["no_material_focus_defect_or_artifact"] is True
            and eligibility["no_missing_context"] is True,
            "A fixed field did not pass the blinded quality gate",
        )
        field.update(
            crop=args.crop_manifest.parent / png,
            crop_sha=crop["png_sha256"],
            l1_bounds=np.asarray(crop["level1_bounds_xyxy"], dtype=np.int64),
        )


def prepare_context(field, spacing):
    raw = field["crop"].read_bytes()
    check(digest(raw) == field["crop_sha"], "Committed native crop changed")
    bounds = field["l1_bounds"]
    l1_mpp = field["l0_pitch_xy"] * 2
    center = field["center_l0_xy"] / 2
    start, stop = center - CONTEXT / (2 * l1_mpp), center + CONTEXT / (2 * l1_mpp)
    check(
        np.array_equal(bounds, np.r_[np.floor(start), np.ceil(stop)]),
        "Crop is not the exact outward-enclosing 1344 µm interval",
    )
    with Image.open(BytesIO(raw), formats=["PNG"]) as image:
        check(
            image.mode == "RGB" and image.size == tuple(bounds[2:] - bounds[:2]),
            "Expected exact verified RGB crop",
        )
        grid = np.asarray(image)
        scale = int(CONTEXT / spacing)
        edges_x, edges_y = np.linspace(
            start - bounds[:2], stop - bounds[:2], scale + 1
        ).T
        grid = resize_area_axis(
            resize_area_axis(grid, edges_x, axis=1), edges_y, axis=0
        )
    return np.clip(np.rint(grid), 0, 255).astype(np.uint8)


def center_scores(field, posterior, spacing):
    side = int(FOOTPRINT / spacing)
    check(
        posterior.shape == (side, side)
        and posterior.dtype == np.float32
        and np.all(
            np.isfinite(posterior) & (posterior >= 0) & (posterior <= 1 + 1.2e-7)
        ),
        "Expected the original finite posterior grid and channel",
    )
    relative = (field["centers_l0"] - field["center_l0_xy"]) * field["l0_pitch_xy"]
    check(
        np.all(np.abs(relative) <= CORE_UM / 2), "A box center escaped the fixed core"
    )
    indices = np.floor((relative + FOOTPRINT / 2) / spacing).astype(np.int64)
    check(np.all((indices >= 0) & (indices < side)), "Center index outside posterior")
    return posterior[indices[:, 1], indices[:, 0]]


def layer_metrics(values, labels, old_cutoff, transfers):
    pos = labels == CLASSES[0]
    n, m = int(pos.sum()), int((~pos).sum())
    check(
        n > 0 and m > 0 and n + m == len(values),
        "Both authored classes must be represented",
    )
    ranks = rankdata(values, method="average")
    auc = (ranks[pos].sum() - n * (n + 1) / 2) / (n * m)
    vals, inverse = np.unique(values, return_inverse=True)
    pos_bins = np.bincount(inverse[pos], minlength=len(vals))
    comparator_bins = np.bincount(inverse[~pos], minlength=len(vals))
    concordant_pairs = pos_bins @ (np.cumsum(comparator_bins) - comparator_bins)
    tied_pairs = pos_bins @ comparator_bins
    check(
        abs(auc - (concordant_pairs + tied_pairs / 2) / (n * m)) < 1e-12,
        "Independent tied-rank area differs",
    )
    output = {
        "authored_class_center_auroc": float(auc),
        "cross_class_exact_score_tie_pairs": int(tied_pairs),
        "possible_cross_class_pairs": n * m,
        "class_results": {},
    }
    for label in CLASSES:
        selected = values[labels == label]
        existing = {
            "threshold": old_cutoff,
            "retained_inclusive_count": int((selected >= old_cutoff).sum()),
            "equal_to_cutoff_count": int((selected == old_cutoff).sum()),
        }
        followups = {}
        for rate, point in transfers.items():
            strict = int((selected > point["cutoff"]).sum())
            tie = int((selected == point["cutoff"]).sum())
            followups[rate] = {
                "cutoff": point["cutoff"],
                "strict_retained_count": strict,
                "equal_to_cutoff_count": tie,
                "inclusive_retained_count": strict + tie,
                "fractional_tie_expected_retained_count": strict
                + tie * point["tie_fraction"],
            }
        output["class_results"][label] = {
            "n_centers": len(selected),
            "mean_soft_score": float(selected.astype(float).mean()),
            "e62_original_fixed_gate": existing,
            "e106_transfer": followups,
        }
    return output


def predictions(args, fields, pins):
    adapter = run_e94_mask_inference
    for module, key in (
        (adapter, "e94_frozen_adapter_sha256"),
        (beetle_roi_inference, "beetle_cpu_worker_sha256"),
        (run_skrede_tumour_field_pilot, "skrede_cpu_worker_sha256"),
    ):
        check(
            digest(Path(module.__file__).read_bytes()) == pins[key],
            "Original frozen model adapter changed",
        )
    masks = {entry: {} for entry in fields}
    model_pins = {}
    for arm, assets in (("beetle", args.beetle_assets), ("skrede", args.skrede_assets)):
        worker = adapter.predictor(
            SimpleNamespace(
                arm=arm,
                assets=assets,
                threads=args.threads,
                skrede_checkpoint=args.skrede_checkpoint,
            )
        )
        model_pins[arm] = adapter.loaded_model_pin(arm)
        channels = adapter.ARM_KEYS[arm]
        for entry, field in fields.items():
            output = worker(prepare_context(field, SPACING[channels[0]]))
            check(set(output) == set(channels), "Frozen model changed channel set")
            for channel, posterior in output.items():
                masks[entry][channel] = center_scores(
                    field, posterior, SPACING[channel]
                )
        del worker
    return masks, model_pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "score"), required=True)
    for name in (
        "lock",
        "reference",
        "boxes",
        "e307",
        "e308-structure",
        "crop-manifest",
        "e308-receipt",
        "blind-quality",
        "e62",
        "e106",
        "beetle-assets",
        "skrede-assets",
        "skrede-checkpoint",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--crop-manifest-sha256")
    parser.add_argument("--blind-quality-sha256")
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    protocol = read(args.lock, LOCK_SHA)
    pins = protocol["inputs"]
    fields = e304_fields(args, pins)
    result = {
        "experiment": "E310",
        "protocol_sha256": LOCK_SHA,
        "fields": {
            entry: {"support": field["support"]} for entry, field in fields.items()
        },
    }
    if args.stage == "preflight":
        result["status"] = "geometry_only"
        write(args.output, result)
        return
    e62 = read(args.e62, pins["e62_original_fixed_cutoff_lock_sha256"])
    e106 = read(args.e106, pins["e106_source_transfer_lock_sha256"])
    check_handoff(args, pins, fields)
    scores, model_pins = predictions(args, fields, pins)
    for entry, mask in scores.items():
        result["fields"][entry]["channel_results"] = {
            channel: layer_metrics(
                values,
                fields[entry]["labels"],
                e62["thresholds"][channel],
                e106["model_cutoffs"].get(channel, {}).get("targets", {}),
            )
            for channel, values in mask.items()
        }
    result.update(
        status="completed",
        model_pins=model_pins,
        crop_manifest_sha256=args.crop_manifest_sha256,
        blind_quality_sha256=args.blind_quality_sha256,
    )
    write(args.output, result)


if __name__ == "__main__":
    main()
