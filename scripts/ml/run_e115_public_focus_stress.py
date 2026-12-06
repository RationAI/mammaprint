"""Prepare and score the fixed E115 public native H&E focus stress pilot."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


SOURCE_SHA256 = "31b4e20e9ca3f7948713740c94a453a492bb02878b0ea23e3b3d95065fd0131a"
CONTEXT = 640
CENTER_MIN, CENTER_MAX = 203, 438
GRID = (7, 5)
STUDY_SEED = "E115 geometry first v1"
FIELDS = ("field_alias", "focus", "density", "reason")
FOCUS = {"adequate", "uncertain", "poor", "ungradable"}
DENSITY = {"sparse", "intermediate", "dense", "ungradable"}
STRATA = ("sparse", "dense")
VARIANTS = ("original", "blur_0.5_um", "blur_1.0_um", "step", "blur_1.0_um_and_step")
INSTRUCTIONS = """# Blinded H&E field review

Review all 35 aliases in this packet and use these source images alone. Each field has a 640 \N{MULTIPLICATION SIGN} 640 native-pixel context and an unchanged 235 \N{MULTIPLICATION SIGN} 235 native-pixel center. Use the center for both ratings. Use the surround to distinguish local cellularity from vacant space and any apparent loss of fine detail. The sheets include the native center and a downsampled context with a center guide. Open the full-size files under `fields/` when detail is uncertain.

Enter one row per alias, in template order. Do not select or substitute fields.

- **Focus**. Use `adequate` when nuclear borders and chromatin details are clear wherever there are scorable nuclei. Use `uncertain` when the evidence is equivocal, `poor` when there is convincing local loss of detail despite visible tissue, or `ungradable` when the center has less than half evaluable tissue or too few visible nuclei to judge focus. Do not infer the cause or scan hardware from the image.
- **Density**. Judge scorable tissue within the center. Use `sparse` if most nuclear profiles are separated by roughly a typical nuclear diameter or more. Use `dense` if most profiles crowd together with gaps of roughly half a diameter or less. Use `intermediate` for the middle range or mixed density. Use `ungradable` if less than half the center has evaluable tissue or if nuclear profiles cannot be resolved. Do not count white space as sparse tissue.
- **Reason**. Add a short, descriptive phrase for each uncertain, poor or ungradable rating and whenever a feature made the density difficult to judge. Avoid diagnosing the field or calling mitoses. Evaluable tissue can be sparse or dense. If either quota of four apparently sharp fields would be short, report the observed count and preserve the original ratings.

Return the completed `ratings.csv` plus an optional note on ambiguity. Review this packet independently. Keep the source, other review, and scores out of the review.
"""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def grid_origins(width, height):
    """Mid-bin origins over the full in-bounds origin range on each axis."""
    nx, ny = GRID
    valid_width, valid_height = width - CONTEXT + 1, height - CONTEXT + 1
    if valid_width < nx or valid_height < ny:
        raise ValueError("ROI has fewer positions than grid bins")
    return [
        (
            (2 * col + 1) * valid_width // (2 * nx),
            (2 * row + 1) * valid_height // (2 * ny),
        )
        for row in range(ny)
        for col in range(nx)
    ]


def raster_context(source, origin):
    x, y = origin
    crop = source.crop((x, y, x + CONTEXT, y + CONTEXT))
    crop.info.clear()
    center = crop.crop((CENTER_MIN, CENTER_MIN, CENTER_MAX, CENTER_MAX))
    return crop, center


def prepare_packet(packet, source, origins, alias_prefix):
    fields_dir = packet / "fields"
    fields_dir.mkdir(parents=True, mode=0o700)
    (packet / "instructions.md").write_text(INSTRUCTIONS)
    rows = []
    sheet_size = 5
    thumb_size = 236
    for batch_start in range(0, len(origins), sheet_size):
        sheet = Image.new("RGB", (sheet_size * (thumb_size + 12) + 10, 527), "white")
        draw_sheet = ImageDraw.Draw(sheet)
        for col, origin in enumerate(origins[batch_start : batch_start + sheet_size]):
            alias = f"{alias_prefix}{batch_start + col + 1:02d}"
            crop, center = raster_context(source, origin)
            crop.save(fields_dir / f"{alias}-context.png")
            center.save(fields_dir / f"{alias}-center.png")
            guided = crop.resize((thumb_size, thumb_size), Image.Resampling.BOX)
            low = round(CENTER_MIN * thumb_size / CONTEXT)
            high = round(CENTER_MAX * thumb_size / CONTEXT) - 1
            ImageDraw.Draw(guided).rectangle(
                (low, low, high, high), outline="#00ceff", width=2
            )
            x = 10 + col * (thumb_size + 12)
            draw_sheet.text((x, 6), alias, fill="black", font_size=16)
            sheet.paste(guided, (x, 31))
            draw_sheet.text((x, 273), "Native center", fill="black", font_size=13)
            sheet.paste(center, (x, 291))
            rows.append(
                {
                    "field_alias": alias,
                    "origin_xy_px": origin,
                    "context_rgb_sha256": sha256(crop.tobytes()),
                    "center_rgb_sha256": sha256(center.tobytes()),
                }
            )
        sheet.save(packet / f"sheet-{batch_start // sheet_size + 1:02d}.png")
    with (packet / "ratings.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({"field_alias": row["field_alias"]} for row in rows)
    return rows


def read_sources(manifest, expected_sha=SOURCE_SHA256):
    if file_sha256(manifest) != expected_sha:
        raise ValueError("Source asset manifest SHA-256 mismatch")
    sources = json.loads(manifest.read_text())
    if sources.get("coordinate_frame") != "native_roi_pixel_edge_xy":
        raise ValueError("Unexpected source coordinates")
    entries = sources["rois"]
    if len(entries) != 2 or {row["roi_id"] for row in entries} != {"006", "100"}:
        raise ValueError("Unexpected public ROI roster")
    for row in entries:
        if (
            row["native_origin_xy"] != [0, 0]
            or row["rgb_basename"] != f"{row['roi_id']}.png"
        ):
            raise ValueError("Unexpected native ROI origin or asset")
    return entries


def open_verified_source(manifest, row):
    asset = manifest.parent / row["rgb_basename"]
    if file_sha256(asset) != row["rgb_sha256"]:
        raise ValueError("Source RGB PNG SHA-256 mismatch")
    with Image.open(asset) as opened:
        if opened.mode != "RGB" or opened.size != tuple(row["size_xy_px"]):
            raise ValueError("Unexpected native raster mode or size")
        return opened.copy()


def prepare(manifest, output):
    entries = read_sources(manifest)
    output.mkdir(mode=0o700)
    root = output / "blind"
    root.mkdir(mode=0o700)
    ordered = sorted(
        entries, key=lambda row: sha256(f"{STUDY_SEED}:packet:{row['roi_id']}".encode())
    )
    packets = []
    for index, row in enumerate(ordered, start=1):
        packet = f"packet-{index}"
        origins = sorted(
            grid_origins(*row["size_xy_px"]),
            key=lambda xy: sha256(
                f"{STUDY_SEED}:priority:{row['roi_id']}:{xy[0]}:{xy[1]}".encode()
            ),
        )
        image = open_verified_source(manifest, row)
        fields = prepare_packet(root / packet, image, origins, "KM"[index - 1])
        packets.append({"packet_alias": packet, "source": row, "fields": fields})
    write_json(
        output / "routing.private.json",
        {
            "asset_manifest_sha256": file_sha256(manifest),
            "context_size_px": CONTEXT,
            "center_bbox_xyxy_px": [CENTER_MIN, CENTER_MIN, CENTER_MAX, CENTER_MAX],
            "packets": packets,
        },
    )


def describe(samples):
    values = np.asarray(samples, dtype=np.float64)
    if not values.size:
        return {"n": 0, "q25": None, "median": None, "q75": None}
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    return {
        "n": int(values.size),
        "q25": float(q25),
        "median": float(median),
        "q75": float(q75),
    }


def luma(rgb):
    return np.einsum("...i,i->...", rgb, [0.299, 0.587, 0.114], dtype=np.float64) / 255


def sobel_score(rgb, mpp_xy):
    square = luma(rgb[CENTER_MIN:CENTER_MAX, CENTER_MIN:CENTER_MAX])
    native_gradients = [
        ndimage.sobel(square, axis=axis)[1:-1, 1:-1] / (8 * mpp)
        for axis, mpp in ((1, mpp_xy[0]), (0, mpp_xy[1]))
    ]
    return -float(np.mean(native_gradients[0] ** 2 + native_gradients[1] ** 2))


def perturbation_scores(rgb, mpp_xy):
    native = np.asarray(rgb, dtype=np.float64)
    if native.shape != (CONTEXT, CONTEXT, 3) or min(mpp_xy) <= 0:
        raise ValueError("Invalid native RGB context geometry or calibration")
    step = np.full((1, CONTEXT, 1), -8.0)
    step[:, CONTEXT // 2 :] = 8.0
    weaker, stronger = (
        ndimage.gaussian_filter(
            native,
            (blur_um / mpp_xy[1], blur_um / mpp_xy[0], 0),
            mode="reflect",
            truncate=4,
        )
        for blur_um in (0.5, 1.0)
    )
    views = (
        native,
        weaker,
        stronger,
        np.clip(native + step, 0, 255),
        np.clip(stronger + step, 0, 255),
    )
    return {
        name: sobel_score(view, mpp_xy)
        for name, view in zip(VARIANTS, views, strict=True)
    }


def paired_grid_segments(oriented_rgb):
    """Return vertical grid-vs-offset pairs after orienting the lines as columns."""
    height, width = oriented_rgb.shape[:2]
    samples = []
    for start in range(64, height - 383, 512):
        for grid in range(512, width - 256, 512):
            strips = oriented_rgb[
                start : start + 384, [grid - 1, grid, grid + 255, grid + 256]
            ]
            intensity = luma(strips) * 255
            boundary = np.abs(intensity[:, 1] - intensity[:, 0])
            offset = np.abs(intensity[:, 3] - intensity[:, 2])
            tissue = (strips.min(axis=-1) < 220) & (np.ptp(strips, axis=-1) >= 12)
            shared = tissue.all(axis=-1)
            coverage = int(shared.sum())
            item = {
                "all_boundary_dn": float(boundary.mean()),
                "all_offset_dn": float(offset.mean()),
                "paired_tissue_pixels": coverage,
            }
            if coverage >= 192:
                item["tissue_boundary_dn"] = float(boundary[shared].mean())
                item["tissue_offset_dn"] = float(offset[shared].mean())
            samples.append(item)
    return samples


def summarize_grid(samples, along_mpp):
    qualified = [row for row in samples if "tissue_boundary_dn" in row]
    result = {
        "complete_segments": len(samples),
        "physical_length_per_segment_um": 384 * along_mpp,
        "qualifying_tissue_segments": len(qualified),
        "shared_tissue_pixels_in_qualifying_segments": sum(
            row["paired_tissue_pixels"] for row in qualified
        ),
    }
    for group, rows in (("all", samples), ("tissue", qualified)):
        boundary = [row[f"{group}_boundary_dn"] for row in rows]
        offset = [row[f"{group}_offset_dn"] for row in rows]
        change = [left - right for left, right in zip(boundary, offset, strict=True)]
        result[group] = {
            "grid_boundary_dn": describe(boundary),
            "parallel_offset_dn": describe(offset),
            "paired_excess_dn": describe(change),
            "positive_excess_segments": sum(value > 0 for value in change),
        }
    return result


def grid_audit(manifest, output):
    entries = read_sources(manifest)
    output.mkdir(mode=0o700)
    results = {}
    for row in entries:
        rgb = np.asarray(open_verified_source(manifest, row))
        mpp_x, mpp_y = row["mpp_xy"]
        results[row["roi_id"]] = {
            "vertical": summarize_grid(paired_grid_segments(rgb), mpp_y),
            "horizontal": summarize_grid(
                paired_grid_segments(rgb.transpose(1, 0, 2)), mpp_x
            ),
        }
    write_json(
        output / "grid.json",
        {
            "source_manifest_sha256": file_sha256(manifest),
            "units": "8-bit luma digital numbers per adjacent native pixel pair",
            "scope": "public served JPEG grid, scanner-native seam unverified",
            "by_public_donor": results,
        },
    )


def load_ratings(path, digest, fields):
    if file_sha256(path) != digest:
        raise ValueError("Returned ratings SHA-256 mismatch")
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Wrong ratings schema")
        rows = list(reader)
    if [row["field_alias"] for row in rows] != [row["field_alias"] for row in fields]:
        raise ValueError(
            "Ratings must include each frozen alias exactly once and in the original order"
        )
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Malformed ratings row")
        if row["focus"] not in FOCUS or row["density"] not in DENSITY:
            raise ValueError("Invalid focus or density rating")
        if (row["focus"] != "adequate" or row["density"] == "ungradable") and not row[
            "reason"
        ].strip():
            raise ValueError("Missing explanation for a focus or density exclusion")
    return rows


def select_fields(rated):
    eligible = {
        stratum: [
            row
            for row in rated
            if row["focus"] == "adequate" and row["density"] == stratum
        ]
        for stratum in STRATA
    }
    return {
        name: {
            "eligible": len(rows),
            "shortfall": max(0, 4 - len(rows)),
            "fields": rows[:4],
        }
        for name, rows in eligible.items()
    }


def summarize_scores(rows):
    table = [row["scores"] for row in rows]
    monotonic = sum(
        row["original"] < row["blur_0.5_um"] < row["blur_1.0_um"] for row in table
    )
    delta = {
        name: [row[name] - row["original"] for row in table] for name in VARIANTS[1:]
    }
    return {
        "original_score": describe([row["original"] for row in table]),
        "change_vs_original": {
            name: describe(values) for name, values in delta.items()
        },
        "strict_monotonic_blur_fields": monotonic,
        "step_smaller_than_strong_blur_fields": sum(
            abs(step) < abs(blur)
            for step, blur in zip(delta["step"], delta["blur_1.0_um"], strict=True)
        ),
        "step_added_after_strong_blur": describe(
            [row["blur_1.0_um_and_step"] - row["blur_1.0_um"] for row in table]
        ),
    }


def score_reviewed(manifest, routing, routing_sha, ratings, rating_digests, output):
    entries = {row["roi_id"]: row for row in read_sources(manifest)}
    if file_sha256(routing) != routing_sha:
        raise ValueError("Private routing receipt SHA-256 mismatch")
    parts = json.loads(routing.read_text())
    if (
        parts["asset_manifest_sha256"] != file_sha256(manifest)
        or parts["context_size_px"] != CONTEXT
        or parts["center_bbox_xyxy_px"]
        != [CENTER_MIN, CENTER_MIN, CENTER_MAX, CENTER_MAX]
    ):
        raise ValueError("Private routing sources or raster geometry differ")
    packets = parts["packets"]
    if len(packets) != 2 or {row["source"]["roi_id"] for row in packets} != set(
        entries
    ):
        raise ValueError("Unexpected blinded packet set")
    reviewed = [
        load_ratings(path, digest, packet["fields"])
        for path, digest, packet in zip(ratings, rating_digests, packets, strict=True)
    ]
    locked = []
    for packet, rows in zip(packets, reviewed, strict=True):
        row = entries[packet["source"]["roi_id"]]
        if packet["source"] != row:
            raise ValueError("The packet source does not match the pinned asset")
        frozen = {field["field_alias"]: field for field in packet["fields"]}
        strata = select_fields(rows)
        for stratum in strata.values():
            stratum["fields"] = [
                frozen[rated["field_alias"]] for rated in stratum["fields"]
            ]
        locked.append(
            {
                "packet_alias": packet["packet_alias"],
                "source": row,
                "strata": strata,
                "focus_counts": {
                    name: sum(row["focus"] == name for row in rows)
                    for name in sorted(FOCUS)
                },
                "density_counts": {
                    name: sum(row["density"] == name for row in rows)
                    for name in sorted(DENSITY)
                },
            }
        )
    output.mkdir(mode=0o700)
    selection = output / "selection.private.json"
    write_json(
        selection,
        {
            "routing_sha256": routing_sha,
            "ratings_sha256": rating_digests,
            "packets": locked,
        },
    )
    result = {}
    details = {}
    for packet in locked:
        row = packet["source"]
        image = open_verified_source(manifest, row)
        result[row["roi_id"]] = {
            "focus_counts": packet["focus_counts"],
            "density_counts": packet["density_counts"],
            "strata": {},
        }
        details[row["roi_id"]] = {}
        for name, stratum in packet["strata"].items():
            records = []
            for field in stratum["fields"]:
                rgb, center = raster_context(image, field["origin_xy_px"])
                if (
                    sha256(rgb.tobytes()) != field["context_rgb_sha256"]
                    or sha256(center.tobytes()) != field["center_rgb_sha256"]
                ):
                    raise ValueError(
                        "Selected field does not reproduce the blinded RGB pixels"
                    )
                records.append(
                    {
                        "field_alias": field["field_alias"],
                        "scores": perturbation_scores(rgb, row["mpp_xy"]),
                    }
                )
            result[row["roi_id"]]["strata"][name] = {
                "eligible": stratum["eligible"],
                "shortfall": stratum["shortfall"],
                "scored": len(records),
                **summarize_scores(records),
            }
            details[row["roi_id"]][name] = records
    write_json(output / "scores.private.json", details)
    write_json(
        output / "sobel.json",
        {
            "source_manifest_sha256": file_sha256(manifest),
            "selection_sha256": file_sha256(selection),
            "units": "negative squared grayscale gradient in inverse square micrometers",
            "scope": "same pixel synthetic blur and intensity step; no optical calibration or model inference",
            "by_public_donor": result,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("prepare", "grid", "score"), default="prepare"
    )
    parser.add_argument("--asset-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--routing", type=Path)
    parser.add_argument("--routing-sha256")
    parser.add_argument("--ratings", nargs=2, type=Path)
    parser.add_argument("--ratings-sha256", nargs=2)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.asset_manifest, args.output)
    elif args.mode == "grid":
        grid_audit(args.asset_manifest, args.output)
    else:
        if not all(
            (args.routing, args.routing_sha256, args.ratings, args.ratings_sha256)
        ):
            parser.error(
                "score requires the routing path and digest, plus both returned ratings paths and digests"
            )
        score_reviewed(
            args.asset_manifest,
            args.routing,
            args.routing_sha256,
            args.ratings,
            args.ratings_sha256,
            args.output,
        )


if __name__ == "__main__":
    main()
