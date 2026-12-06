"""Stitch the fixed 512-pixel native crop on public Post-NAT-BRCA slide 102840."""

from __future__ import annotations

import argparse
import json
import math
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from scripts.preprocessing.probe_postnat_svs_range import (
    NATIVE_XY,
    PATHDB_MPP,
    SVS_BYTES,
    SVS_URL,
    RangeFile,
    decode_segment,
    native_geometry,
    native_segment,
)
from scripts.preprocessing.retrieve_postnat_native_crop import sha256


CROP_SIZE = 512
CONTEXT_UM = 1344
CENTER_TILE_RGB_SHA = "b902006f0d392d9542185a627acdce067c12ff4c0a09e00133e41a9e12796918"
CENTER_TILE_SEGMENT_SHA = (
    "a6f7bc2ce3ad763a6f6943d12d162ff1efd6d027fcbe809efc7eb76f52220b33"
)
CROP512_RECEIPT_SHA = "89024041e5bae350f2bc16f7e658e6d1314f7f5151ee24833e39a2f50883193a"


def centered_box(dimensions, size):
    width, height = dimensions
    x, y = width // 2 - size // 2, height // 2 - size // 2
    if not (0 <= x < x + size <= width and 0 <= y < y + size <= height):
        raise ValueError("Fixed crop exceeds the native image bounds")
    return x, y, x + size, y + size


def plan(page, info, box, source_size):
    width, height = info["native_image_size"]
    tile_width, tile_height = info["native_tile_size"]
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Native pixel edges are outside the verified slide")
    columns = math.ceil(width / tile_width)
    specs = [
        native_segment(page, info, row * columns + col)
        for row in range(y0 // tile_height, (y1 - 1) // tile_height + 1)
        for col in range(x0 // tile_width, (x1 - 1) // tile_width + 1)
    ]
    ranges = []
    for spec in sorted(specs, key=lambda tile: tile["tile_offset"]):
        start, count = spec["tile_offset"], spec["tile_source_bytes"]
        stop = start + count
        if not (0 <= start < stop <= source_size) or (ranges and start < ranges[-1][1]):
            raise ValueError(
                "The TIFF index has an overlapping or out-of-bounds tile segment"
            )
        if ranges and start == ranges[-1][1]:
            ranges[-1] = ranges[-1][0], stop, [*ranges[-1][2], spec]
        else:
            ranges.append((start, stop, [spec]))
    return specs, ranges


def assemble(box, tile_size, tiles):
    x0, y0, x1, y1 = box
    tile_width, tile_height = tile_size
    result = np.empty((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    coverage = np.zeros(result.shape[:2], dtype=np.uint8)
    left = min(meta["tile_origin_xy"][0] for _, meta in tiles)
    top = min(meta["tile_origin_xy"][1] for _, meta in tiles)
    right = max(meta["tile_origin_xy"][0] for _, meta in tiles) + tile_width
    bottom = max(meta["tile_origin_xy"][1] for _, meta in tiles) + tile_height
    mosaic = Image.new("RGB", (right - left, bottom - top))
    for pixels, meta in tiles:
        x, y = meta["tile_origin_xy"]
        a, b = max(x0, x), max(y0, y)
        c, d = min(x1, x + tile_width), min(y1, y + tile_height)
        result[b - y0 : d - y0, a - x0 : c - x0] = pixels[b - y : d - y, a - x : c - x]
        coverage[b - y0 : d - y0, a - x0 : c - x0] += 1
        mosaic.paste(Image.fromarray(pixels), (x - left, y - top))
    checked = np.asarray(mosaic.crop((x0 - left, y0 - top, x1 - left, y1 - top)))
    if not (coverage == 1).all() or not np.array_equal(result, checked):
        raise ValueError(
            "Two native assembly methods disagree or leave incomplete coverage"
        )
    return result


def verify_reference(path: Path, box, pixels, tiles):
    prior = json.loads((path / "receipt.json").read_bytes())
    png = (path / "tile.png").read_bytes()
    if (
        prior["url"] != SVS_URL
        or prior["expected_source_bytes"] != SVS_BYTES
        or prior["decoded_rgb_sha256"] != CENTER_TILE_RGB_SHA
        or prior["tile_source_sha256"] != CENTER_TILE_SEGMENT_SHA
        or prior["png_sha256"] != sha256(png)
    ):
        raise ValueError(
            "Previous native tile does not match the pinned independent acquisition"
        )
    with Image.open(path / "tile.png") as image:
        expected = np.asarray(image.convert("RGB"))
    row = next(meta for _, meta in tiles if meta["tile_index"] == prior["tile_index"])
    if any(row[key] != prior[key] for key in row):
        raise ValueError(
            "Prior native tile address, segment bytes or decoded hash changed"
        )
    x0, y0, x1, y1 = box
    x, y = prior["tile_origin_xy"]
    tile_width, tile_height = prior["native_tile_size"]
    if (
        not (x0 <= x < x + tile_width <= x1 and y0 <= y < y + tile_height <= y1)
        or sha256(expected.tobytes()) != CENTER_TILE_RGB_SHA
        or not np.array_equal(
            pixels[y - y0 : y - y0 + tile_height, x - x0 : x - x0 + tile_width],
            expected,
        )
    ):
        raise ValueError("Crop does not reproduce the full prior native center tile")
    return {
        "prior_tile_index": prior["tile_index"],
        "prior_decoded_rgb_sha256": CENTER_TILE_RGB_SHA,
        "prior_segment_sha256": CENTER_TILE_SEGMENT_SHA,
        "overlap_pixels": tile_width * tile_height,
    }


def load_context_reference(directory):
    raw = (directory / "receipt.json").read_bytes()
    if sha256(raw) != CROP512_RECEIPT_SHA:
        raise ValueError(
            "The context plan must come from the verified native 512-pixel crop"
        )
    previous = json.loads(raw)
    path = directory / "crop.png"
    if sha256(path.read_bytes()) != previous["png_sha256"]:
        raise ValueError("The verified 512-pixel PNG changed")
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
    if (
        pixels.shape != (CROP_SIZE, CROP_SIZE, 3)
        or sha256(pixels.tobytes()) != previous["decoded_rgb_sha256"]
    ):
        raise ValueError("The verified 512-pixel decoded RGB changed")
    return previous, pixels


def verify_context_reference(context, box, tiles, pixels):
    previous, expected = context
    overlaps = {tile["tile_index"]: tile for tile in previous["tiles"]}
    current = {tile["tile_index"]: tile for _, tile in tiles}
    x0, y0, x1, y1 = previous["half_open_crop_xyxy"]
    left, top = box[:2]
    if any(
        current.get(index) != tile for index, tile in overlaps.items()
    ) or not np.array_equal(
        expected, pixels[y0 - top : y1 - top, x0 - left : x1 - left]
    ):
        raise ValueError(
            "Context does not preserve the exact nine native segments and 512-pixel RGB crop"
        )
    return {
        "prior_512_receipt_sha256": CROP512_RECEIPT_SHA,
        "prior_512_rgb_sha256": previous["decoded_rgb_sha256"],
        "overlap_pixels": CROP_SIZE**2,
        "matching_tiles": len(overlaps),
    }


def load_reviewed_structure(source, previous):
    blocks = [
        row for row in previous["ranges"] if row["purpose"] == "TIFF structure block"
    ]
    groups = []
    for row in blocks:
        start = row["requested_range"][0]
        if groups and groups[-1][-1]["requested_range"][1] + 1 == start:
            groups[-1].append(row)
        else:
            groups.append([row])
    for group in groups:
        start = group[0]["requested_range"][0]
        stop = group[-1]["requested_range"][1] + 1
        payload = source.fetch(
            start, stop - start, "coalesced reviewed TIFF structure blocks"
        )
        for row in group:
            left, right = row["requested_range"]
            block = payload[left - start : right - start + 1]
            if sha256(block) != row["sha256"] or source.validators != (
                row["etag"],
                row["last_modified"],
            ):
                raise ValueError("A previously reviewed TIFF structure block changed")
            source.blocks[left] = block
    source.structure_frozen = True
    return {"reviewed_blocks": len(blocks), "coalesced_requests": len(groups)}


def build_crop(source, reference, receipt, context=None):
    if context is not None:
        receipt["structural_reverification"] = load_reviewed_structure(
            source, context[0]
        )
    with tifffile.TiffFile(source, name="102840.svs") as slide:
        page = slide.pages[0]
        info = native_geometry(page, NATIVE_XY, PATHDB_MPP)
        box = centered_box(NATIVE_XY, CROP_SIZE)
        specs, ranges = plan(page, info, box, source.size)
        context_size = round(CONTEXT_UM / PATHDB_MPP)
        context_box = centered_box(NATIVE_XY, context_size)
        context_specs, context_ranges = plan(page, info, context_box, source.size)
        structure_bytes = sum(item["body_bytes"] for item in source.receipts)
        context_plan = {
            "target_side_um": CONTEXT_UM,
            "half_open_crop_xyxy": list(context_box),
            "native_size": [context_size, context_size],
            "achieved_side_um": context_size * PATHDB_MPP,
            "native_tiles": len(context_specs),
            "exact_adjacent_tile_ranges": [
                [start, stop - 1] for start, stop, _ in context_ranges
            ],
            "exact_pixel_payload_bytes": sum(
                stop - start for start, stop, _ in context_ranges
            ),
            "observed_structure_bytes": structure_bytes,
            "pixel_ranges_fetched_for_context": False,
        }
        crop_size = CROP_SIZE
        if context is not None:
            previous, _ = context
            if previous["context_index_only"] != context_plan:
                raise ValueError(
                    "SVS byte layout changed from the reviewed context index"
                )
            crop_size, box, specs, ranges = (
                context_size,
                context_box,
                context_specs,
                context_ranges,
            )
            receipt["context_index_reverified"] = True
        else:
            if len(specs) != 9:
                raise ValueError(
                    "The reviewed native crop must cover exactly nine tiles"
                )
            receipt["context_index_only"] = context_plan
        receipt.update(
            info,
            half_open_crop_xyxy=box,
            crop_size=[crop_size, crop_size],
            physical_crop_um=crop_size * PATHDB_MPP,
        )
        if sum(stop - start for start, stop, _ in ranges) + 1 > source.remaining:
            raise ValueError(
                "The reviewed native tile plan exceeds the authorized schedule"
            )
        tiles = []
        for start, stop, members in ranges:
            body = source.fetch(
                start, stop - start, f"selected {crop_size}-pixel crop tile segments"
            )
            for spec in members:
                offset, count = spec["tile_offset"], spec["tile_source_bytes"]
                tiles.append(
                    decode_segment(
                        page, info, spec, body[offset - start : offset - start + count]
                    )
                )
        result = assemble(box, info["native_tile_size"], tiles)
        repeat = verify_reference(reference, box, result, tiles)
        if context is not None:
            receipt["prior_512_crop_overlap"] = verify_context_reference(
                context, box, tiles, result
            )
        receipt.update(
            tiles=[meta for _, meta in tiles],
            independent_assembly_equal=True,
            decoded_rgb_sha256=sha256(result.tobytes()),
            prior_native_tile_overlap=repeat,
            resampling="none",
        )
        return Image.fromarray(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-bytes", required=True, type=int)
    parser.add_argument("--timeout", type=float, default=8)
    parser.add_argument("--prior-tile-dir", required=True, type=Path)
    parser.add_argument("--context-from", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    context = load_context_reference(args.context_from) if args.context_from else None
    if context is not None:
        plan = context[0]["context_index_only"]
        if (
            args.max_bytes
            != plan["exact_pixel_payload_bytes"] + plan["observed_structure_bytes"] + 1
        ):
            raise ValueError(
                "Context fetch requires the exact reviewed body budget plus one sentinel byte"
            )
    args.output.mkdir(mode=0o700)
    source = RangeFile(
        SVS_URL,
        SVS_BYTES,
        args.max_bytes,
        args.timeout,
        context_read=context is not None,
    )
    receipt = {
        "url": SVS_URL,
        "expected_source_bytes": SVS_BYTES,
        "body_byte_budget": args.max_bytes,
        "tifffile": version("tifffile"),
        "imagecodecs": version("imagecodecs"),
        "ranges": source.receipts,
    }
    try:
        result = build_crop(source, args.prior_tile_dir, receipt, context=context)
        png = args.output / "crop.png"
        result.save(png)
        receipt.update(
            status="native_crop_decoded", png_sha256=sha256(png.read_bytes())
        )
    except Exception as error:
        receipt.update(
            status="incomplete", error=type(error).__name__, detail=str(error)
        )
        raise
    finally:
        receipt["response_body_bytes"] = args.max_bytes - source.remaining
        (args.output / "receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
