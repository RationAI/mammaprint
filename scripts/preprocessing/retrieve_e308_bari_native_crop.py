"""Verify E308's fixed plans, self-test the decoder, or acquire the two bounded Bari crops."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from io import BytesIO
from itertools import pairwise
from math import isclose
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PIL import Image, ImageChops


ROOT = Path(__file__).resolve().parents[2] / "outputs/mask-error-driven-loop-20261205"
E304 = ROOT / "e304-altini-native-nucleus-reference.json"
E307 = ROOT / "e307-bari-native-crop-route.json"
E308 = ROOT / "e308-bari-crop-transport.json"
ZENODO = "https://zenodo.org/records/7708123/files/"
JPEG_PREFIX = 660
TARGET_MPP = 0.5
TARGET_SIZE = 2688
EXPECTED_PIXEL_BYTES = {1: 6_074_005, 4: 5_820_809}
REQUEST_INTERVAL = 1.25
RATE_LIMIT_FALLBACK = 60


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Header:
    sof: int
    dri: int
    sos: int
    width: int
    height: int
    sampling: tuple[tuple[int, ...], ...]
    restart: int

    @property
    def tile_size(self):
        return self.restart * 8, 8


def parse_header(data):
    """Accept only the three-component baseline 4:4:4 format verified on Bari."""
    require(data[:2] == b"\xff\xd8", "JPEG SOI is missing")
    sof = dri = None
    cursor = 2
    while cursor < len(data):
        marker = cursor
        require(cursor + 4 <= len(data) and data[cursor] == 255, "Bad JPEG marker")
        code = data[cursor + 1]
        length = int.from_bytes(data[cursor + 2 : cursor + 4], "big")
        cursor += length + 2
        require(
            length >= 2 and cursor <= len(data), "JPEG segment lies beyond the header"
        )
        segment = data[marker + 4 : cursor]
        if code == 0xC0:
            require(sof is None and len(segment) == 15, "Unexpected baseline frame")
            precision, height, width, count = struct.unpack_from(">BHHB", segment)
            sampling = tuple(
                (cid, hv >> 4, hv & 15, q)
                for cid, hv, q in struct.iter_unpack("BBB", segment[6:])
            )
            require(
                precision == 8
                and count == 3
                and all(h == v == 1 for _, h, v, _ in sampling),
                "Unsupported JPEG sampling",
            )
            sof = marker
        elif code == 0xDD:
            require(dri is None and len(segment) == 2, "Unexpected JPEG DRI")
            restart = int.from_bytes(segment, "big")
            require(restart > 0, "JPEG DRI cannot be zero")
            dri = marker
        elif code == 0xDA:
            require(
                sof is not None and dri is not None and cursor == len(data),
                "JPEG header must stop exactly at the entropy boundary",
            )
            require(
                len(segment) == 10
                and segment[0] == 3
                and segment[-3:] == b"\x00\x3f\x00",
                "Unsupported JPEG scan",
            )
            require(
                tuple(segment[1:7:2]) == tuple(component[0] for component in sampling),
                "JPEG scan order disagrees with frame",
            )
            return Header(sof, dri, marker, width, height, sampling, restart)
        else:
            require(
                code in (0xC4, 0xDB, 0xFE) or 0xE0 <= code <= 0xEF,
                "Unsupported JPEG header segment",
            )
    raise ValueError("JPEG SOS is missing")


def make_tile_header(source, header):
    patched = bytearray(source)
    width, height = header.tile_size
    struct.pack_into(">HH", patched, header.sof + 5, height, width)
    del patched[header.dri : header.dri + 6]
    return bytes(patched)


def restart_code(index):
    return bytes((255, 0xD0 + (index - 1) % 8))


def decode_row(data, tile_header, tile_size, starts, first_index):
    require(len(data) == starts[-1], "Unexpected JPEG row body length")
    row = Image.new("RGB", (tile_size[0] * (len(starts) - 1), tile_size[1]))
    for i, (start, end) in enumerate(pairwise(starts)):
        require(
            data[start - 2 : start] == restart_code(first_index + i),
            "JPEG opening restart marker differs from index",
        )
        require(
            data[end - 2 : end] == restart_code(first_index + i + 1),
            "JPEG closing restart marker differs from index",
        )
        require(end > start + 2, "JPEG restart interval is empty")
        jpeg = tile_header + data[start : end - 2] + b"\xff\xd9"
        with Image.open(BytesIO(jpeg), formats=("JPEG",)) as tile:
            require(
                tile.size == tile_size and tile.mode == "RGB",
                "Decoded JPEG tile disagrees with stored geometry",
            )
            tile.load()
            row.paste(tile, (i * tile_size[0], 0))
    return row


@dataclass(frozen=True)
class Row:
    start: int
    end: int
    first_index: int
    tile_starts_in_response: tuple[int, ...]


@dataclass(frozen=True)
class Plan:
    entry: int
    name: str
    source_size: int
    tile_header: bytes
    tile_size: tuple[int, int]
    cover: tuple[int, ...]
    native_bounds: tuple[int, ...]
    source_header_sha256: str
    center: tuple[float, ...]
    source_mpp: float
    row_ranges: tuple[Row, ...]
    row_body_bytes: int
    row_ranges_sha256: str


def read_plans(structures, headers):
    report = json.loads(E308.read_bytes())
    metadata = E307.read_bytes()
    require(sha256(metadata) == report["e307_receipt_sha256"], "E307 receipt changed")
    e307 = json.loads(metadata)
    previous = E304.read_bytes()
    require(sha256(previous) == e307["precedent_sha256"], "E304 receipt changed")
    published = {
        entry["qupath_entry_id"]: entry["native_slide"]
        for entry in json.loads(previous)["entries"]
    }
    require(
        tuple(item["entry"] for item in report["entries"])
        == tuple(EXPECTED_PIXEL_BYTES),
        "Unexpected E308 entry roster",
    )
    plans = []
    for record, prior in zip(report["entries"], e307["entries"], strict=True):
        entry = record["entry"]
        require(entry == prior["public_qupath_entry"], "E307/E308 entry mismatch")
        original = (headers / f"entry-{entry}-header.bin").read_bytes()
        require(
            len(original) == JPEG_PREFIX
            and sha256(original) == record["header_sha256"],
            "Local JPEG header differs from the verified prefix",
        )
        header = parse_header(original)
        index = prior["ifd1_mcu_index_structural_read"]
        index_start, index_end = index["data_range_half_open"]
        source_size = prior["source_object_bytes"]
        require(
            record["public_source_member"] == published[entry]["filename"]
            and source_size == published[entry]["bytes"],
            "Source differs from the fixed Zenodo member and size",
        )
        index_path = structures / f"cached-{source_size}-{index_start}-{index_end - 1}"
        index_body = index_path.read_bytes()
        require(
            len(index_body) == index["bytes"] and sha256(index_body) == index["sha256"],
            "Cached restart index differs from E307",
        )
        offsets = tuple(value for (value,) in struct.iter_unpack("<I", index_body))
        page = prior["pyramid"][1]
        width, height = page["dimensions_xy"]
        strip_start, strip_end = page["declared_strip_half_open"]
        tile_width, tile_height = header.tile_size
        require(
            header.width == (0 if width > 65535 else width) and header.height == height,
            "Stored SOF and TIFF dimensions disagree",
        )
        require(
            offsets[0] == len(original)
            and offsets[-1] < strip_end - strip_start
            and all(b - a >= 2 for a, b in pairwise(offsets)),
            "Invalid restart-offset index",
        )
        require(
            width % tile_width == height % tile_height == 0,
            "Restart tile does not divide the selected level",
        )
        columns, rows = width // tile_width, height // tile_height
        require(
            len(offsets) == columns * rows,
            "Restart index count disagrees with JPEG frame",
        )
        shape = next(
            g
            for g in prior["crop_interval_hypotheses"]
            if g["restart_tile_size_wh_px"] == [tile_width, tile_height]
        )
        require(
            shape == record["confirmed_crop_grid"],
            "Stored crop grid differs from the verified JPEG lattice",
        )
        x0, y0, x1, y1 = shape["covered_tile_indices_c0_r0_c1_r1"]
        require(
            0 < x0 < x1 < columns and 0 < y0 < y1 < rows,
            "Interior crop indices are invalid",
        )
        row_ranges = []
        for row in range(y0, y1):
            first = row * columns + x0
            following = row * columns + x1
            start = offsets[first] - 2
            end = offsets[following]
            local = tuple(offset - start for offset in offsets[first : following + 1])
            row_ranges.append(Row(strip_start + start, strip_start + end, first, local))
        encoded_pairs = json.dumps(
            [(row.start, row.end) for row in row_ranges], separators=(",", ":")
        ).encode()
        ranges_sha = sha256(encoded_pairs)
        require(
            ranges_sha == shape["all_range_pairs_compact_json_sha256"],
            "Computed crop ranges differ from E307",
        )
        nbytes = sum(row.end - row.start for row in row_ranges)
        require(
            nbytes
            == record["planned_pixel_row_body_bytes"]
            == EXPECTED_PIXEL_BYTES[entry],
            "Computed crop byte total differs from the fixed budget",
        )
        source_mpp_x, source_mpp_y = prior["nominal_microns_per_pixel_xy"]
        require(source_mpp_x == source_mpp_y, "Expected equal X and Y calibration")
        plans.append(
            Plan(
                entry=entry,
                name=record["public_source_member"],
                source_size=source_size,
                tile_header=make_tile_header(original, header),
                tile_size=header.tile_size,
                cover=tuple(shape["tile_cover_xyxy_px"]),
                native_bounds=tuple(prior["context_enclosing_level_1_bounds_xyxy_px"]),
                source_header_sha256=record["header_sha256"],
                center=tuple(prior["fixed_center_level_1_xy_px"]),
                source_mpp=source_mpp_x,
                row_ranges=tuple(row_ranges),
                row_body_bytes=nbytes,
                row_ranges_sha256=ranges_sha,
            )
        )
    return plans


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def retry_after_delay(value):
    if not value:
        return None
    value = value.strip()
    try:
        if value.isascii() and value.isdecimal():
            return float(int(value))
        deadline = parsedate_to_datetime(value)
        if deadline.tzinfo is not None:
            return max(0.0, deadline.timestamp() - time.time())
    except (ValueError, OverflowError, OSError):
        return None
    return None


class RateLimitError(RuntimeError):
    pass


class Downloader:
    def __init__(self):
        self.opener = build_opener(NoRedirect())
        self.next_request = 0.0

    def fetch(self, plan, row):
        count = row.end - row.start
        require(
            0 < count <= 20_000 and 0 < row.start < row.end <= plan.source_size,
            "Invalid bounded pixel request",
        )
        url = (
            ZENODO
            + quote(plan.name, safe="")
            + f"?download=1&e308_range={row.start}_{row.end - 1}"
        )
        request = Request(
            url,
            headers={
                "Range": f"bytes={row.start}-{row.end - 1}",
                "Accept-Encoding": "identity",
                "User-Agent": "e308-bari-crop/1.0",
            },
        )
        saw_rate_limit = False
        for attempt in range(5):
            time.sleep(max(0.0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + REQUEST_INTERVAL
            try:
                response = self.opener.open(request, timeout=30)
            except HTTPError as exc:
                status = exc.code
                wait = retry_after_delay(
                    exc.headers.get("Retry-After") if exc.headers else None
                )
                exc.close()
                if status == 429:
                    wait = RATE_LIMIT_FALLBACK if wait is None else wait
                    self.next_request = max(self.next_request, time.monotonic() + wait)
                    if saw_rate_limit or attempt == 4:
                        raise RateLimitError(
                            f"Zenodo returned HTTP 429 for entry {plan.entry} at row index "
                            f"{row.first_index}. Verified rows remain cached. Wait at least "
                            f"{max(REQUEST_INTERVAL, wait):g} seconds before resuming with the same output directory."
                        ) from None
                    saw_rate_limit = True
                    print(
                        f"Zenodo returned HTTP 429. Waiting {max(REQUEST_INTERVAL, wait):g} seconds before retrying once.",
                        flush=True,
                    )
                    continue
                if attempt == 4 or status not in (500, 502, 503, 504):
                    raise RuntimeError(
                        f"Entry {plan.entry} returned HTTP {status} at row index {row.first_index}"
                    ) from None
            except (TimeoutError, URLError):
                if attempt == 4:
                    raise
                wait = None
            else:
                # Retry only failures before a valid response body can be consumed.
                with response:
                    require(
                        response.status == 206 and response.geturl() == url,
                        "Request did not return an exact HTTP 206 response",
                    )
                    require(
                        response.headers.get("Content-Range")
                        == f"bytes {row.start}-{row.end - 1}/{plan.source_size}",
                        "Unexpected JPEG Content-Range",
                    )
                    require(
                        response.headers.get("Content-Length") == str(count)
                        and response.headers.get("Content-Encoding")
                        in (None, "identity"),
                        "Unexpected JPEG response body format or size",
                    )
                    data = response.read(count + 1)
                    require(len(data) == count, "Short or oversized JPEG row response")
                    return data
            self.next_request = max(
                self.next_request, time.monotonic() + max(wait or 0, 2**attempt)
            )
        raise RuntimeError("Bounded retry budget exhausted")


def cached_row(cache, plan, row, downloader, progress):
    raw_path = cache / f"{row.first_index}.row"
    pin_path = cache / f"{row.first_index}.sha256"
    cached = raw_path.exists() and pin_path.exists()
    if cached:
        data = raw_path.read_bytes()
        require(
            len(data) == row.end - row.start and sha256(data) == pin_path.read_text(),
            "Previously downloaded row failed its local digest",
        )
    else:
        data = downloader.fetch(plan, row)
    raster = decode_row(
        data,
        plan.tile_header,
        plan.tile_size,
        row.tile_starts_in_response,
        row.first_index,
    )
    if not cached:
        raw_path.write_bytes(data)
        pin_path.write_text(sha256(data))
    progress(plan.entry)
    return raster, sha256(data), cached


def exact_resample(canvas, source_origin, center, ratio, output_size):
    """Map target pixel edges into the selected level's edge-coordinate frame."""
    start = [
        c - o - size * ratio / 2
        for c, o, size in zip(center, source_origin, output_size, strict=True)
    ]
    stop = [a + n * ratio for a, n in zip(start, output_size, strict=True)]
    require(
        min(*start, canvas.width - stop[0], canvas.height - stop[1]) >= 2,
        "Decoded mosaic does not include cubic interpolation support",
    )
    transform = (ratio, 0, start[0], 0, ratio, start[1])
    return canvas.transform(
        output_size, Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC
    )


def write_verified_png(image, target):
    pending = target.with_suffix(".tmp")
    image.save(pending, format="PNG")
    with Image.open(pending, formats=("PNG",)) as readback:
        require(
            readback.size == image.size
            and readback.mode == "RGB"
            and readback.tobytes() == image.tobytes(),
            "Saved crop failed RGB readback",
        )
    pending.replace(target)
    return sha256(target.read_bytes())


def write_json_atomic(doc, target):
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(doc, indent=2) + "\n")
    pending.replace(target)


def acquire(plans, output):
    output.mkdir(mode=0o700, exist_ok=True)
    require(
        not output.is_symlink() and (output.stat().st_mode & 0o777) == 0o700,
        "Crop output must be a private mode-0700 directory",
    )
    os.umask(0o077)
    downloader = Downloader()
    counters = {p.entry: 0 for p in plans}
    manifest_fields = []
    transport_fields = []

    def progress(entry):
        counters[entry] += 1
        if counters[entry] % 40 == 0 or counters[entry] == 381:
            print(
                f"Bari entry {entry} verified {counters[entry]}/381 rows",
                flush=True,
            )

    for plan in plans:
        cache = output / f"entry-{plan.entry}-rows"
        cache.mkdir(mode=0o700, exist_ok=True)
        x0, y0, x1, y1 = plan.cover
        canvas = Image.new("RGB", (x1 - x0, y1 - y0))
        row_hashes = []
        acquired_bytes = 0

        for i, row_range in enumerate(plan.row_ranges):
            row, digest, cached = cached_row(
                cache, plan, row_range, downloader, progress
            )
            canvas.paste(row, (0, i * plan.tile_size[1]))
            row_hashes.append(digest)
            if not cached:
                acquired_bytes += row_range.end - row_range.start
        rgb = exact_resample(
            canvas,
            (x0, y0),
            plan.center,
            TARGET_MPP / plan.source_mpp,
            (TARGET_SIZE, TARGET_SIZE),
        )
        require(isclose(TARGET_SIZE * TARGET_MPP, 1344), "Unexpected output footprint")
        native_x0, native_y0, native_x1, native_y1 = plan.native_bounds
        require(
            x0 <= native_x0 < native_x1 <= x1 and y0 <= native_y0 < native_y1 <= y1,
            "Native context does not fit the decoded canvas",
        )
        native = canvas.crop(
            (native_x0 - x0, native_y0 - y0, native_x1 - x0, native_y1 - y0)
        )
        native_name = f"entry-{plan.entry}-native.png"
        native_sha256 = write_verified_png(native, output / native_name)
        resampled_name = f"entry-{plan.entry}.png"
        resampled_sha256 = write_verified_png(rgb, output / resampled_name)
        manifest_fields.append(
            {
                "public_qupath_entry": plan.entry,
                "png": native_name,
                "png_sha256": native_sha256,
                "level1_bounds_xyxy": plan.native_bounds,
                "source_header_sha256": plan.source_header_sha256,
            }
        )
        receipt = {
            "public_qupath_entry": plan.entry,
            "footprint_um_wh": [1344, 1344],
            "rgb_shape_hwc": [TARGET_SIZE, TARGET_SIZE, 3],
            "output_microns_per_pixel": TARGET_MPP,
            "output_pixel_edge_origin_level_1_xy": [
                c - 672 / plan.source_mpp for c in plan.center
            ],
            "output_to_level_1_scale": TARGET_MPP / plan.source_mpp,
            "context_center_level_1_xy": plan.center,
            "restart_rows_verified": len(row_hashes),
            "restart_row_range_pairs_sha256": plan.row_ranges_sha256,
            "all_verified_row_digests_sha256": sha256("".join(row_hashes).encode()),
            "fixed_total_encoded_row_bytes": plan.row_body_bytes,
            "encoded_row_bytes_fetched_this_invocation": acquired_bytes,
            "crop_png": resampled_name,
            "crop_png_sha256": resampled_sha256,
            "native_png": native_name,
            "native_png_sha256": native_sha256,
            "native_level1_bounds_xyxy": plan.native_bounds,
        }
        write_json_atomic(receipt, output / f"entry-{plan.entry}-receipt.json")
        transport_fields.append(
            {
                **manifest_fields[-1],
                "rgb_dimensions_xy": native.size,
                "native_origin_registration_pass": True,
                "decoded_restart_rows": len(plan.row_ranges),
                "source_restart_row_range_pairs_sha256": plan.row_ranges_sha256,
            }
        )
        print(
            f"Bari entry {plan.entry} wrote verified native and {TARGET_SIZE}x{TARGET_SIZE} crops",
            flush=True,
        )
    transport_path = output / "transport-receipt.json"
    write_json_atomic(
        {
            "schema": 1,
            "preflight_plan_sha256": sha256(E308.read_bytes()),
            "fields": transport_fields,
        },
        transport_path,
    )
    write_json_atomic(
        {
            "schema": 1,
            "e308_receipt_sha256": sha256(transport_path.read_bytes()),
            "fields": manifest_fields,
        },
        output / "acquisition-manifest.json",
    )


def self_test():
    fixture = Image.new("RGB", (80, 48))
    fixture.putdata(
        [
            ((x * 28 + y * 7) % 256, (x * 17 + y * 19) % 256, (x * 13 + y * 23) % 256)
            for y in range(48)
            for x in range(80)
        ]
    )
    buffer = BytesIO()
    fixture.save(buffer, "JPEG", quality=87, subsampling=0, restart_marker_blocks=2)
    jpeg = buffer.getvalue()
    sos = jpeg.index(b"\xff\xda")
    scan = sos + 2 + int.from_bytes(jpeg[sos + 2 : sos + 4], "big")
    original_header = bytearray(jpeg[:scan])
    header = parse_header(original_header)
    require(
        header.tile_size == (16, 8),
        "Synthetic fixture lacks expected JPEG restart markers",
    )
    struct.pack_into(">H", original_header, header.sof + 7, 0)
    patched = make_tile_header(original_header, parse_header(original_header))
    starts = [scan] + [
        i + 2
        for i in range(scan, len(jpeg) - 1)
        if jpeg[i] == 0xFF and 0xD0 <= jpeg[i + 1] <= 0xD7
    ]
    require(len(starts) == 30, "Unexpected synthetic restart count")
    mosaic = Image.new("RGB", (48, 32))
    for y in range(1, 5):
        first = y * 5 + 1
        begin, end = starts[first] - 2, starts[first + 3]
        local = tuple(p - begin for p in starts[first : first + 4])
        row_bytes = jpeg[begin:end]
        mosaic.paste(
            decode_row(row_bytes, patched, header.tile_size, local, first),
            (0, (y - 1) * 8),
        )
    with Image.open(BytesIO(jpeg)) as full:
        require(
            ImageChops.difference(full.crop((16, 8, 64, 40)), mosaic).getbbox() is None,
            "Restart mosaic differs from full JPEG decoding",
        )
    try:
        decode_row(bytes([0]) + row_bytes[1:], patched, header.tile_size, local, first)
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed synthetic restart marker passed")
    ramp = Image.new("L", (100, 100))
    ramp.putdata([2 * x for _ in range(100) for x in range(100)])
    resampled = exact_resample(ramp, (0, 0), (50.25, 50.75), 1.125, (48, 48))
    for px in (0, 23, 24, 47):
        expected = 2 * (50.25 - 48 * 1.125 / 2 + (px + 0.5) * 1.125 - 0.5)
        require(
            abs(resampled.getpixel((px, 20)) - expected) <= 1,
            "Synthetic physical grid shifted away from its requested center",
        )
    print(
        "Synthetic 4:4:4 restart mosaic, zero-width SOF repair, bad-marker rejection, and fractional-origin resampling passed."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("self-test", "plan", "acquire"))
    parser.add_argument(
        "--structures",
        type=Path,
        help="Private E307 directory containing the verified restart index ranges",
    )
    parser.add_argument(
        "--headers",
        type=Path,
        help="Private E308 directory containing the verified JPEG header prefixes",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.mode == "self-test":
        self_test()
        return
    require(
        args.structures is not None and args.headers is not None,
        "Plan and acquisition require pinned local indexes and header prefixes",
    )
    plans = read_plans(args.structures, args.headers)
    for plan in plans:
        print(
            f"Bari entry {plan.entry}: {len(plan.row_ranges)} exact rows, {plan.row_body_bytes:,} body bytes, SHA-256 {plan.row_ranges_sha256}",
            flush=True,
        )
    if args.mode == "acquire":
        require(
            args.output_dir is not None,
            "Acquisition requires an explicit private output directory",
        )
        try:
            acquire(plans, args.output_dir)
        except RateLimitError as exc:
            parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
