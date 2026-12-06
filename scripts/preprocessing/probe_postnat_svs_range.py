"""Read one native Aperio tile using bounded ranges from the official PathDB SVS."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
from importlib.metadata import version
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, build_opener

import numpy as np
import tifffile
from PIL import Image

from scripts.preprocessing.retrieve_postnat_native_crop import HOST, NoRedirect, sha256


SVS_URL = f"{HOST}/system/files/wsi/ross/Post-NAT-BRCA/test/102840.svs"
SVS_BYTES = 249_525_955
NATIVE_XY = (31_416, 35_172)
PATHDB_MPP = 0.5051
MAX_TOTAL_BYTES = 1024 * 1024
MAX_CONTEXT_BYTES = 2 * 1024 * 1024
STRUCTURE_BLOCK = 8192
MAX_REQUESTS = 70
SVS_ROUTE = re.compile(
    rf"{re.escape(HOST)}/system/files/wsi/ross/Post-NAT-BRCA/test/[0-9]+\.svs"
)


class RangeFile(io.RawIOBase):
    def __init__(
        self, url: str, size: int, max_bytes: int, timeout: float, *, context_read=False
    ):
        super().__init__()
        ceiling = (
            MAX_CONTEXT_BYTES if context_read and url == SVS_URL else MAX_TOTAL_BYTES
        )
        if (
            not SVS_ROUTE.fullmatch(url)
            or not 1 <= max_bytes <= ceiling
            or size <= max_bytes
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError(
                "Invalid approved URL, source size, body budget or timeout"
            )
        self.url = url
        self.size = size
        self.remaining = max_bytes
        self.timeout = timeout
        self.opener = build_opener(NoRedirect())
        self.position = 0
        self.receipts = []
        self.validators = None
        self.blocks = {}
        self.structure_frozen = False

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        bases = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        if whence not in bases or not 0 <= bases[whence] + offset <= self.size:
            raise ValueError("TIFF seek falls outside the reviewed source")
        self.position = bases[whence] + offset
        return self.position

    def fetch(self, start: int, count: int, purpose: str) -> bytes:
        if not (
            0 <= start < start + count <= self.size and count + 1 <= self.remaining
        ):
            raise ValueError(
                "Range would exceed the file bounds or aggregate body budget"
            )
        if len(self.receipts) >= MAX_REQUESTS:
            raise ValueError("Range request-count budget exhausted")
        end = start + count - 1
        receipt = {"purpose": purpose, "requested_range": [start, end], "body_bytes": 0}
        self.receipts.append(receipt)
        request = Request(
            self.url,
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
            method="GET",
        )
        try:
            response = self.opener.open(request, timeout=self.timeout)
        except HTTPError as exc:
            receipt["status"] = exc.code
            exc.close()
            raise RuntimeError(f"SVS endpoint returned HTTP {exc.code}") from exc
        with response:
            identity = (
                response.headers.get("ETag"),
                response.headers.get("Last-Modified"),
            )
            receipt.update(
                status=response.status,
                content_range=response.headers.get("Content-Range"),
                content_length=response.headers.get("Content-Length"),
                encoding=response.headers.get("Content-Encoding"),
                etag=identity[0],
                last_modified=identity[1],
            )
            if (
                response.status != 206
                or response.geturl() != self.url
                or receipt["content_range"] != f"bytes {start}-{end}/{self.size}"
                or receipt["content_length"] not in (None, str(count))
                or receipt["encoding"] not in (None, "identity")
                or (self.validators is not None and identity != self.validators)
            ):
                raise ValueError(
                    "Response does not match the reviewed SVS byte range and identity"
                )
            self.validators = identity
            body = response.read(count + 1)
            self.remaining -= len(body)
            receipt["body_bytes"] = len(body)
            if len(body) != count:
                raise ValueError("SVS range body is truncated or oversized")
            receipt["sha256"] = sha256(body)
            return body

    def read(self, size=-1):
        if size < 0:
            raise ValueError("Unbounded TIFF reads are disabled")
        end = min(self.position + size, self.size)
        if end - self.position > MAX_TOTAL_BYTES:
            raise ValueError("Oversized TIFF read request")
        chunks = []
        while self.position < end:
            start = self.position // STRUCTURE_BLOCK * STRUCTURE_BLOCK
            if start not in self.blocks:
                if self.structure_frozen:
                    raise ValueError("TIFF requested an unreviewed structure block")
                self.blocks[start] = self.fetch(
                    start,
                    min(STRUCTURE_BLOCK, self.size - start),
                    "TIFF structure block",
                )
            block = self.blocks[start]
            chunk = block[self.position - start : end - start]
            chunks.append(chunk)
            self.position += len(chunk)
        return b"".join(chunks)

    def readinto(self, target):
        view = memoryview(target).cast("B")
        body = self.read(len(view))
        view[: len(body)] = body
        return len(body)


def native_geometry(page, expected_xy, expected_mpp):
    width, height = int(page.imagewidth), int(page.imagelength)
    if (
        (width, height) != expected_xy
        or not page.is_tiled
        or not page.description.startswith("Aperio")
        or page.samplesperpixel != 3
        or int(page.planarconfig) != 1
        or int(page.compression) not in (7, 33003, 33005)
    ):
        raise ValueError(
            "First TIFF directory is not the expected native tiled Aperio RGB image"
        )
    if "Orientation" in page.tags and int(page.tags["Orientation"].value) != 1:
        raise ValueError("Unexpected native TIFF orientation")
    mpp = re.search(r"\|MPP\s*=\s*([0-9.]+)(?=\s*\||\s*$)", page.description)
    if mpp is None or abs(float(mpp[1]) - expected_mpp) > 0.00005:
        raise ValueError("Native TIFF calibration disagrees with PathDB pixel spacing")
    tile_width, tile_height = int(page.tilewidth), int(page.tilelength)
    if not (1 <= tile_width <= 1024 and 1 <= tile_height <= 1024):
        raise ValueError("Unexpected native tile dimensions")
    return {
        "native_image_size": [width, height],
        "native_mpp_xy": [expected_mpp, expected_mpp],
        "tiff_aperio_mpp": float(mpp[1]),
        "native_tile_size": [tile_width, tile_height],
        "compression": int(page.compression),
    }


def native_segment(page, info, tile_index):
    width, height = info["native_image_size"]
    tile_width, tile_height = info["native_tile_size"]
    row, col = divmod(tile_index, math.ceil(width / tile_width))
    x, y = col * tile_width, row * tile_height
    if not (0 <= x < x + tile_width <= width and 0 <= y < y + tile_height <= height):
        raise ValueError("Indexed native tile extends outside the slide")
    offset, count = (
        int(page.dataoffsets[tile_index]),
        int(page.databytecounts[tile_index]),
    )
    return {
        "tile_index": tile_index,
        "tile_origin_xy": [x, y],
        "tile_offset": offset,
        "tile_source_bytes": count,
    }


def decode_segment(page, info, spec, encoded):
    tile_width, tile_height = info["native_tile_size"]
    x, y = spec["tile_origin_xy"]
    expected_shape = (1, tile_height, tile_width, 3)
    decoded, origin, shape = page.decode(
        encoded, spec["tile_index"], jpegtables=page.jpegtables
    )
    if (
        len(encoded) != spec["tile_source_bytes"]
        or decoded is None
        or decoded.dtype != np.uint8
        or decoded.shape != expected_shape
        or tuple(origin) != (0, 0, y, x, 0)
        or tuple(shape) != expected_shape
    ):
        raise ValueError("Decoded tile does not match the exact native TIFF geometry")
    return decoded[0], spec | {
        "tile_source_sha256": sha256(encoded),
        "decoded_rgb_sha256": sha256(decoded.tobytes()),
    }


def native_tile(source, expected_xy, expected_mpp):
    with tifffile.TiffFile(source, name="102840.svs") as slide:
        page = slide.pages[0]
        info = native_geometry(page, expected_xy, expected_mpp)
        width, height = info["native_image_size"]
        tile_width, tile_height = info["native_tile_size"]
        col, row = width // 2 // tile_width, height // 2 // tile_height
        index = row * math.ceil(width / tile_width) + col
        spec = native_segment(page, info, index)
        encoded = source.fetch(
            spec["tile_offset"],
            spec["tile_source_bytes"],
            "one full-resolution center tile",
        )
        pixels, receipt = decode_segment(page, info, spec, encoded)
    return Image.fromarray(pixels), info | receipt | {"resampling": "none"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-bytes", required=True, type=int)
    parser.add_argument("--timeout", type=float, default=8)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    source = RangeFile(SVS_URL, SVS_BYTES, args.max_bytes, args.timeout)
    receipt = {
        "url": SVS_URL,
        "expected_source_bytes": SVS_BYTES,
        "body_byte_budget": args.max_bytes,
        "tifffile": version("tifffile"),
        "imagecodecs": version("imagecodecs"),
        "ranges": source.receipts,
    }
    try:
        image, details = native_tile(source, NATIVE_XY, PATHDB_MPP)
        png = args.output / "tile.png"
        image.save(png)
        receipt.update(
            details, status="native_tile_decoded", png_sha256=sha256(png.read_bytes())
        )
    except Exception as error:
        receipt.update(
            status="incomplete", error=type(error).__name__, detail=str(error)
        )
        raise
    finally:
        receipt["response_body_bytes"] = args.max_bytes - source.remaining
        text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        (args.output / "receipt.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
