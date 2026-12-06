"""Retrieve one 512 by 512 Post-NAT-BRCA crop from native PathDB Deep Zoom tiles."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PIL import Image


HOST = "https://pathdb.cancerimagingarchive.net"
DZI_ROUTE = f"{HOST}/caMicroscope/img/IIP/raw/?DeepZoom="
DZI_NAMESPACE = "{http://schemas.microsoft.com/deepzoom/2008}"
CROP = 512
MAX_METADATA = 64 * 1024
MAX_JPEG = 128 * 1024


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass(frozen=True)
class Payload:
    body: bytes
    media_type: str
    wire_bytes: int


class BoundedGet:
    def __init__(self, total_bytes: int, timeout: float):
        if total_bytes <= 0 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("A positive transfer byte limit and timeout are required")
        self.opener = build_opener(NoRedirect())
        self.remaining = total_bytes
        self.consumed = 0
        self.timeout = timeout

    def __call__(self, url, object_limit):
        cap = min(self.remaining, object_limit)
        if cap <= 0:
            raise ValueError("Native-crop response byte budget exhausted")
        if not url.startswith(f"{HOST}/"):
            raise ValueError("Only the official public PathDB endpoint is allowed")
        request = Request(url, headers={"Accept-Encoding": "identity"}, method="GET")
        try:
            response = self.opener.open(request, timeout=self.timeout)
        except HTTPError as err:
            err.close()
            raise RuntimeError(f"PathDB returned HTTP {err.code} for {url}") from err
        with response:
            if response.status != 200 or response.geturl() != url:
                raise ValueError("Expected a direct HTTP 200 PathDB response")
            advertised = response.headers.get("Content-Length")
            length = int(advertised) if advertised is not None else None
            if length is not None and not 0 < length <= cap:
                raise ValueError(
                    "Content-Length exceeds the remaining native-crop budget"
                )
            body = response.read(cap if length is None else length)
            wire_bytes = len(body)
            self.remaining -= wire_bytes
            self.consumed += wire_bytes
            if (
                not body
                or (length is not None and len(body) != length)
                or (length is None and len(body) >= cap)
            ):
                raise ValueError(
                    "Incomplete PathDB object or undetermined end at the byte cap"
                )
            encoding = response.headers.get("Content-Encoding", "identity").lower()
            if encoding == "gzip" and object_limit == MAX_METADATA:
                with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
                    body = stream.read(object_limit + 1)
                if len(body) > object_limit:
                    raise ValueError("Decoded PathDB response exceeds the metadata cap")
            elif encoding != "identity":
                raise ValueError(f"Unsupported PathDB transmission encoding {encoding}")
            return Payload(body, response.headers.get_content_type(), wire_bytes)


@dataclass(frozen=True)
class Geometry:
    width: int
    height: int
    tile: int
    native_level: int
    mpp_x: float
    mpp_y: float


def node_value(metadata, field):
    properties = metadata[field]
    if len(properties) != 1 or "value" not in properties[0]:
        raise ValueError(f"Missing unique PathDB node property {field}")
    return properties[0]["value"]


def geometry(
    node: int, slide: str, descriptor: bytes, metadata_body: bytes
) -> Geometry:
    if b"<!" in descriptor or len(descriptor) > MAX_METADATA:
        raise ValueError("Expected a bounded DZI XML descriptor without declarations")
    image = ET.fromstring(descriptor)
    if (
        image.tag != f"{DZI_NAMESPACE}Image"
        or [part.tag for part in image] != [f"{DZI_NAMESPACE}Size"]
        or image.attrib.get("Overlap") != "0"
        or image.attrib.get("Format") != "jpg"
        or image.attrib.get("TileSize") != "256"
    ):
        raise ValueError(
            "Expected the collection's observed 256 px zero-overlap JPEG DZI format"
        )
    width, height = (int(image[0].attrib[axis]) for axis in ("Width", "Height"))
    metadata = json.loads(metadata_body)
    if (
        min(width, height) < CROP
        or int(node_value(metadata, "nid")) != node
        or str(node_value(metadata, "imageid")) != slide
        or node_value(metadata, "studyid") != "Post-NAT-BRCA"
        or width != int(node_value(metadata, "imagedvolumewidth"))
        or height != int(node_value(metadata, "imagedvolumeheight"))
    ):
        raise ValueError(
            "PathDB study, slide identity or full-resolution dimensions disagree"
        )
    mpp_x, mpp_y = (
        float(node_value(metadata, f"referencepixelphysicalvalue{axis}"))
        for axis in ("x", "y")
    )
    if any(not math.isfinite(value) or value <= 0 for value in (mpp_x, mpp_y)):
        raise ValueError(
            "Both native pixel spacings must be present in PathDB metadata"
        )
    return Geometry(
        width, height, 256, (max(width, height) - 1).bit_length(), mpp_x, mpp_y
    )


def assemble(node: int, info: Geometry, x: int, y: int, source):
    if (
        type(x) is not int
        or type(y) is not int
        or not (0 <= x <= info.width - CROP and 0 <= y <= info.height - CROP)
    ):
        raise ValueError("The 512 by 512 crop must fit at an integer native origin")
    canvas = Image.new("RGB", (CROP, CROP))
    rows = []
    cover = 0
    for row in range(y // info.tile, (y + CROP - 1) // info.tile + 1):
        for col in range(x // info.tile, (x + CROP - 1) // info.tile + 1):
            tile_x, tile_y = col * info.tile, row * info.tile
            width = min(info.tile, info.width - tile_x)
            height = min(info.tile, info.height - tile_y)
            left, top = max(x, tile_x), max(y, tile_y)
            right, bottom = (
                min(x + CROP, tile_x + width),
                min(y + CROP, tile_y + height),
            )
            url = f"{DZI_ROUTE}pathdb*{node}_files/{info.native_level}/{col}_{row}.jpg"
            reply = source(url, MAX_JPEG)
            if reply.media_type != "image/jpeg":
                raise ValueError("Native tile did not return JPEG media")
            with Image.open(io.BytesIO(reply.body), formats=("JPEG",)) as tile:
                if tile.size != (width, height) or tile.getexif().get(274, 1) != 1:
                    raise ValueError(
                        "Decoded JPEG geometry or orientation differs from the native tile"
                    )
                fragment = tile.convert("RGB").crop(
                    (left - tile_x, top - tile_y, right - tile_x, bottom - tile_y)
                )
            canvas.paste(fragment, (left - x, top - y))
            cover += (right - left) * (bottom - top)
            rows.append(
                {
                    "url": url,
                    "bytes": reply.wire_bytes,
                    "sha256": sha256(reply.body),
                    "native_tile_xy": [tile_x, tile_y],
                    "native_tile_size": [width, height],
                }
            )
    if cover != CROP * CROP:
        raise RuntimeError("Native tiles did not cover the complete crop")
    return canvas, rows


def retrieve(node, slide, x, y, source):
    metadata_url = f"{HOST}/node/{node}?_format=json"
    descriptor_url = f"{DZI_ROUTE}pathdb*{node}.dzi"
    metadata = source(metadata_url, MAX_METADATA)
    descriptor = source(descriptor_url, MAX_METADATA)
    if metadata.media_type not in (
        "application/json",
        "application/hal+json",
    ) or descriptor.media_type not in ("application/xml", "text/xml"):
        raise ValueError("Unexpected public PathDB metadata response media")
    info = geometry(node, slide, descriptor.body, metadata.body)
    image, tiles = assemble(node, info, x, y, source)
    return image, {
        "node": node,
        "slide": slide,
        "native_image_size": [info.width, info.height],
        "native_level": info.native_level,
        "native_tile_size": info.tile,
        "native_origin": [x, y],
        "native_crop_size": [CROP, CROP],
        "native_mpp_xy": [info.mpp_x, info.mpp_y],
        "physical_crop_um_xy": [CROP * info.mpp_x, CROP * info.mpp_y],
        "decoded_rgb_sha256": sha256(image.tobytes()),
        "descriptor": {
            "url": descriptor_url,
            "sha256": sha256(descriptor.body),
            "wire_bytes": descriptor.wire_bytes,
        },
        "metadata": {
            "url": metadata_url,
            "sha256": sha256(metadata.body),
            "wire_bytes": metadata.wire_bytes,
        },
        "tiles": tiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", type=int, required=True)
    parser.add_argument("--slide", required=True)
    parser.add_argument("--x", type=int, required=True)
    parser.add_argument("--y", type=int, required=True)
    parser.add_argument("--max-bytes", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=8)
    parser.add_argument("--passes", choices=(1, 2), type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.node <= 0 or not args.slide.isascii() or not args.slide.isdecimal():
        raise ValueError(
            "A native PathDB numeric node and Post-NAT-BRCA slide identifier are required"
        )
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError(
            "Use a new private scratch output directory under an existing parent"
        )
    source = BoundedGet(args.max_bytes, args.timeout)
    image, receipt = retrieve(args.node, args.slide, args.x, args.y, source)
    if args.passes == 2:
        _, repeat = retrieve(args.node, args.slide, args.x, args.y, source)
        if receipt != repeat:
            raise ValueError("The repeated native source or reconstructed crop changed")
    with TemporaryDirectory(prefix=".postnat-crop-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        path = stage / "crop.png"
        image.save(path)
        published = receipt | {
            "png_sha256": sha256(path.read_bytes()),
            "passes": args.passes,
            "body_byte_budget": args.max_bytes,
            "response_body_wire_bytes": source.consumed,
            "resampling": "none",
        }
        (stage / "receipt.json").write_text(
            json.dumps(published, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.rename(stage, args.output)


if __name__ == "__main__":
    main()
