"""Read and stitch one explicitly authorized, checksum-pinned E290 range scope."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

import numpy as np
from PIL import Image


ARCHIVE = "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/176/S-BIAD1176/Files/"
INITIAL_SCOPE = "phase1_coarse_core"
FINER_SCOPE = "phase2_finer_whole_slide_alternative"
E290_PLAN_SHA256 = "82644eb75928f1af70a644b27ae209f46e6729823310948a3563b579ed32ddce"
COARSE_SCOPES = {
    "r5": (INITIAL_SCOPE, {"coarse_r5", "coarse_dapi_r5"}),
    "r4": (FINER_SCOPE, {"fine_coarse_r4", "fine_coarse_dapi_r4"}),
}


class RefuseRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError(f"Redirect from pinned source rejected: HTTP {code}")


class PooledResponse:
    def __init__(self, response):
        self.response = response
        self.status = response.status_code
        self.headers = response.headers

    def geturl(self):
        return self.response.url

    def read(self, length):
        return self.response.raw.read(length, decode_content=False)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.response.close()


class PooledOpener:
    def __init__(self, session):
        self.session = session

    def open(self, request, timeout):
        return PooledResponse(
            self.session.get(
                request.full_url,
                headers=dict(request.header_items()),
                stream=True,
                allow_redirects=False,
                timeout=timeout,
            )
        )


@contextmanager
def range_opener(pooled):
    if not pooled:
        yield build_opener(RefuseRedirect)
        return
    import requests

    with requests.Session() as session:
        session.mount(
            "https://",
            requests.adapters.HTTPAdapter(
                max_retries=0, pool_connections=1, pool_maxsize=1
            ),
        )
        yield PooledOpener(session)


def read_range(opener, source, start, length):
    end = start + length - 1
    entity = source["entity_headers"]
    request = Request(
        source["url"],
        headers={
            "Range": f"bytes={start}-{end}",
            "If-Range": entity["ETag"],
            "Accept-Encoding": "identity",
        },
    )
    with opener.open(request, timeout=30) as response:
        if (
            response.status != 206
            or response.geturl() != source["url"]
            or response.headers.get("Content-Range")
            != f"bytes {start}-{end}/{source['size']}"
            or response.headers.get("Content-Length") != str(length)
            or response.headers.get("Content-Encoding") not in (None, "identity")
            or any(response.headers.get(key) != value for key, value in entity.items())
        ):
            raise ValueError(
                "Response did not match the authorized range and pinned source"
            )
        data = response.read(length + 1)
    if len(data) != length:
        raise ValueError("Read length did not match the authorized range")
    return data


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


class RangeCache:
    """Keep each exact validated receipt and body in one exclusive atomic entry."""

    def __init__(self, path, plan_sha, scope, sources, blocks):
        self.path = path
        self.identity = {"plan_sha256": plan_sha, "scope": scope}
        self.expected = {}
        self.pins = {}
        self.bodies = {}
        self.attempted_count = self.attempted_bytes = 0
        self.accepted_count = self.accepted_bytes = 0
        self.inventory_validated = False
        self.checkpoint_matches = None
        for block in blocks:
            source = sources[block["source"]]
            source_pin = {
                field: source[field] for field in ("url", "size", "entity_headers")
            }
            for tile in block["payloads"]:
                key = self.key(block, tile)
                self.expected[key] = {
                    **self.identity,
                    "source": source_pin,
                    "selector": block["selector"],
                    "tile": tile,
                }

    @staticmethod
    def key(block, tile):
        return f"{block['selector']}-{tile['index']}.tile"

    def __enter__(self):
        self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(self.fd)
            if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
                raise ValueError(
                    "Cache directory must be owned by this user with mode 0700"
                )
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name in sorted(os.listdir(self.fd)):
                if re.fullmatch(r"\.pending-[0-9a-f]{32}", name):
                    os.unlink(name, dir_fd=self.fd)
                    continue
                if name not in self.expected:
                    raise ValueError("Unexpected entry in the range cache")
                self.load(name)
            self.inventory_validated = True
        except BaseException:
            os.close(self.fd)
            raise
        return self

    def __exit__(self, *_):
        os.close(self.fd)

    def load(self, name):
        with os.fdopen(
            os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd),
            "rb",
        ) as file:
            info = os.fstat(file.fileno())
            expected = self.expected[name]
            length = expected["tile"]["length"]
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o600
                or info.st_size > length + 4096
            ):
                raise ValueError("Cache entry must be an owner-only regular file")
            line = file.readline(4096)
            if not line.endswith(b"\n"):
                raise ValueError("Missing or oversized cache receipt")
            body = file.read(length + 1)
            pin = sha256(body).hexdigest()
            if (
                len(body) != length
                or line != canonical_json({**expected, "sha256": pin}) + b"\n"
            ):
                raise ValueError(
                    "Cache receipt or tile digest does not match the pinned scope"
                )
            self.pins[name] = pin
            self.bodies[name] = body

    def summary(self):
        count = len(self.pins)
        size = sum(map(len, self.bodies.values()))
        return {
            "attempted_uncached_ranges": self.attempted_count,
            "accepted_uncached_ranges": self.accepted_count,
            "accepted_uncached_bytes": self.accepted_bytes,
            "cached_ranges": count,
            "cached_bytes": size,
            "remaining_ranges": len(self.expected) - count,
            "remaining_bytes": sum(
                item["tile"]["length"] for item in self.expected.values()
            )
            - size,
            "cache_inventory_validated": self.inventory_validated,
            "prior_checkpoint_matches": self.checkpoint_matches,
            "cache_checkpoint_sha256": (
                sha256(
                    canonical_json({**self.identity, "entries": self.pins})
                ).hexdigest()
                if self.inventory_validated and self.checkpoint_matches is not False
                else None
            ),
        }

    def authorize(self, count, size, checkpoint):
        current = self.summary()
        if self.pins or checkpoint is not None:
            self.checkpoint_matches = checkpoint == current["cache_checkpoint_sha256"]
            if not self.checkpoint_matches:
                raise ValueError("Cache checkpoint mismatch")
        if (count, size) != (current["remaining_ranges"], current["remaining_bytes"]):
            raise ValueError(
                "Explicit uncached caps do not match the missing range plan"
            )
        self.count_cap, self.byte_cap = count, size

    def get(self, opener, source, block, tile):
        name = self.key(block, tile)
        if name in self.bodies:
            return decode_tile(self.bodies[name], block), self.pins[name]
        length = tile["length"]
        if (
            self.attempted_count >= self.count_cap
            or self.attempted_bytes + length > self.byte_cap
        ):
            raise ValueError("Uncached transfer budget exhausted")
        self.attempted_count += 1
        self.attempted_bytes += length
        body = read_range(opener, source, tile["start"], length)
        self.accepted_count += 1
        self.accepted_bytes += length
        decoded = decode_tile(body, block)
        pin = sha256(body).hexdigest()
        temporary = ".pending-" + uuid4().hex
        with os.fdopen(
            os.open(
                temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=self.fd
            ),
            "wb",
        ) as file:
            try:
                file.write(
                    canonical_json({**self.expected[name], "sha256": pin}) + b"\n"
                )
                file.write(body)
                file.flush()
                os.fsync(file.fileno())
                os.link(temporary, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
                self.pins[name] = pin
                self.bodies[name] = body
                os.fsync(self.fd)
            finally:
                os.unlink(temporary, dir_fd=self.fd)
        return decoded, pin


def decode_tile(data, block, tables=None):
    width, height = block["tile_xy"]
    if block["compression"] == 7:
        if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
            raise ValueError("Tile lacks JPEG stream markers")
        if tables is not None:
            if not tables.startswith(b"\xff\xd8") or not tables.endswith(b"\xff\xd9"):
                raise ValueError("Invalid shared JPEG table stream")
            data = tables[:-2] + data[2:]
        with Image.open(BytesIO(data), formats=["JPEG"]) as image:
            if image.size != (width, height) or image.mode != "RGB":
                raise ValueError("JPEG tile dimensions or color do not match the IFD")
            return np.array(image)
    if block["compression"] == 5:
        import imagecodecs

        decoded = imagecodecs.lzw_decode(data, out=height * width)
        if len(decoded) != height * width:
            raise ValueError("LZW tile length does not match the IFD")
        return np.frombuffer(decoded, dtype=np.uint8).reshape(height, width)
    raise ValueError("Only JPEG and LZW are supported by this reader")


def validated_blocks(plan, authorized_count, authorized_bytes, level="r5"):
    if plan["schema"] != 1 or plan["experiment"] != "E290":
        raise ValueError("Expected the E290 range-plan schema")
    if level not in COARSE_SCOPES:
        raise ValueError("Expected overview level r5 or r4")
    scope_name, expected_selectors = COARSE_SCOPES[level]
    scope = plan["scopes"][scope_name]
    if (authorized_count, authorized_bytes) != (
        scope["request_count"],
        scope["accepted_body_bytes"],
    ):
        raise ValueError("Explicit authorization caps do not match the locked scope")
    total_count = total_bytes = 0
    intervals = {}
    selectors = set()
    for block in scope["blocks"]:
        source = plan["source"][block["source"]]
        if (
            not source["url"].startswith(ARCHIVE)
            or not source["entity_headers"]["ETag"].startswith('"')
            or block["selector"] in selectors
        ):
            raise ValueError(
                "Expected a unique selector and strong entity-pinned archive source"
            )
        selectors.add(block["selector"])
        if block["jpeg_tables"] is not None:
            raise ValueError(
                "The initial scope requires no separately transferred JPEGTables"
            )
        expected_encoding = {7: (6, 3, [8, 8, 8]), 5: (1, 1, 8)}.get(
            block["compression"]
        )
        if (
            expected_encoding != (block["photometric"], block["samples"], block["bits"])
            or block["planar"] != 1
            or block["predictor"] != 1
        ):
            raise ValueError("Unrecognized tile encoding")
        width, height = block["raster_xy"]
        tile_w, tile_h = block["tile_xy"]
        if min(width, height, tile_w, tile_h) <= 0 or width * height > 12_000_000:
            raise ValueError(
                "Initial raster exceeds the reader's coarse sampling scope"
            )
        if block["level_crop_xyxy"] != [0, 0, width, height]:
            raise ValueError("This reader expects a complete coarse raster")
        cols, rows = (width + tile_w - 1) // tile_w, (height + tile_h - 1) // tile_h
        layout = set()
        for tile in block["payloads"]:
            x, y = tile["x"], tile["y"]
            start, length = tile["start"], tile["length"]
            if (
                (x, y) in layout
                or not (0 <= x < cols and 0 <= y < rows)
                or tile["index"] != y * cols + x
                or not (
                    0 < length <= 2_000_000 and 16 <= start <= source["size"] - length
                )
                or tile["end_inclusive"] != start + length - 1
            ):
                raise ValueError("Range or tile layout does not match the scope")
            intervals.setdefault(source["url"], []).append((start, start + length))
            total_count += 1
            total_bytes += length
            layout.add((x, y))
        if len(layout) != cols * rows or len(layout) != block["range_count"]:
            raise ValueError("Incomplete tile coverage")
        if (
            sum(tile["length"] for tile in block["payloads"])
            != block["estimated_body_bytes"]
        ):
            raise ValueError("Tile lengths do not match the block budget")
    for ranges in intervals.values():
        ranges.sort()
        if any(left[1] > right[0] for left, right in pairwise(ranges)):
            raise ValueError("Overlapping source ranges")
    if selectors != expected_selectors:
        raise ValueError("Expected only the diagnostic H&E and DAPI overviews")
    if (total_count, total_bytes) != (authorized_count, authorized_bytes):
        raise ValueError(
            "Input range list exceeds or differs from the authorized scope"
        )
    return scope["blocks"]


def stitch_block(opener, source, block, cache=None):
    width, height = block["raster_xy"]
    tile_w, tile_h = block["tile_xy"]
    image = np.empty(
        (height, width, 3) if block["samples"] == 3 else (height, width), dtype=np.uint8
    )
    receipts = []
    for tile in block["payloads"]:
        if cache is None:
            data = read_range(opener, source, tile["start"], tile["length"])
            pin = sha256(data).hexdigest()
            decoded = decode_tile(data, block)
        else:
            decoded, pin = cache.get(opener, source, block, tile)
        x, y = tile["x"] * tile_w, tile["y"] * tile_h
        w, h = min(tile_w, width - x), min(tile_h, height - y)
        image[y : y + h, x : x + w] = decoded[:h, :w]
        receipts.append({"index": tile["index"], "sha256": pin})
    return image, receipts


def publish_overviews(args, plan, blocks, cache=None):
    receipt = {
        "plan_sha256": args.plan_sha256,
        "count": args.authorized_count,
        "accepted_bytes": args.authorized_bytes,
        "outputs": {},
    }
    if args.level == "r4":
        receipt["scope"] = FINER_SCOPE
    with (
        range_opener(args.pooled_connection) as opener,
        tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".e290-") as work,
    ):
        result = Path(work) / "completed"
        result.mkdir(mode=0o700)
        for block in blocks:
            selected = block["selector"]
            image, tile_pins = stitch_block(
                opener, plan["source"][block["source"]], block, cache
            )
            out = result / f"{selected}.npy"
            with out.open("xb") as file:
                np.save(file, image, allow_pickle=False)
            receipt["outputs"][selected] = {
                "shape": list(image.shape),
                "file_sha256": sha256(out.read_bytes()).hexdigest(),
                "pixel_sha256": sha256(image.tobytes()).hexdigest(),
                "tiles": tile_pins,
            }
        receipt_bytes = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
        (result / "receipt.json").write_bytes(receipt_bytes)
        result.rename(args.output)
    print(f"Receipt SHA-256 {sha256(receipt_bytes).hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--authorized-count", type=int, required=True)
    parser.add_argument("--authorized-bytes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--level", choices=COARSE_SCOPES, default="r5")
    parser.add_argument(
        "--range-cache", type=Path, help="Pre-created owner-only 0700 directory"
    )
    parser.add_argument("--uncached-count", type=int)
    parser.add_argument("--uncached-bytes", type=int)
    parser.add_argument("--cache-checkpoint-sha256")
    parser.add_argument(
        "--pooled-connection",
        action="store_true",
        help="Reuse a connection for the pinned cached r4 ranges without automatic retries",
    )
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.output.is_symlink()
        or not args.output.parent.is_dir()
    ):
        parser.error("Choose a new output directory under an existing parent")
    if args.level == "r4" and args.plan_sha256 != E290_PLAN_SHA256:
        parser.error("The r4 continuation requires the original E290 plan SHA-256")
    if args.pooled_connection and (args.level != "r4" or args.range_cache is None):
        parser.error("Connection pooling requires the exact cached r4 scope")
    plan_bytes = args.plan.read_bytes()
    if sha256(plan_bytes).hexdigest() != args.plan_sha256:
        parser.error("Plan SHA-256 mismatch")
    plan = json.loads(plan_bytes)
    blocks = validated_blocks(
        plan, args.authorized_count, args.authorized_bytes, args.level
    )
    if args.range_cache is None:
        if any(
            value is not None
            for value in (
                args.uncached_count,
                args.uncached_bytes,
                args.cache_checkpoint_sha256,
            )
        ):
            parser.error("Uncached caps and checkpoints require --range-cache")
        publish_overviews(args, plan, blocks)
        return
    if args.uncached_count is None or args.uncached_bytes is None:
        parser.error("Cache mode requires both exact uncached caps")
    scope, _ = COARSE_SCOPES[args.level]
    cache = RangeCache(
        args.range_cache, args.plan_sha256, scope, plan["source"], blocks
    )
    try:
        with cache:
            cache.authorize(
                args.uncached_count, args.uncached_bytes, args.cache_checkpoint_sha256
            )
            publish_overviews(args, plan, blocks, cache)
    except (Exception, KeyboardInterrupt) as exc:
        print(json.dumps(cache.summary(), sort_keys=True), flush=True)
        parser.exit(1, f"Bounded cache run stopped ({type(exc).__name__}).\n")
    print(json.dumps(cache.summary(), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
