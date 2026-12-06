"""Acquire just the six fixed E161 public TIGER PNG assets."""

import argparse
import json
import os
import re
import shutil
import tempfile
from contextlib import closing
from hashlib import md5, sha256
from http.client import HTTPSConnection
from pathlib import Path
from urllib.parse import unquote, urlsplit


HOST = "tiger-training.s3.us-west-2.amazonaws.com"
LOCK_SHA = "cc9032d94ad5d151ead47927350d5f5a916335b59af39397e4701779cff5bd13"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def load_pinned(path: Path, expected_sha: str) -> dict:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"Checksum mismatch: {path.name}")
    return json.loads(data)


def pinned_assets(lock, scope):
    fields = scope["selected"]
    aliases = lock["field_aliases"]
    if len(fields) != len(aliases) or len({field["alias"] for field in fields}) != len(
        aliases
    ):
        raise ValueError("Unexpected selected donor coverage")
    total = lock["source_image_and_mask_fixed_total_bytes"]
    if total != scope["later_exact_image_plus_mask_byte_cap"]:
        raise ValueError("Unexpected transfer cap")
    assets = []
    for alias, field, pair_bytes in zip(
        aliases, fields, lock["source_pair_bytes_in_selected_order"], strict=True
    ):
        roi = field["roi"]
        stems = set()
        locked_bytes = 0
        for kind in ("image", "mask"):
            record = roi[kind]
            url = urlsplit(record["url"])
            if (url.scheme, url.netloc, url.query, url.fragment) != (
                "https",
                HOST,
                "",
                "",
            ):
                raise ValueError(f"Unexpected URL origin for {alias}/{kind}")
            path = unquote(url.path)
            parent = f"/wsirois/roi-level-annotations/tissue-cells/{kind}s/"
            stem = path.removeprefix(parent)
            match = re.fullmatch(
                r"[a-zA-Z0-9_]+_\[(\d+), (\d+), (\d+), (\d+)\]\.png", stem
            )
            if (
                not match
                or [int(value) for value in match.groups()]
                != roi["roi_xyxy_on_released_grid"]
            ):
                raise ValueError(
                    f"Unexpected source pathname or rectangle for {alias}/{kind}"
                )
            size = record["expected_bytes"]
            etag = str(record["s3_listed_etag"]).strip('"')
            if (
                type(size) is not int
                or size < len(PNG_MAGIC)
                or not re.fullmatch(r"[a-f0-9]{32}", etag)
            ):
                raise ValueError(f"Invalid source length/ETag for {alias}/{kind}")
            stems.add(stem)
            locked_bytes += size
            assets.append((alias, kind, url.path, size, etag))
        if len(stems) != 1 or locked_bytes != pair_bytes:
            raise ValueError(f"Image/mask pair mismatch for {alias}")
    if (
        sum(asset[3] for asset in assets) != total
        or len({asset[2] for asset in assets}) != 6
    ):
        raise ValueError("Unexpected asset identity or total byte count")
    return assets, total


def read_asset(target, size, etag, remaining):
    if not 0 < size <= remaining:
        raise ValueError("Outside locked cumulative transfer limit")
    data = bytearray()
    with closing(HTTPSConnection(HOST, timeout=18)) as connection:
        connection.request(
            "GET",
            target,
            headers={"Accept-Encoding": "identity", "If-Match": f'"{etag}"'},
        )
        response = connection.getresponse()
        if (
            response.status != 200
            or response.getheader("Location")
            or response.getheader("Transfer-Encoding")
        ):
            raise ValueError(
                f"Unexpected HTTP response ({response.status}) before body read"
            )
        if (
            response.getheader("Content-Length") != str(size)
            or response.getheader("ETag", "") != f'"{etag}"'
        ):
            raise ValueError("Exact source length or ETag changed before body read")
        if response.getheader("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("Unexpected content encoding before body read")
        if response.getheader("Content-Type", "").split(";")[0] not in {
            "image/png",
            "application/octet-stream",
            "binary/octet-stream",
        }:
            raise ValueError("Unexpected content type before body read")
        while len(data) < size:
            batch = response.read(min(size - len(data), 65536))
            if not batch:
                raise ValueError(f"Exact PNG body truncated at {len(data)} bytes")
            data.extend(batch)
    if (
        not data.startswith(PNG_MAGIC)
        or md5(data, usedforsecurity=False).hexdigest() != etag
    ):
        raise ValueError("PNG magic or raw S3 checksum disagrees")
    return data


def acquire(lock_path, scope_path, output):
    lock = load_pinned(lock_path, LOCK_SHA)
    scope_sha = lock["e160_selected_scope_sha256"]
    if scope_path.stat().st_mode & 0o077:
        raise ValueError("Selected-source scope must be owner-only")
    assets, total = pinned_assets(lock, load_pinned(scope_path, scope_sha))
    if output.exists() or output.parent.stat().st_mode & 0o077:
        raise ValueError("Output must be absent in an existing owner-only directory")
    os.umask(0o077)
    temporary = Path(tempfile.mkdtemp(prefix=".acquisition-", dir=output.parent))
    completed = []
    remaining = total
    try:
        for alias, kind, path, size, etag in assets:
            print(f"GET {alias}/{kind}, at most {size} bytes.", flush=True)
            data = read_asset(path, size, etag, remaining)
            remaining -= len(data)
            (temporary / alias).mkdir(exist_ok=True)
            (temporary / alias / f"{kind}.png").write_bytes(data)
            completed.append(
                {
                    "alias": alias,
                    "kind": kind,
                    "bytes": len(data),
                    "etag": etag,
                    "sha256": sha256(data).hexdigest(),
                }
            )
            print(f"Verified {alias}/{kind}.", flush=True)
        if remaining:
            raise RuntimeError("Transfer byte reconciliation failed")
        receipt = {
            "schema_version": 1,
            "lock_sha256": LOCK_SHA,
            "scope_sha256": scope_sha,
            "requests": len(completed),
            "total_bytes": total,
            "assets": completed,
        }
        (temporary / "acquisition.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary)
        print(
            f"Stopped after {len(completed)} fully verified objects and {total - remaining} verified bytes.",
            flush=True,
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("lock", "scope", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    acquire(args.lock, args.scope, args.output)
