"""Stage the single E427 checkpoint only after separate transfer authorization."""

import argparse
import hashlib
import http.client
import json
import os
import re
import stat
from pathlib import Path
from urllib.parse import urlsplit

from scripts.ml.audit_e427_distilled_beetle_cpu import NAME, WEIGHT_BYTES, WEIGHT_SHA


ORIGIN = "huggingface.co"
REPO = "TIACentre/Virchow2_Distilled_Segmentation_Models"
REV = "3aef38df77a0d8d0c062f40127eff19ea8be25b3"
CDN = "cas-bridge.xethub.hf.co"
XET = "33afa82a887b7a76c4ac1d1326c3b629507a98b101f4a82703424ca1f124b4ff"
RESOLVER = f"/{REPO}/resolve/{REV}/{NAME}"
CHUNK = 4 * (1024**2)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def header(response, name):
    values = [
        value.strip() for key, value in response.getheaders() if key.lower() == name
    ]
    require(len(values) <= 1, "Publisher repeated a protected HTTP header")
    return values[0] if values else None


def redirect_gate(response):
    require(response.status in (302, 307), "Resolver returned an unexpected status")
    require(
        header(response, "x-repo-commit") == REV
        and header(response, "x-linked-size") == str(WEIGHT_BYTES)
        and header(response, "x-linked-etag") in (WEIGHT_SHA, f'"{WEIGHT_SHA}"'),
        "Resolver did not bind the exact linked commit, size and digest",
    )
    target = urlsplit(header(response, "location") or "")
    require(
        target.scheme == "https"
        and target.netloc == CDN
        and target.username is None
        and target.password is None
        and not target.fragment
        and bool(target.query)
        and re.fullmatch(rf"/xet-bridge-us/[0-9a-f]{{24}}/{XET}", target.path),
        "Resolver redirect is outside the pinned publisher-controlled Xet object",
    )
    optional_xet = header(response, "x-xet-hash")
    require(
        optional_xet in (None, XET), "Resolver returned a different Xet object digest"
    )
    return f"{target.path}?{target.query}"


def body_gate(response):
    mime = header(response, "content-type")
    require(
        response.status == 200
        and header(response, "content-length") == str(WEIGHT_BYTES)
        and header(response, "content-encoding") in (None, "identity")
        and header(response, "transfer-encoding") is None
        and header(response, "content-range") is None
        and header(response, "location") is None
        and mime
        and mime.split(";", 1)[0].lower() == "application/octet-stream",
        "Xet did not return the exact complete identity-length object",
    )


def stream_exact(response, stream, size, wanted):
    remaining = size
    sha = hashlib.sha256()
    while remaining:
        block = response.read(min(CHUNK, remaining))
        require(
            block and len(block) <= remaining,
            "Checkpoint response terminated before the exact bound",
        )
        stream.write(block)
        sha.update(block)
        remaining -= len(block)
    require(
        sha.hexdigest() == wanted,
        "Staged object failed the published whole-file digest",
    )


def request(connection, route):
    connection.request(
        "GET",
        route,
        headers={
            "Accept": "application/octet-stream",
            "Accept-Encoding": "identity",
            "Connection": "close",
        },
    )
    return connection.getresponse()


def stage(root):
    info = root.stat(follow_symlinks=False)
    require(
        stat.S_ISDIR(info.st_mode)
        and info.st_uid == os.getuid()
        and info.st_mode & 0o777 == 0o700,
        "Expected an owner-only transfer directory",
    )
    final = root / NAME
    partial = root / f"{NAME}.partial"
    require(
        not final.exists() and not partial.exists(),
        "A checkpoint or partial transfer already exists",
    )
    with (root / "transfer-attempted.lock").open("x"):
        pass
    origin = http.client.HTTPSConnection(ORIGIN, timeout=30)
    try:
        path = redirect_gate(request(origin, RESOLVER))
    finally:
        origin.close()

    cdn = http.client.HTTPSConnection(CDN, timeout=30)
    try:
        response = request(cdn, path)
        body_gate(response)
        with partial.open("xb") as stream:
            stream_exact(response, stream, WEIGHT_BYTES, WEIGHT_SHA)
            stream.flush()
            os.fsync(stream.fileno())
        partial.rename(final)
    finally:
        cdn.close()
        if partial.exists():
            partial.unlink()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner-private-stage", type=Path, required=True)
    args = parser.parse_args()
    try:
        stage(args.owner_private_stage)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    except (OSError, http.client.HTTPException):
        parser.exit(1, "Bounded checkpoint staging stopped before verification\n")
    print(
        json.dumps(
            {
                "experiment": "E427",
                "status": "exact_checkpoint_staged",
                "verified_body_bytes": WEIGHT_BYTES,
                "sha256": WEIGHT_SHA,
            }
        )
    )


if __name__ == "__main__":
    main()
