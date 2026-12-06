"""Acquire the two pinned public BIFOCAL first-field objects after approval."""

import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


ORIGIN = "huggingface.co"
STORAGE_HOSTS = frozenset({"cas-bridge.xethub.hf.co", "us.aws.cdn.hf.co"})
REVISION = "d952cfbf93792fa18508bd047014df5dafd892c6"
PREFIX = f"/datasets/swoosh-underdone-rants-spinal/bifocal/resolve/{REVISION}/"
BODY_LIMIT = 185_987_264


@dataclass(frozen=True)
class Image:
    scanner: str
    size: int
    sha256: str
    xet_key: str

    @property
    def hub_path(self):
        return f"{PREFIX}{self.scanner}/CMT-HE-01_f1.ome.tif"


IMAGES = (
    Image(
        "hamamatsu-s60",
        75_745_672,
        "cd656061e98bbc213bd9314b6854dab74bf0bff717b5baf45454480b4b797b12",
        "f6a889bb05c8cef2d2648bf1e47b7411ca2502d31caf7a82610383f68e6ea664",
    ),
    Image(
        "olympus-vs200",
        110_241_592,
        "3f977c29ef4841c87a6483061abb5693678d77be425091d18791375b1fce89a9",
        "26e09a299f4984c87d28bce0c856e4eefcaf0e136f583c735dc6ccb71db0fc68",
    ),
)


class AcquisitionError(Exception):
    pass


def private_file(path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")


def storage_request(image):
    connection = http.client.HTTPSConnection(ORIGIN, timeout=30)
    try:
        connection.request("HEAD", image.hub_path, headers={"Accept-Encoding": "identity"})
        with connection.getresponse() as response:
            if (
                response.status != 302
                or response.getheader("X-Repo-Commit") != REVISION
                or response.getheader("X-Linked-Size") != str(image.size)
                or response.getheader("X-Linked-ETag") != f'"{image.sha256}"'
                or response.getheader("X-Xet-Hash") != image.xet_key
            ):
                raise AcquisitionError("Hub metadata differs from the frozen object")
            target = urlsplit(response.getheader("Location", ""))
    finally:
        connection.close()

    path_pattern = rf"/xet-bridge-us/[0-9a-f]{{24}}/{image.xet_key}"
    if (
        target.scheme != "https"
        or target.netloc not in STORAGE_HOSTS
        or re.fullmatch(path_pattern, target.path) is None
        or not target.query
        or target.fragment
    ):
        raise AcquisitionError("Hub redirected outside the allowed storage object")
    return target.netloc, f"{target.path}?{target.query}"


def acquire(image, destination):
    host, path = storage_request(image)
    connection = http.client.HTTPSConnection(host, timeout=30)
    checksum = hashlib.sha256()
    remaining = image.size
    try:
        connection.request("GET", path, headers={"Accept-Encoding": "identity"})
        with connection.getresponse() as response:
            if (
                response.status != 200
                or response.getheader("Content-Length") != str(image.size)
                or response.getheader("Transfer-Encoding") is not None
                or response.getheader("Content-Encoding") not in (None, "identity")
                or response.getheader("Content-Range") is not None
            ):
                raise AcquisitionError("storage did not return the exact complete object")
            with private_file(destination) as stream:
                while remaining:
                    chunk = response.read(min(1024 * 1024, remaining))
                    if not chunk or len(chunk) > remaining:
                        raise AcquisitionError("storage body length differs from the frozen size")
                    remaining -= len(chunk)
                    checksum.update(chunk)
                    stream.write(chunk)
    finally:
        connection.close()
    if checksum.hexdigest() != image.sha256:
        raise AcquisitionError("storage body differs from the frozen SHA-256")


def run(output):
    if sum(image.size for image in IMAGES) != BODY_LIMIT:
        raise AcquisitionError("object sizes do not equal the frozen aggregate cap")
    output.mkdir(mode=0o700, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="staging-", dir=output) as temp:
        stage = Path(temp)
        files = []
        for image in IMAGES:
            name = f"{image.scanner}.ome.tif"
            acquire(image, stage / name)
            files.append(
                {
                    "filename": name,
                    "url": f"https://{ORIGIN}{image.hub_path}",
                    "bytes": image.size,
                    "sha256": image.sha256,
                }
            )
        receipt = {"revision": REVISION, "payload_bytes": BODY_LIMIT, "files": files}
        with private_file(stage / "manifest.json") as stream:
            stream.write((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
        for name in [file["filename"] for file in files] + ["manifest.json"]:
            (stage / name).rename(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new private directory")
    args = parser.parse_args()
    try:
        run(args.output)
    except AcquisitionError as exc:
        sys.exit(f"Acquisition stopped: {exc}")
    except (OSError, ValueError, http.client.HTTPException) as exc:
        sys.exit(f"Acquisition stopped: {type(exc).__name__}")
    print("Verified both BIFOCAL objects; receipt saved as manifest.json")


if __name__ == "__main__":
    main()
