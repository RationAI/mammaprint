"""Reconstruct the original E180 membership arms from a compact private packet."""

import gzip
import io
import os
from functools import partial
from hashlib import sha256
from itertools import pairwise

import numpy as np

from scripts.ml.e147_cluster_feature_contract import canonical_sha
from scripts.ml.e180_tissue_membership_contract import (
    coordinate_digest,
    memberships,
    native_keys,
)
from scripts.ml.pool_e150_cluster_feature_cache import ensure_private_directory
from scripts.ml.pool_e180_tissue_membership import argument_parser, run


MAGIC = b"E184v001"
TRANSPORT_NAME = "membership-transport.gz"
HASH_WIDTH = 32
ROW_BYTES = 2 * np.dtype("<u2").itemsize + 2 * HASH_WIDTH


def pack(packet, data, original_manifest_sha):
    counts, retained = packet["original_counts"], packet["retained_counts"]
    if np.any((counts <= 0) | (counts > 65535) | (retained <= 0) | (retained > counts)):
        raise ValueError("Counts exceed the compact count format")
    bounds = packet["offsets"]
    packed = packet["packed"]
    coordinates = b"".join(
        bytes.fromhex(value.decode("ascii")) for value in packet["coordinate_sha256"]
    )
    combined = b"".join(
        sha256(packed[:, lo:hi].tobytes()).digest() for lo, hi in pairwise(bounds)
    )
    header = (
        MAGIC
        + bytes.fromhex(original_manifest_sha)
        + bytes.fromhex(canonical_sha(data.slide_ids.tolist()))
    )
    body = (
        np.column_stack((counts, retained)).astype("<u2").tobytes()
        + coordinates
        + combined
    )
    return gzip.compress(header + body + packed[0].tobytes(), mtime=0)


def unpack(blob, data, original_manifest_sha, transport_sha):
    if sha256(blob).hexdigest() != transport_sha:
        raise ValueError("E184 compressed membership checksum differs")
    n = len(data.counts)
    offsets = np.concatenate(([0], np.cumsum((data.counts + 7) // 8, dtype=np.int64)))
    expected = len(MAGIC) + 2 * HASH_WIDTH + ROW_BYTES * n + offsets[-1]
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as stream:
        raw = stream.read(int(expected) + 1)
    expected_header = (
        MAGIC
        + bytes.fromhex(original_manifest_sha)
        + bytes.fromhex(canonical_sha(data.slide_ids.tolist()))
    )
    if len(raw) != expected or not raw.startswith(expected_header):
        raise ValueError("E184 original membership, order or declared length differs")
    start = len(expected_header)
    counts = (
        np.frombuffer(raw, dtype="<u2", count=2 * n, offset=start)
        .reshape(n, 2)
        .astype(np.int64)
    )
    original, retained = counts.T
    if not np.array_equal(original, data.counts) or np.any(
        (retained <= 0) | (retained > original)
    ):
        raise ValueError("E184 original or retained membership count differs")
    start += 4 * n
    digest = np.frombuffer(
        raw, dtype=np.uint8, count=2 * HASH_WIDTH * n, offset=start
    ).reshape(2, n, HASH_WIDTH)
    start += 2 * HASH_WIDTH * n
    return {
        "original_counts": original,
        "retained_counts": retained,
        "coordinate_sha256": np.array(
            [x.tobytes().hex() for x in digest[0]], dtype="S64"
        ),
        "all_memberships_sha256": digest[1],
        "packed": np.frombuffer(raw, dtype=np.uint8, offset=start).reshape(1, -1),
        "offsets": offsets,
        "transport_sha256": transport_sha,
    }


def load_transport(root, original_manifest_sha, data, *, transport_sha):
    ensure_private_directory(root)
    file = root / TRANSPORT_NAME
    if file.is_symlink() or not file.is_file() or file.stat().st_mode & 0o077:
        raise ValueError("E184 needs an owner-only encoded payload")
    if not 0 < file.stat().st_size <= 800_000:
        raise ValueError("E184 protected input exceeds its reviewed bound")
    return unpack(file.read_bytes(), data, original_manifest_sha, transport_sha)


def reconstruct(keys, strict, ordinal, *, packet):
    size = int(packet["original_counts"][ordinal])
    coordinate = packet["coordinate_sha256"][ordinal].decode("ascii")
    if len(keys) != size or coordinate_digest(keys) != coordinate:
        raise ValueError(
            "E184 native coordinate SHA does not match the original packet"
        )
    bits = np.unpackbits(strict[0], bitorder="little")
    if bits[size:].any():
        raise ValueError("E184 strict membership padding differs")
    packed, kept, _ = memberships(keys, ~bits[:size].astype(bool), ordinal)
    if (
        kept != packet["retained_counts"][ordinal]
        or not np.array_equal(packed[0], strict[0])
        or sha256(packed.tobytes()).digest()
        != packet["all_memberships_sha256"][ordinal].tobytes()
    ):
        raise ValueError("E184 four memberships differ from the sealed original E180")
    return packed


def regenerate(bag, strict, ordinal, *, packet):
    return reconstruct(native_keys(bag.xy[bag.order]), strict, ordinal, packet=packet)


def main():
    os.umask(0o077)
    parser = argument_parser()
    parser.add_argument("--transport-sha256", required=True)
    args = parser.parse_args()
    run(
        args,
        packet_loader=partial(load_transport, transport_sha=args.transport_sha256),
        regenerate=regenerate,
    )


if __name__ == "__main__":
    main()
