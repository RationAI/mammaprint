"""Bind E180 packed ordinal membership to exact native tile-coordinate order."""

from hashlib import sha256

import numpy as np


LOCK_SHA = "5d4e3e44e16b40d63560f0fabb147e47d724c041f34ec2a9918690a521beacc2"
SEEDS = (20261208, 20261209, 20261210)
ARMS = ("original_CM5", "tissue_gt_0_50", *(f"block_sham_{x}" for x in SEEDS))
STRIDE = 112
BLOCK_SIDE = 16


def coordinate_digest(keys):
    if (
        keys.dtype.kind != "u"
        or keys.dtype.itemsize != 8
        or keys.ndim != 1
        or not len(keys)
    ):
        raise ValueError("Expected uint64 native keys")
    if np.any(keys[1:] <= keys[:-1]):
        raise ValueError("Native keys are not in exact unique order")
    return sha256(np.asarray(keys, dtype="<u8").tobytes()).hexdigest()


def native_keys(xy):
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or xy.dtype.kind not in "ui"
        or np.any(xy < 0)
        or np.any(xy > np.iinfo(np.uint32).max)
    ):
        raise ValueError("Original native coordinate bounds changed")
    return (xy[:, 0].astype(np.uint64) << np.uint64(32)) | xy[:, 1].astype(np.uint64)


def block_index(keys):
    x = (keys >> np.uint64(32)).astype(np.int64)
    y = (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)
    xy = np.column_stack((x, y))
    offset = xy - xy.min(axis=0)
    if np.any(offset % STRIDE):
        raise ValueError("Native tile phase differs from original 112px stride")
    blocks = offset // (STRIDE * BLOCK_SIDE)
    return np.unique(blocks, axis=0, return_inverse=True)[1]


def unpack_keepers(packed, count):
    expected = (len(ARMS) - 1, (count + 7) // 8)
    if packed.shape != expected or packed.dtype != np.uint8 or count <= 0:
        raise ValueError("Unexpected packed retained-bit length")
    b = np.unpackbits(packed, axis=1, bitorder="little")
    if b[:, count:].any():
        raise ValueError("Unused retained bits must be zero")
    return b[:, :count].astype(bool)


def memberships(keys, drop, ordinal):
    keep = ~drop
    kept = int(keep.sum())
    if not kept:
        raise ValueError("Prespecified threshold empties an original training bag")
    blocks = block_index(keys)
    keepers = [keep, *[keep.copy() for _ in SEEDS]]
    rngs = [
        np.random.default_rng(np.random.SeedSequence([seed, ordinal])) for seed in SEEDS
    ]
    moved = 0
    for block in np.unique(blocks):
        ix = np.flatnonzero(blocks == block)
        original = keep[ix]
        count = int(original.sum())
        if 0 < count < len(ix):
            moved += 1
            for dest, rng in zip(keepers[1:], rngs, strict=True):
                dest[ix] = rng.permutation(original)
                if int(dest[ix].sum()) != count:
                    raise ValueError(
                        "Spatial sham altered a block's exact retained count"
                    )
    packed = np.packbits(keepers, axis=1, bitorder="little")
    np.testing.assert_array_equal(unpack_keepers(packed, len(keys)), keepers)
    return packed, kept, moved
