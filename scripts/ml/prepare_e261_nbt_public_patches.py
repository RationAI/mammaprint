"""Reproduce the NBT stain transform on the four frozen E261 public crops."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


LOCK_SHA256 = "0c2be26006bfddd430c395c1bd1ee1e1479badeb471160a65d6fc578dd6f92ce"


def verify(path, expected_hash, expected_size=None):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_hash or (
        expected_size is not None and path.stat().st_size != expected_size
    ):
        raise ValueError(f"{path.name} differs from the E261 input pin")


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not decode {path.name}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def luminosity_standardize(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness = lab[:, :, 0].astype(np.float64)
    percentile = np.percentile(lightness, 95)
    if percentile <= 0:
        raise ValueError("The fixed crop has a zero 95th-percentile luminosity")
    lab[:, :, 0] = np.clip(255 * lightness / percentile, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def to_lab(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] /= 2.55
    lab[:, :, 1:] -= 128.0
    return lab


def from_lab(lab):
    encoded = lab.copy()
    encoded[:, :, 0] *= 2.55
    encoded[:, :, 1:] += 128.0
    return cv2.cvtColor(np.clip(encoded, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def normalize_one(rgb, target):
    source = to_lab(luminosity_standardize(rgb))
    target_mean, target_sd = cv2.meanStdDev(target)
    source_mean, source_sd = cv2.meanStdDev(source)
    if (source_sd <= 0).any() or (target_sd <= 0).any():
        raise ValueError("The fixed source or stain reference has zero Lab spread")
    vectorized = from_lab(
        (source - source_mean.ravel()) * (target_sd / source_sd).ravel()
        + target_mean.ravel()
    )

    # Check the multi-channel implementation against separate channel statistics,
    # normalization and recombination, as used in the published dependency.
    channels = []
    for source_channel, target_channel, scale, offset in zip(
        cv2.split(source), cv2.split(target), (2.55, 1, 1), (0, 128, 128), strict=True
    ):
        mean, sd = cv2.meanStdDev(np.ascontiguousarray(source_channel))
        reference_mean, reference_sd = cv2.meanStdDev(
            np.ascontiguousarray(target_channel)
        )
        matched = (source_channel - mean) * (reference_sd / sd) + reference_mean
        channels.append(matched * scale + offset)
    encoded = np.clip(cv2.merge(channels), 0, 255).astype(np.uint8)
    separate = cv2.cvtColor(encoded, cv2.COLOR_LAB2RGB)
    difference = np.abs(vectorized.astype(np.int16) - separate)
    return vectorized, int(np.count_nonzero(difference)), int(difference.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-lock", type=Path, required=True)
    parser.add_argument("--source-rgb", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    verify(args.geometry_lock, LOCK_SHA256)
    lock = json.loads(args.geometry_lock.read_text())
    verify(args.source_rgb, lock["source_rgb_sha256"], lock["source_rgb_size_bytes"])
    verify(args.reference, lock["reference_sha256"], lock["reference_bytes"])
    source = read_rgb(args.source_rgb)
    if list(source.shape) != lock["native_shape"]:
        raise ValueError("Decoded BCSS source differs from the fixed native geometry")
    reference = read_rgb(args.reference)
    target = to_lab(luminosity_standardize(reference))
    checks = [
        normalize_one(source[y0:y1, x0:x1], target)
        for x0, y0, x1, y1 in lock["native_footprints_xyxy"]
    ]
    patches, differing_channels, maximum_differences = zip(*checks, strict=True)
    if any(differing_channels):
        raise ValueError(
            "Normalization cross-check differed by "
            f"{maximum_differences} RGB levels in {differing_channels} channel values"
        )
    with args.output.open("xb") as stream:
        np.save(stream, np.stack(patches), allow_pickle=False)
    print(
        json.dumps(
            {
                "opencv_version": cv2.__version__,
                "numpy_version": np.__version__,
                "reference_decoded_shape": list(reference.shape),
                "source_crop_shape": list(patches[0].shape),
                "crop_count": len(patches),
                "differing_rgb_channels_per_crop": list(differing_channels),
                "max_rgb_channel_difference_per_crop": list(maximum_differences),
                "geometry_lock_sha256": LOCK_SHA256,
                "normalized_npy_sha256": hashlib.sha256(
                    args.output.read_bytes()
                ).hexdigest(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
