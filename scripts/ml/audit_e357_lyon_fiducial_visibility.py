"""Check visible Lyon preview fiducials without using fitted GEO spot coordinates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


SOURCES = {
    "M2": (
        "074e06cb238cea6458f65ca2109e64eb6b7b14e38e2f76bf6f9b92605406f7e6",
        0.08172605,
    ),
    "M5": (
        "8cbd73adb4ff2cf618d799480a6d7b3ea5cb4111c18f71442d9459739ed10ea8",
        0.08027293,
    ),
}
EXPECTED = {"upper_left": 8, "upper_right": 7, "lower_left": 6, "lower_right": 6}
THRESHOLDS = (199, 215)


def components(crop, x, y, threshold):
    labels, count = ndimage.label(crop < threshold)
    area = np.bincount(labels.ravel())[1:]
    kept = np.arange(1, count + 1)[(area >= 180) & (area <= 630)]
    centroid = ndimage.center_of_mass(np.ones_like(labels), labels, kept)
    return np.asarray([(cx + x, cy + y) for cy, cx in centroid])


def assign(a, b):
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    i, j = linear_sum_assignment(distances)
    return i, j, distances[i, j]


def detect(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Pinned preview changed ({path.name})")
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    origins = {
        "upper_left": (0, 0),
        "upper_right": (width - 175, 0),
        "lower_left": (0, height - 150),
        "lower_right": (width - 175, height - 150),
    }
    properties, centers = {}, {}
    for role, (x, y) in origins.items():
        crop = gray[y : y + 150, x : x + 165]
        primary, sensitivity = (components(crop, x, y, t) for t in THRESHOLDS)
        if len(primary) != EXPECTED[role] or len(sensitivity) != EXPECTED[role]:
            raise ValueError(f"Unexpected component count in {role}")
        _, _, shifts = assign(primary, sensitivity)
        if max(shifts) >= 1:
            raise ValueError(f"Threshold sensitivity exceeded one pixel in {role}")
        properties[role] = {
            "components_at_both_thresholds": len(primary),
            "maximum_threshold_centroid_shift_preview_px": float(max(shifts)),
        }
        centers[role] = primary
    return {"width": width, "height": height, "corners": properties}, centers


def fit_similarity(x, y):
    center_x, center_y = x.mean(axis=0), y.mean(axis=0)
    x_centered, y_centered = x - center_x, y - center_y
    u, singular, v = np.linalg.svd(x_centered.T @ y_centered)
    rotation = u @ v
    if np.linalg.det(rotation) <= 0:
        raise ValueError("Corner pairing required a reflection")
    scale = float(singular.sum() / np.sum(x_centered**2))
    return scale, rotation, center_y - center_x @ rotation * scale


def compare(m2, m5):
    paired_m2, paired_m5, roles = [], [], []
    for role in EXPECTED:
        a, b = m2[role], m5[role]
        i, j, shift = assign(a - a.mean(axis=0), b - b.mean(axis=0))
        if max(shift) >= 5:
            raise ValueError(f"Corner motif assignment drifted in {role}")
        paired_m2.extend(a[i] / SOURCES["M2"][1])
        paired_m5.extend(b[j] / SOURCES["M5"][1])
        roles.extend([role] * len(i))
    x, y, roles = np.asarray(paired_m2), np.asarray(paired_m5), np.asarray(roles)
    scores = {}
    for held in (*EXPECTED, "none"):
        train = roles != held
        evaluated = roles == held if held != "none" else train
        scale, rotation, translation = fit_similarity(x[train], y[train])
        residual = np.linalg.norm(
            x[evaluated] @ rotation * scale + translation - y[evaluated], axis=1
        )
        scores[held] = {
            "fit_positions": int(train.sum()),
            "evaluated_positions": int(evaluated.sum()),
            "m5_to_m2_geo_pixel_distance_ratio": scale,
            "median_residual_m5_geo_px": float(np.median(residual)),
            "max_residual_m5_geo_px": float(np.max(residual)),
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m2-preview", required=True, type=Path)
    parser.add_argument("--m5-preview", required=True, type=Path)
    args = parser.parse_args()
    properties, points = {}, {}
    for name, (digest, scale) in SOURCES.items():
        metadata, corners = detect(getattr(args, f"{name.lower()}_preview"), digest)
        properties[name] = metadata | {"png_sha256": digest, "preview_scalar": scale}
        points[name] = corners
    result = {
        "experiment": "E357",
        "scope": "Independent preview pixel visibility and relative-scale feasibility analysis, without absolute calibration.",
        "thresholds_8bit_luminance": THRESHOLDS,
        "native_fiducial_pixel_reads": 0,
        "visible_preview_markers": properties,
        "same_corner_motif_similarity_by_held_corner": compare(
            points["M2"], points["M5"]
        ),
    }
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
