"""Correct archived GEO-to-TIFF spot offsets by the missing half preview pixel.

E346, E359, E371 and E387 fitted preview pixel centres to native pixel centres.
Preview pixel p is centred on full-resolution pixel (p + 0.5) / scale - 0.5, but
their stored offset assumes p / scale. The offset is right for the landmarks,
which are preview pixels, and wrong for the GEO spots, which are full-resolution
pixels. The error is the same for every spot.
"""

import math

import numpy as np

from scripts.ml import audit_e348_lyon_m2_spot_scores as scoring


# Verified native orientation behind each context plan: M2 is rotated by 180 degrees.
ORIENTATION = {"E347": -1, "E372": 1, "E388": 1}


def offset_correction(matrix, scale):
    """Return the native pixels to add to a stored offset before mapping spots."""
    return np.asarray(matrix) @ np.full(2, 0.5 - 0.5 / scale)


def exchanged_fraction(shift, diameter):
    """Return the share of a disk replaced by a shift.

    This is also the largest possible change of a disk mean of values in [0, 1].
    """
    half = min(shift / diameter, 1)
    return 1 - 2 / math.pi * (math.acos(half) - half * math.sqrt(1 - half**2))


def moved_spots(geometry, spots, hypotheses, lock):
    """Move the spots inside their unchanged contexts and recheck disk support."""
    shift = offset_correction(
        ORIENTATION[geometry["experiment"]] * np.eye(2),
        geometry["source"]["geo_hires_scalef"],
    )
    length = float(np.linalg.norm(shift))
    guard = geometry["native_fit_residual_guard_px"] + length
    moved = {name: spot + shift for name, spot in spots.items()}
    fractions = []
    for hypothesis in hypotheses:
        mpp = hypothesis["mpp_nominal"]
        for radius in (
            lock["primary_diameter_um"] / 2,
            lock["secondary_diameter_native_px"] * mpp / 2,
        ):
            fractions.append(exchanged_fraction(length * mpp, 2 * radius))
            for name, spot in moved.items():
                hull = geometry["spots"][name]["disk_center_hull_margin_native_px"]
                scoring.check(
                    hull - radius / mpp - guard >= 0
                    and scoring.CORE_HALF_UM - np.max(np.abs(spot)) * mpp - radius >= 0,
                    "A corrected spot disk leaves the landmark hull or central core",
                )
    return moved, {
        "shift_native_px_xy": shift.tolist(),
        "maximum_possible_spot_mean_change": max(fractions),
    }
