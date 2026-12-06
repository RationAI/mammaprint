"""Propose batched GP and Sobol trials for a single embedding magnification."""

from __future__ import annotations

import math
from itertools import product

import numpy as np
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from scripts.ml.magnification_mask_policies import policies


CV_SMOOTHING_AUROC = 0.001
UCB_STD = 1.3
MIN_BATCH_DISTANCE = 0.12


def _threshold_values(bounds: list[float], name: str) -> list[float]:
    low, high = bounds
    if not 0 <= low < high <= 1 or any(
        value != round(value, 2) for value in (low, high)
    ):
        raise ValueError(f"Invalid hundredth-grid bounds for {name}: {bounds!r}")
    return [tick / 100 for tick in range(round(low * 100), round(high * 100) + 1)]


def _features(specs: list[dict], domain: dict) -> np.ndarray:
    # One-hot encoding gives each gate (and each allowed radius) its own category.
    # Thresholds are measured relative to their active search ranges, which also
    # permits nearby historic thresholds outside the current proposal rectangle.
    columns = []
    for key in ("epithelium", "cancer"):
        low, high = domain[f"{key}_bounds"]
        columns.append(
            np.asarray(
                [(row[f"{key}_threshold"] - low) / (high - low) for row in specs]
            )
        )
    for key, choices in (("gate", domain["gates"]), ("radius_um", domain["radii_um"])):
        if len(choices) > 1:
            values = np.asarray([row[key] for row in specs])
            columns.extend(values == option for option in choices)
    return np.column_stack(columns)


def _sobol_indices(
    shape: tuple[int, ...], available: np.ndarray, count: int, seed: int, batch: int
) -> list[int]:
    if count == 0:
        return []
    categories, *sizes = shape
    # One slot per gate before a gate receives another slot. Select the nearest
    # unused lattice point to each scrambled Sobol draw within the assigned gate.
    rng = np.random.default_rng(np.random.SeedSequence([seed, batch]))
    sampler = qmc.Sobol(d=len(sizes), scramble=True, rng=rng)
    targets = sampler.random_base2((count - 1).bit_length())[:count]
    grid = np.indices(shape).reshape(len(shape), -1).T
    centers = (grid[:, 1:] + 0.5) / sizes
    selected = []
    for slot, target in enumerate(targets):
        gate = (batch + slot) % categories
        possible = np.flatnonzero(available & (grid[:, 0] == gate))
        if not len(possible):
            raise ValueError(
                "An assigned gate has no unused policy for Sobol exploration"
            )
        distances = np.sum((centers[possible] - target) ** 2, axis=1)
        winner = int(possible[np.argmin(distances)])
        selected.append(winner)
        available[winner] = False
    return selected


def _gp_indices(
    features: np.ndarray,
    history_x: np.ndarray,
    history_y: np.ndarray,
    available: np.ndarray,
    sobol: list[int],
    count: int,
) -> list[int]:
    if count == 0:
        return []
    # Avoid learning a nearly singular/noiseless surface from a small set of
    # correlated CV estimates. This scale is regularization, not a fold-level SE.
    spread = max(float(history_y.std()), CV_SMOOTHING_AUROC)
    outcomes = (history_y - history_y.mean()) / spread
    scale = [0.30, 0.30, *[1.0] * (features.shape[1] - 2)]
    gp = GaussianProcessRegressor(
        kernel=Matern(length_scale=scale, length_scale_bounds="fixed", nu=2.5),
        alpha=(CV_SMOOTHING_AUROC / spread) ** 2,
        optimizer=None,
    )
    gp.fit(history_x, outcomes)
    if sobol:
        points = features[sobol]
        outcomes = np.concatenate((outcomes, gp.predict(points)))
        history_x = np.vstack((history_x, points))

    picked = []
    for _ in range(count):
        gp.fit(history_x, outcomes)
        possible = np.flatnonzero(available)
        # A minimum spacing in normalized search coordinates complements the
        # fantasies when several adjacent cutoffs share the same high score.
        # Keep the constraint flexible for deliberately tiny search domains.
        batch_points = sobol + picked
        if batch_points:
            differences = features[possible, None, :] - features[batch_points]
            spaced = possible[
                np.all(np.sum(differences**2, axis=2) >= MIN_BATCH_DISTANCE**2, axis=1)
            ]
            if len(spaced) >= count - len(picked):
                possible = spaced
        mean, std = gp.predict(features[possible], return_std=True)
        best = int(np.argmax(np.round(mean + UCB_STD * std, 12)))
        winner = int(possible[best])
        picked.append(winner)
        available[winner] = False
        # A posterior-mean fantasy reduces redundant uncertainty near a policy
        # selected for this batch. The next batch uses its measured AUROC delta.
        history_x = np.vstack((history_x, features[winner]))
        outcomes = np.append(outcomes, mean[best])
    return picked


def propose_batch(
    observations: list[dict], domain: dict, *, seed: int, batch: int
) -> list[dict]:
    """Return unique mask specs with a GP or Sobol tag for the next batch."""
    epithelial = _threshold_values(domain["epithelium_bounds"], "epithelium")
    cancer = _threshold_values(domain["cancer_bounds"], "cancer")
    gates, radii = domain["gates"], domain["radii_um"]
    gp_count, sobol_count = domain["gp_per_batch"], domain["sobol_per_batch"]
    if any(
        type(value) is not int or value < 0
        for value in (seed, batch, gp_count, sobol_count)
    ):
        raise ValueError(
            "Seed, batch, and proposal counts must be nonnegative integers"
        )
    if gp_count + sobol_count == 0:
        raise ValueError("A proposal batch must contain at least one policy")
    threshold_pairs = [list(pair) for pair in product(epithelial, cancer)]
    catalog = policies(
        [
            {"gate": gate, "threshold_pairs": threshold_pairs, "radii_um": radii}
            for gate in gates
        ]
    )[2:]
    history = [
        row
        for row in observations
        if row["gate"] in gates and row["radius_um"] in radii
    ]
    past = set()
    for row in history:
        expected = policies(
            [
                {
                    "gate": row["gate"],
                    "threshold_pairs": [
                        [row["epithelium_threshold"], row["cancer_threshold"]]
                    ],
                    "radii_um": [row["radius_um"]],
                }
            ]
        )[-1]["id"]
        if (
            row["id"] != expected
            or row["id"] in past
            or not math.isfinite(row["objective"])
        ):
            raise ValueError(
                f"Noncanonical, duplicate or nonfinite observation: {row['id']}"
            )
        past.add(row["id"])
    if gp_count and len(history) < 2:
        raise ValueError(
            "GP proposals require at least two measured policies in their gate/radius domain"
        )

    available = np.asarray([row["id"] not in past for row in catalog])
    if np.count_nonzero(available) < gp_count + sobol_count:
        raise ValueError("Insufficient unevaluated mask policies for the next batch")
    shape = (len(gates), len(epithelial), len(cancer), len(radii))
    sobol = _sobol_indices(shape, available, sobol_count, seed, batch)
    gp = _gp_indices(
        _features(catalog, domain),
        _features(history, domain),
        np.asarray([row["objective"] for row in history]),
        available,
        sobol,
        gp_count,
    )
    return [dict(catalog[i], proposal="gp") for i in gp] + [
        dict(catalog[i], proposal="sobol") for i in sobol
    ]
