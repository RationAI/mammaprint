"""Recover E90 fixed OOF heads and reconcile attribution on matched CM5 tiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from scripts.ml.fit_magnification_mask_screen import reference_training_folds
from scripts.ml.fit_optimus_l1_benchmark import (
    ALPHAS,
    FIXED,
    FOLDS,
    cross_validation,
    dual_predictions,
)
from scripts.ml.pool_optimus_matched import BLOCK_ROWS, STRIDE


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


ENCODERS = ("h_optimus_1", "virchow2")
ATOL = 1e-10


@dataclass(frozen=True)
class RidgeHead:
    weights: np.ndarray
    intercept: float
    fit_rows: int
    held_rows: int
    max_held_dual_error: float
    max_held_primal_error: float


def recover_fold_heads(
    means: Mapping[str, np.ndarray],
    target: np.ndarray,
    folds: np.ndarray,
    families: np.ndarray,
    held_predictions: Mapping[str, np.ndarray],
    required_folds: Sequence[int],
) -> dict[int, dict[str, RidgeHead]]:
    """Use canonical train-only rows from the pinned reader and fixed OOF vectors.

    The caller binds row order, provenance and encoder identity before supplying
    arrays. Every historical assessment row in each requested fold must replay.
    """
    if set(means) != set(ENCODERS) or set(held_predictions) != set(ENCODERS):
        raise ValueError("Expected the two exact E90 CM5 encoders")
    if (
        target.ndim != 1
        or target.dtype != np.float64
        or not np.isfinite(target).all()
        or folds.shape != target.shape
        or folds.dtype.kind not in "iu"
        or families.shape != target.shape
        or families.dtype.kind != "U"
        or np.any(families == "")
    ):
        raise ValueError("Invalid canonical training outcomes, folds or families")
    required = tuple(required_folds)
    if (
        not required
        or len(set(required)) != len(required)
        or not set(required) <= set(range(1, FOLDS + 1))
    ):
        raise ValueError("Expected distinct original fold IDs")
    reference_training_folds(target, folds, FOLDS)
    partitions = cross_validation(np.arange(len(target)), folds, families, target)
    heads = {fold: {} for fold in required}
    # Keep E90's alpha grid and fixed column to follow its original numeric path.
    for encoder in ENCODERS:
        pooled = means[encoder]
        expected = held_predictions[encoder]
        if (
            pooled.ndim != 2
            or pooled.shape[0] != len(target)
            or not pooled.shape[1]
            or pooled.dtype != np.float32
            or not np.isfinite(pooled).all()
            or expected.shape != target.shape
            or expected.dtype != np.float64
            or not np.isfinite(expected).all()
        ):
            raise ValueError("Invalid pooled features or original fixed OOF scores")
        x = pooled.astype(np.float64)
        gram = x @ x.T
        for fold, fit, held in partitions:
            if fold not in heads:
                continue
            dual_scores, dual, intercept, variance = dual_predictions(
                gram, target, fit, held, ALPHAS
            )
            center = x[fit].mean(axis=0)
            weights = (x[fit] - center).T @ dual[:, FIXED] / variance
            bias = float(intercept - center @ weights)
            dual_error = _require_replay(dual_scores[:, FIXED], expected[held])
            primal_error = _require_replay(x[held] @ weights + bias, expected[held])
            heads[fold][encoder] = RidgeHead(
                weights, bias, len(fit), len(held), dual_error, primal_error
            )
    return heads


def _require_replay(predictions, expected) -> float:
    error = float(np.max(np.abs(predictions - expected)))
    if (
        not np.isfinite(error)
        or error > ATOL
        or np.any((predictions >= 0) != (expected >= 0))
    ):
        raise ValueError("E90 fixed OOF prediction or sign replay failed")
    return error


@dataclass(frozen=True)
class TileBag:
    coordinates: np.ndarray
    embedding_batches: Sequence[np.ndarray]


@dataclass(frozen=True)
class BagAttribution:
    centered_scores: np.ndarray
    mean_tile_score: float
    intercept: float
    float32_rounding: float
    pooled_prediction: float
    reconstructed_prediction: float


@dataclass(frozen=True)
class MatchedAttribution:
    coordinates: np.ndarray
    differential: np.ndarray
    encoders: dict[str, BagAttribution]


def matched_tile_differential(
    bags: Mapping[str, TileBag],
    heads: Mapping[str, RidgeHead],
    stored_means: Mapping[str, np.ndarray],
    held_predictions: Mapping[str, float],
    expected_count: int,
) -> MatchedAttribution:
    """Require exact E90 pool and index closure before coordinate-aligned ranking.

    Supply both full bags in their own original Parquet order and batch boundaries.
    The result sorts by x, then y, after replaying both historical pools.
    """
    if any(
        set(inputs) != set(ENCODERS)
        for inputs in (bags, heads, stored_means, held_predictions)
    ):
        raise ValueError("Expected both E90 encoders for full-bag closure")
    if expected_count <= 0:
        raise ValueError("Expected a positive historical bag count")
    sorted_coordinates = {}
    orders = {}
    for encoder in ENCODERS:
        xy = bags[encoder].coordinates
        if (
            xy.shape != (expected_count, 2)
            or xy.dtype != np.int64
            or (xy < 0).any()
            or ((xy - xy[0]) % STRIDE).any()
        ):
            raise ValueError("Invalid E90 coordinate count, dtype or grid")
        order = np.lexsort((xy[:, 1], xy[:, 0]))
        ordered = xy[order]
        if np.any(np.all(ordered[1:] == ordered[:-1], axis=1)):
            raise ValueError("Duplicate original E90 tile coordinate")
        sorted_coordinates[encoder] = ordered
        orders[encoder] = order
    h1, v2 = ENCODERS
    if not np.array_equal(sorted_coordinates[h1], sorted_coordinates[v2]):
        raise ValueError("E90 encoder tile coordinate sets differ")

    evidence = {
        encoder: _replay_bag(
            bags[encoder],
            heads[encoder],
            stored_means[encoder],
            held_predictions[encoder],
            orders[encoder],
        )
        for encoder in ENCODERS
    }
    return MatchedAttribution(
        sorted_coordinates[h1],
        evidence[h1].centered_scores - evidence[v2].centered_scores,
        evidence,
    )


def _replay_bag(bag, head, stored, expected, order) -> BagAttribution:
    weights = head.weights
    if stored.shape != weights.shape or stored.dtype != np.float32:
        raise ValueError("The historical E90 mean does not match the head width")
    total = np.zeros_like(weights, dtype=np.float64)
    score_chunks = []
    count = 0
    for batch in bag.embedding_batches:
        if (
            batch.ndim != 2
            or not 1 <= len(batch) <= BLOCK_ROWS
            or batch.shape[1] != len(weights)
            or batch.dtype != np.float32
            or not np.isfinite(batch).all()
        ):
            raise ValueError("Invalid original E90 embedding batch")
        total += batch.sum(axis=0, dtype=np.float64)
        score_chunks.append(batch @ weights)
        count += len(batch)
    if count != len(order):
        raise ValueError("E90 embedding and coordinate row counts differ")
    mean64 = total / count
    if not np.array_equal(
        mean64.astype(np.float32).view(np.uint32), stored.view(np.uint32)
    ):
        raise ValueError(
            "The original E90 Float32 pooled mean did not replay bit-for-bit"
        )

    scores = np.concatenate(score_chunks)
    mean_score = float(scores.mean())
    rounding = float(weights @ (stored.astype(np.float64) - mean64))
    pooled = float(head.intercept + stored @ weights)
    reconstructed = float(head.intercept + mean_score + rounding)
    _require_replay(np.asarray([pooled, reconstructed]), expected)
    return BagAttribution(
        scores[order] - mean_score,
        mean_score,
        head.intercept,
        rounding,
        pooled,
        reconstructed,
    )
