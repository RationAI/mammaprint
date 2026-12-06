from math import fsum

import numpy as np
import pytest

from scripts.ml.audit_e499_l1_tile_attribution import (
    ENCODERS,
    RidgeHead,
    TileBag,
    matched_tile_differential,
    recover_fold_heads,
)


def reference_head(features, target, fit):
    x = features[fit].astype(np.float64)
    center = x.mean(axis=0)
    centered = x - center
    y = target[fit]
    # Independent primal ridge with alpha equal to mean centered feature energy.
    energy = np.sum(centered**2) / len(x)
    weights = np.linalg.solve(
        centered.T @ centered + energy * np.eye(x.shape[1]),
        centered.T @ (y - y.mean()),
    )
    return weights, y.mean() - weights @ center


@pytest.fixture
def frozen_inputs():
    rng = np.random.default_rng(23)
    target = np.tile([-0.5, 0.6, 0.2, -0.8, 0.7, -0.1], 5)
    folds = np.repeat(np.arange(1, 6), 6)
    families = np.array([f"family-{i}" for i in range(len(target))])
    families[6] = families[0]
    means = {
        encoder: rng.normal(size=(len(target), width)).astype(np.float32)
        for encoder, width in zip(ENCODERS, (4, 6), strict=True)
    }
    coordinates = {}
    original_rows = {}
    bags = {}
    for row, count in ((0, 9), (7, 517)):
        coordinates[row] = 224 * np.column_stack(
            (np.arange(count) // 25, np.arange(count) % 25)
        ).astype(np.int64) + [2, 4]
        original_rows[row] = {}
        bags[row] = {}
        for encoder, pooled in means.items():
            rows = rng.normal(size=(count, pooled.shape[1])).astype(np.float32)
            order = rng.permutation(count)
            original_rows[row][encoder] = rows
            physical_rows = rows[order]
            bags[row][encoder] = TileBag(
                coordinates[row][order],
                tuple(physical_rows[i : i + 512] for i in range(0, count, 512)),
            )
            pooled[row] = np.asarray([fsum(col) / count for col in rows.T])
    expected = {encoder: np.empty_like(target) for encoder in ENCODERS}
    for fold in range(1, 6):
        held = folds == fold
        fit = (folds != fold) & ~np.isin(families, families[held])
        for encoder, features in means.items():
            weights, bias = reference_head(features, target, fit)
            expected[encoder][held] = features[held] @ weights + bias
    return means, target, folds, families, expected, coordinates, original_rows, bags


def test_e90_heads_and_two_permuted_bags(frozen_inputs):
    means, target, folds, families, expected, xy, original_rows, bags = frozen_inputs
    heads = recover_fold_heads(means, target, folds, families, expected, (1, 2))
    for row in (0, 7):
        fold_heads = heads[int(folds[row])]
        pooled = {encoder: means[encoder][row] for encoder in ENCODERS}
        held = {encoder: expected[encoder][row] for encoder in ENCODERS}
        result = matched_tile_differential(
            bags[row], fold_heads, pooled, held, len(xy[row])
        )
        np.testing.assert_array_equal(result.coordinates, xy[row])
        expected_centered = {}
        for encoder, head in fold_heads.items():
            assert head.fit_rows == 23 and head.held_rows == 6
            assert head.max_held_dual_error < 1e-12
            assert head.max_held_primal_error < 1e-12
            rows = original_rows[row][encoder]
            q = np.array([fsum(feature * head.weights) for feature in rows])
            exact_mean = np.asarray([fsum(col) / len(rows) for col in rows.T])
            expected_centered[encoder] = q - fsum(q) / len(q)
            evidence = result.encoders[encoder]
            assert abs(evidence.float32_rounding) > 1e-12
            assert evidence.float32_rounding == pytest.approx(
                fsum(head.weights * (pooled[encoder].astype(float) - exact_mean)),
                abs=1e-16,
            )
            assert evidence.reconstructed_prediction == pytest.approx(
                held[encoder], abs=1e-12
            )
            assert evidence.pooled_prediction == pytest.approx(held[encoder], abs=1e-12)
            np.testing.assert_allclose(
                evidence.centered_scores, expected_centered[encoder], rtol=0, atol=1e-12
            )
        h1, v2 = ENCODERS
        np.testing.assert_allclose(
            result.differential,
            expected_centered[h1] - expected_centered[v2],
            rtol=0,
            atol=1e-12,
        )


def test_e90_rejects_mismatch_on_any_held_row(frozen_inputs):
    means, target, folds, families, expected, *_ = frozen_inputs
    expected[ENCODERS[0]][5] += 1e-8
    with pytest.raises(ValueError, match="prediction or sign"):
        recover_fold_heads(means, target, folds, families, expected, (1,))


def test_e90_rejects_coordinate_and_float32_pool_mismatches(frozen_inputs):
    means, target, folds, families, expected, xy, _, bags = frozen_inputs
    heads = recover_fold_heads(means, target, folds, families, expected, (1,))[1]
    stored = {encoder: means[encoder][0].copy() for encoder in ENCODERS}
    held = {encoder: expected[encoder][0] for encoder in ENCODERS}
    encoder = ENCODERS[0]
    altered_xy = bags[0][encoder].coordinates.copy()
    altered_xy[0, 0] += 224 * 100
    altered = {
        **bags[0],
        encoder: TileBag(altered_xy, bags[0][encoder].embedding_batches),
    }
    with pytest.raises(ValueError, match="coordinate sets differ"):
        matched_tile_differential(altered, heads, stored, held, len(xy[0]))
    altered_xy[0] = altered_xy[1]
    with pytest.raises(ValueError, match="Duplicate"):
        matched_tile_differential(altered, heads, stored, held, len(xy[0]))
    stored[encoder][0] = np.nextafter(stored[encoder][0], np.float32(np.inf))
    with pytest.raises(ValueError, match="bit-for-bit"):
        matched_tile_differential(bags[0], heads, stored, held, len(xy[0]))


def test_e90_rejects_sign_flip_inside_numeric_tolerance():
    heads = {
        encoder: RidgeHead(np.zeros(1), 5e-12, 12, 4, 0, 0) for encoder in ENCODERS
    }
    bags = {
        encoder: TileBag(
            np.array([[0, 0]], dtype=np.int64), (np.zeros((1, 1), np.float32),)
        )
        for encoder in ENCODERS
    }
    means = {encoder: np.zeros(1, dtype=np.float32) for encoder in ENCODERS}
    expected = dict.fromkeys(ENCODERS, -5e-12)
    with pytest.raises(ValueError, match="prediction or sign"):
        matched_tile_differential(bags, heads, means, expected, 1)


def test_e90_replays_physical_file_order_before_sorting_tiles():
    xy = np.array([[0, 0], [448, 0], [224, 0]], dtype=np.int64)
    embedding = np.array([[2**55], [-(2**55)], [1]], dtype=np.float32)
    bags = {encoder: TileBag(xy, (embedding,)) for encoder in ENCODERS}
    heads = {
        encoder: RidgeHead(np.array([2.0**-55]), 0.1, 12, 4, 0, 0)
        for encoder in ENCODERS
    }
    means = {encoder: np.array([1 / 3], dtype=np.float32) for encoder in ENCODERS}
    expected = dict.fromkeys(ENCODERS, 0.1)
    result = matched_tile_differential(bags, heads, means, expected, len(xy))
    np.testing.assert_array_equal(result.coordinates, xy[[0, 2, 1]])
    np.testing.assert_array_equal(result.differential, np.zeros(3))

    order = [0, 2, 1]
    bags[ENCODERS[0]] = TileBag(xy[order], (embedding[order],))
    with pytest.raises(ValueError, match="bit-for-bit"):
        matched_tile_differential(bags, heads, means, expected, len(xy))
