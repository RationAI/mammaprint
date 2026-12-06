import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ml.pool_e105_l2_conditional_evidence import (
    BLOCK_STRIDES,
    STRIDE,
    WIDTH,
    block_permutations,
    conditional_features,
    project_bag,
)


def test_streamed_projections_match_original_float32_mean_and_reject_shift(tmp_path):
    rng = np.random.default_rng(42)
    count = 1102
    x = rng.normal(size=(count, WIDTH)).astype(np.float32)
    xy = np.column_stack((np.arange(count) % 38, np.arange(count) // 38)) * STRIDE
    directions = rng.normal(size=(WIDTH, 6))
    ref = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    path = tmp_path / "bag.parquet"
    vectors = pa.FixedSizeListArray.from_arrays(x.ravel(), WIDTH)
    pq.write_table(pa.table({"x": xy[:, 0], "y": xy[:, 1], "embedding": vectors}), path)
    got_xy, got = project_bag(path, count, ref, directions)
    np.testing.assert_array_equal(got_xy, xy)
    np.testing.assert_allclose(
        got, x.astype(np.float64) @ directions, rtol=0, atol=1e-12
    )
    with pytest.raises(ValueError, match="exact float32 mean"):
        project_bag(path, count, np.nextafter(ref, np.float32(np.inf)), directions)
    with pytest.raises(ValueError, match=r"row count|bag count"):
        project_bag(path, count - 1, ref, directions)
    xy[1, 0] += 1
    pq.write_table(pa.table({"x": xy[:, 0], "y": xy[:, 1], "embedding": vectors}), path)
    with pytest.raises(ValueError, match="Off-grid"):
        project_bag(path, count, ref, directions)


def test_fixed_block_shams_preserve_occupancy_and_ignore_parquet_row_order():
    rng = np.random.default_rng(503)
    xy = np.array([(x, y) for x in range(32) for y in range(32)]) * STRIDE
    score = np.column_stack((rng.normal(size=len(xy)), np.arange(len(xy)) // 8))
    base = np.array([3.5])
    shift = np.array([-0.25])
    blocks = xy // (BLOCK_STRIDES * STRIDE)
    for perm in block_permutations(xy, "sample"):
        np.testing.assert_array_equal(np.sort(perm), np.arange(len(xy)))
        np.testing.assert_array_equal(blocks[perm], blocks)
    got = conditional_features(xy, score, base, shift, "sample")
    order = rng.permutation(len(xy))
    again = conditional_features(xy[order], score[order], base, shift, "sample")
    np.testing.assert_allclose(got, again, atol=1e-13, rtol=0)
    low, high = score[:256, 0], score[-256:, 0]
    assert got[0, 5] == pytest.approx(
        np.ptp(np.percentile(high, [10, 90])) - np.ptp(np.percentile(low, [10, 90])),
        abs=1e-13,
    )
    score[:, 1] = 0
    with pytest.raises(ValueError, match="Degenerate"):
        conditional_features(xy, score, base, shift, "sample")
