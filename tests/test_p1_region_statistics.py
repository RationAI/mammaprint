from dataclasses import replace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.ml import p1_region_statistics as p1


ORIGIN = (17, 25)


def bag(grid, first, second):
    values = np.zeros((len(grid), p1.DIMENSIONS), dtype=np.float32)
    values[:, 0], values[:, 1] = first, second
    xy = np.asarray(grid) * p1.STRIDE_PIXELS + ORIGIN
    return p1.TileBag("fixture", ORIGIN, p1.STRIDE_PIXELS, xy, values)


@pytest.fixture
def bags():
    grid = [(x, 0) for x in (0, 1, 4, 8, 9, 12, 16, 24)]
    first = [0, 2, 3, 7, 9, 11, 13, 16]
    second = [0, 0, 1, 0, 0, 1, 0, 1]
    return (
        bag(grid, first, second),
        bag([*grid, (2, 0), (28, 4)], [*first, 40, 50], [*second, 0, 1]),
    )


class Identity:
    def transform(self, values):
        return values


class BinaryDictionary:
    def predict(self, values):
        return (values[:, 1] >= 0.5).astype(int)


def blocks(slide, seed=None):
    heads = p1.Dictionaries(Identity(), BinaryDictionary(), BinaryDictionary())
    weights = np.zeros(p1.DIMENSIONS)
    weights[0] = 1
    return p1.feature_blocks(slide, heads, weights, -5.0, spatial_null_seed=seed)


def test_common_lattice_and_sparse_window_counts_ignore_input_order(bags):
    cm5, tissue = bags
    reference = p1.prepare_slide(cm5, tissue)
    reversed_cm5 = replace(cm5, xy=cm5.xy[::-1], embeddings=cm5.embeddings[::-1])
    reversed_tissue = replace(
        tissue, xy=tissue.xy[::-1], embeddings=tissue.embeddings[::-1]
    )
    reordered = p1.prepare_slide(reversed_cm5, reversed_tissue)
    assert reference.shared_tile_coordinates == 8
    assert [scale.steps for scale in reference.scales] == [4, 8, 12]
    assert [scale.cm5.counts.tolist() for scale in reference.scales] == [
        [2, 1, 2, 1, 1, 1],
        [3, 3, 1, 1],
        [5, 2, 1],
    ]
    np.testing.assert_array_equal(
        reference.scales[0].tissue.counts, [3, 1, 2, 1, 1, 1, 1]
    )
    np.testing.assert_array_equal(
        reference.scales[0].cm5.means[:, 0], [1, 3, 8, 11, 13, 16]
    )
    np.testing.assert_array_equal(blocks(reference).context, blocks(reordered).context)


def test_mixed_metadata_bad_coordinates_and_absent_context_are_rejected(bags):
    cm5, tissue = bags
    for wrong in (
        replace(tissue, slide="other"),
        replace(tissue, origin_xy=(0, 0)),
        replace(tissue, stride_pixels=224),
    ):
        with pytest.raises(ValueError, match="identity, origin, and stride"):
            p1.prepare_slide(cm5, wrong)
    with pytest.raises(ValueError, match="original L2 lattice"):
        p1.prepare_slide(cm5, replace(tissue, xy=tissue.xy + 1))
    with pytest.raises(ValueError, match="unique"):
        p1.prepare_slide(
            cm5, replace(tissue, xy=np.repeat(tissue.xy[:1], len(tissue.xy), axis=0))
        )
    with pytest.raises(ValueError, match="lacks matched tissue context"):
        p1.prepare_slide(
            cm5, replace(tissue, xy=tissue.xy[:2], embeddings=tissue.embeddings[:2])
        )


def test_f1_f2_and_f3_match_direct_member_tile_arithmetic(bags):
    slide = p1.prepare_slide(*bags)
    actual = blocks(slide)
    assert actual.context.shape == (3, 520)
    assert actual.heterogeneity.shape == (3, 7)
    assert actual.hotspots.shape == (3, 3, 64)
    assert actual.within_scale.shape == (520,)
    cm5_first = np.asarray([0, 2, 3, 7, 9, 11, 13, 16])
    cm5_mean = cm5_first.mean()
    # First-scale windows of type 1 cover exactly the tiles with first feature 3, 11, 16.
    assert actual.context[0, 1] == pytest.approx(3 / 8)
    assert actual.context[0, 8 + 64] == pytest.approx((3 + 11 + 16 - 3 * cm5_mean) / 8)
    residual_columns = actual.context[:, 8:].reshape(3, 8, 64)
    np.testing.assert_allclose(residual_columns.sum(1), 0.0, atol=1e-14)
    region_scores = np.asarray([1, 3, 8, 11, 13, 16]) - 5
    centered = region_scores - region_scores.mean()
    # The final region is isolated; four neighboring pairs contribute to Moran's I.
    expected_moran = 6 * (centered[:4] @ centered[1:5]) / (4 * (centered @ centered))
    expected = [
        region_scores.std(),
        *np.quantile(region_scores, [0.1, 0.5, 0.9]),
        11,
        4 / 6,
        expected_moran,
    ]
    np.testing.assert_allclose(actual.heterogeneity[0], expected)
    np.testing.assert_allclose(
        actual.hotspots[0, :, 0], [16, (16 + 13) / 2, (16 + 13 + 11) / 3]
    )
    np.testing.assert_allclose(actual.hotspots[1, :, 0], [16, 16, 14.5])
    np.testing.assert_allclose(actual.hotspots[2, :, 0], [16, 16, (11 + 13 + 16) / 3])


def test_spatial_null_preserves_score_distribution_but_separates_location(bags):
    slide = p1.prepare_slide(*bags)
    observed = blocks(slide)
    shuffled = blocks(slide, seed=7)
    repeated = blocks(slide, seed=7)
    np.testing.assert_array_equal(shuffled.context, repeated.context)
    np.testing.assert_array_equal(shuffled.within_scale, observed.within_scale)
    np.testing.assert_allclose(
        shuffled.heterogeneity[:, :-1], observed.heterogeneity[:, :-1]
    )
    assert observed.heterogeneity[0, -1] != shuffled.heterogeneity[0, -1]
    assert not np.array_equal(observed.hotspots[0], shuffled.hotspots[0])
    np.testing.assert_allclose(shuffled.context[:, :8].sum(1), 1.0)
    assert np.isnan(p1.spatial_moran(np.array([[0, 0], [2, 0]]), np.array([1.0, 2.0])))
    assert np.isnan(p1.spatial_moran(np.array([[0, 0], [1, 0]]), np.array([1.0, 1.0])))


def test_fit_pca_and_dictionaries_use_only_admitted_families(bags):
    random = np.random.default_rng(42)
    matrices = [
        random.normal(size=(90, p1.DIMENSIONS)).astype(np.float32) for _ in range(2)
    ]
    families = np.repeat(["a", "b"], 45)
    fit_tiles, fit_regions = [p1.FitRows(matrix, families) for matrix in matrices]
    kwargs = {"fit_families": {"a", "b"}, "held_families": {"c"}, "seed": 13}
    with pytest.raises(ValueError, match="disjoint"):
        p1.fit_dictionaries(
            fit_tiles, fit_regions, **(kwargs | {"held_families": {"a"}})
        )
    with pytest.raises(ValueError, match="unadmitted accession family"):
        p1.fit_dictionaries(
            fit_tiles, replace(fit_regions, families=np.repeat("c", 90)), **kwargs
        )
    with threadpool_limits(limits=1):
        first = p1.fit_dictionaries(fit_tiles, fit_regions, **kwargs)
        second = p1.fit_dictionaries(fit_tiles, fit_regions, **kwargs)
        result = p1.feature_blocks(
            p1.prepare_slide(*bags), first, np.ones(p1.DIMENSIONS), 0.0
        )
    np.testing.assert_array_equal(first.pca.components_, second.pca.components_)
    np.testing.assert_array_equal(
        first.tissue_context.cluster_centers_, second.tissue_context.cluster_centers_
    )
    np.testing.assert_allclose(result.context[:, :8].sum(1), 1.0)
