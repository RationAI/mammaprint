import numpy as np

from scripts.ml.nominate_e499_pair1_fields import best_disjoint_pair, field


def brute(xy, order, eligible):
    options = []
    for lo, a in enumerate(order):
        for hi in range(lo + 1, len(order)):
            b = order[hi]
            if eligible[a] and eligible[b] and max(abs(xy[a] - xy[b])) >= 448:
                options.append((lo, hi))
    return min(options, key=lambda p: (p[0] - p[1], p[0], -p[1]), default=None)


def test_nomination_matches_independent_full_pair_enumeration():
    rng = np.random.default_rng(42)
    for _ in range(50):
        xy = 224 * rng.integers(1, 6, size=(20, 2))
        order = rng.permutation(len(xy))
        eligible = rng.random(len(xy)) >= 0.4
        assert best_disjoint_pair(xy, order, eligible) == brute(xy, order, eligible)


def test_stable_rank_tie_and_abstention():
    xy = np.array([[224, 224], [672, 224], [896, 224], [224, 448]])
    assert best_disjoint_pair(xy, np.arange(4), np.ones(4, bool)) == (0, 2)
    assert (
        best_disjoint_pair(xy, np.arange(4), np.array([True, False, False, True]))
        is None
    )


def test_exact_native_and_pyramid_witness_box():
    frozen = field("low", 0, [224, 448], [8960, 8960])
    assert frozen["original_L1_tile_xyxy"] == [224, 448, 448, 672]
    assert frozen["native_context"]["xyxy_in_level_coordinates"] == [
        224,
        672,
        1120,
        1568,
    ]
    assert frozen["L1_centered_registration_witness"]["xyxy_in_level_coordinates"] == [
        276,
        500,
        396,
        620,
    ]
    assert frozen["native_context"]["maximum_body_bytes"] == 2_473_984
    assert frozen["L1_centered_registration_witness"]["maximum_body_bytes"] == 108_736
