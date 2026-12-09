from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import run_h1_mean_mitosis_a40 as replay


def test_five_fold_replay_matches_reference_after_family_purge():
    rng = np.random.default_rng(42)
    folds = np.repeat(np.arange(1, 6), 24)
    target = np.tile(np.r_[np.linspace(-0.9, -0.05, 12), np.linspace(0.05, 0.9, 12)], 5)
    matrix = rng.standard_normal((len(target), 32)) + target[:, None] / 3
    density = np.exp(0.5 * target + rng.normal(size=len(target)))
    ids = np.arange(len(target)).astype(str)
    families = ids.copy()
    families[24] = families[0]
    data = SimpleNamespace(
        ids=ids,
        target=target,
        density=density,
        features={replay.FEATURE: matrix},
        folds=folds,
        families=families,
    )
    with threadpool_limits(limits=1):
        actual, receipts = replay.fit(data, "cpu")
        gram = matrix @ matrix.T
        expected = {arm: np.full(len(target), np.nan) for arm in replay.ARMS}
        for _, fit, held in replay.e492.cross_validation(
            np.arange(len(target)), folds, families, target
        ):
            cross = np.full(len(target), np.nan)
            for _, train, assess in replay.e492.cross_validation(
                fit, folds, families, target
            ):
                cross[assess] = replay.e492.base_scores(
                    replay.FEATURE, matrix, gram, target, train, assess
                )
            held_score = replay.e492.base_scores(
                replay.FEATURE, matrix, gram, target, fit, held
            )
            train = np.column_stack((np.ones(len(fit)), cross[fit]))
            assess = np.column_stack((np.ones(len(held)), held_score))
            for arm in replay.ARMS:
                if arm == replay.CANDIDATE:
                    train = np.column_stack((train, np.log1p(density[fit])))
                    assess = np.column_stack((assess, np.log1p(density[held])))
                expected[arm][held] = (
                    assess @ np.linalg.lstsq(train, target[fit], rcond=None)[0]
                )
    for arm in replay.ARMS:
        np.testing.assert_allclose(actual[arm], expected[arm], rtol=0, atol=1e-10)
    assert len(receipts) == 5
    assert receipts[0]["fit_rows"] == 95
    report = replay.summarize(data, actual)
    assert all(row["matched_answers"] == 55 for row in report["metrics"].values())
