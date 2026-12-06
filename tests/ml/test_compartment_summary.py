import numpy as np
import pytest

from scripts.ml import run_l2_cm5_compartment_summary as worker
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family


def test_summary_join_reorders_rows_and_verifies_shared_pupil():
    e21 = [
        {
            "slide_id": slide,
            "tiles": n,
            "aligned_epi_tiles": n,
            "old_epi_mean_weight": 0.4,
            "old_epi_weight_sd": 0.1,
            "pupil_0_mean_weight": 0.6,
            "pupil_0_weight_sd": 0.2,
        }
        for slide, n in (("z", 4), ("a", 7))
    ]
    e24 = [
        {
            "slide_id": slide,
            "tiles": n,
            "pupil_scored_tiles": n,
            "pupil_0_epi_mean_weight": 0.6 + 1e-14,
            "pupil_0_epi_weight_sd": 0.2,
            "pupil_0_til_mean_weight": til_mean,
            "pupil_0_til_weight_sd": 0.07,
        }
        for slide, n, til_mean in (("a", 7, 0.3), ("z", 4, 0.4))
    ]
    result, drift = worker.join_summaries(e21, e24, ("a", "z"), (7, 4), (0,))
    assert 0 < drift < worker.WEIGHT_TOLERANCE
    np.testing.assert_array_equal(result[:, 0, 4], (0.3, 0.4))
    wrong_pupil = [e24[0] | {"pupil_0_epi_weight_sd": 0.21}, e24[1]]
    with pytest.raises(ValueError, match="disagrees"):
        worker.join_summaries(e21, wrong_pupil, ("a", "z"), (7, 4), (0,))
    with pytest.raises(ValueError, match="counts differ"):
        worker.join_summaries(e21, e24, ("a", "z"), (6, 4), (0,))
    with pytest.raises(ValueError, match="exact slide roster"):
        worker.join_summaries(e21, e24, ("a", "b"), (7, 4), (0,))


def ridge_affine(x, y, held, alpha):
    center = x.mean(axis=0)
    z = x - center
    w = np.linalg.solve(z.T @ z + alpha * np.eye(x.shape[1]), z.T @ (y - y.mean()))
    return (held - center) @ w + y.mean()


def test_nested_meta_uses_only_allowed_families_and_fit_standardization():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(14, 4))
    gram = x @ x.T
    target = rng.normal(size=len(x))
    records = [f"2025/{i}" for i in range(len(x))]
    records[0], records[6] = "2025/0120-1", "2025/120-2"  # An inner overlap.
    records[4], records[13] = "2025/0210-1", "2025/210-2"  # An outer overlap.
    family = np.array([canonical_family(s) for s in records])
    fold_id = np.repeat((1, 2, 3, 4), (4, 4, 4, 2))
    fit, assess = np.arange(12), np.array([12, 13])
    summaries = rng.random(size=(len(x), len(worker.SUMMARY_NAMES)))
    scores, audit, inner = worker.meta_fit(
        x, gram, target, family, fold_id, fit, assess, summaries, summaries[assess]
    )
    assert audit == {"fit_rows": 11, "purged_fit_rows": 1}
    assert [row["purged_fit_rows"] for row in inner] == [1, 1, 0]
    modified = target.copy()
    modified[[4, 12, 13]] += 999
    repeated, _, _ = worker.meta_fit(
        x, gram, modified, family, fold_id, fit, assess, summaries, summaries[assess]
    )
    for arm in scores:
        np.testing.assert_array_equal(scores[arm], repeated[arm])

    permitted = np.delete(fit, 4)
    inner_scores = np.empty(len(permitted))
    held_training = ([0, 1, 2, 3], [5, 6, 7], [8, 9, 10, 11])
    inner_fit = ([5, 7, 8, 9, 10, 11], [1, 2, 3, 8, 9, 10, 11], [0, 1, 2, 3, 5, 6, 7])
    for held_rows, fit_rows in zip(held_training, inner_fit, strict=True):
        inner_scores[np.isin(permitted, held_rows)] = ridge_affine(
            x[fit_rows], target[fit_rows], x[held_rows], worker.ALPHA
        )
    base = ridge_affine(x[permitted], target[permitted], x[assess], worker.ALPHA)
    train_matrix = np.column_stack((inner_scores, summaries[permitted]))
    assess_matrix = np.column_stack((base, summaries[assess]))
    center, sd = train_matrix.mean(axis=0), train_matrix.std(axis=0)
    for arm, cols in worker.ARMS.items():
        expected = ridge_affine(
            ((train_matrix - center) / sd)[:, cols],
            target[permitted],
            ((assess_matrix - center) / sd)[:, cols],
            worker.STAGE_TWO_ALPHA,
        )
        np.testing.assert_allclose(scores[arm], expected, atol=1e-12, rtol=0)
