import numpy as np
import pyarrow as pa
import pytest

from scripts.ml import run_e564_residual90_cutoff_transfer as transfer


def bag(x, features, **scores):
    return pa.table(
        {
            "x": x,
            "y": [0] * len(x),
            "embedding": pa.array([[f] for f in features], type=pa.list_(pa.float32())),
            **scores,
        }
    )


def test_identical_masks_after_reordering_and_strict_cutoffs(monkeypatch):
    monkeypatch.setattr(transfer, "WIDTHS", {"h_optimus_1": 1, "virchow2": 1})
    h1 = bag([448, 224, 0, 672], [3, 2, 1, 4])
    v2 = bag(
        [0, 448, 224, 672],
        [10, 30, 20, 40],
        epithelium_overlap=[0.99, 0.95, 0.99, 0.97],
        cancer_overlap=[0.85, 0.97, 0.99, 0.84],
    )
    pooled, counts = transfer.pool_slide(h1, v2, "fixture")
    assert counts.tolist() == [4, 2, 1, 1]
    np.testing.assert_array_equal(pooled["h1_residual90"][:3, 0], [2.5, 2.5, 2])
    np.testing.assert_array_equal(pooled["virchow2_residual90"][:3, 0], [25, 25, 20])
    np.testing.assert_array_equal(
        pooled["h1_residual90"] * 10, pooled["virchow2_residual90"]
    )
    with pytest.raises(ValueError, match="different tile coordinates"):
        transfer.pool_slide(bag([0, 224, 448, 896], [1, 2, 3, 4]), v2, "fixture")


def test_covered_only_fit_and_same_partition_fallback(monkeypatch):
    calls = []

    def ridge_scores(gram, target, fit, held):
        calls.append((fit.tolist(), held.tolist()))
        return gram[held]

    monkeypatch.setattr(transfer, "ridge_scores", ridge_scores)
    grams = np.array([[0, 0, 0, 2, 4], *([[0, 0, 0, 6, 8]] * 3)])
    counts = np.array(
        [[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]]
    )
    result = transfer.predict_partition(
        grams, counts, np.zeros(5), np.array([0, 1, 2]), np.array([3, 4])
    )
    assert calls == [([0, 1, 2], [3, 4]), *([([0, 1], [3])] * 3)]
    np.testing.assert_array_equal(result[transfer.AND], [6, 4])
    np.testing.assert_array_equal(result[transfer.BLEND], [4, 4])
