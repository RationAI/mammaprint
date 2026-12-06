"""Verify the baseline-only option leaves the five-arm E180 fit unchanged."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.ml import e147_cluster_feature_contract as contract
from scripts.ml import fit_e180_tissue_membership_oof as fit
from scripts.ml import preflight_e278_tissue_membership_oof as preflight
from tests import test_e147_cluster_conditional_ridge as fixture_lib


def test_original_arm_preflight_matches_the_production_fit_path():
    data, target, _occupancy, _residuals = fixture_lib.fixture()
    plan = contract.lock_contents(data, contract.compile_partitions(data))
    means = np.stack([data.mean + np.float32(i / 10) for i in range(len(fit.ARMS))])
    with threadpool_limits(limits=1, user_api="blas"):
        full, all_folds = fit.grouped_heads(
            means, target, data.folds, data.families, plan
        )
        reference, folds = fit.grouped_heads(
            means[:1],
            target,
            data.folds,
            data.families,
            plan,
            arms=(fit.ARMS[0],),
        )
    np.testing.assert_array_equal(full[0], reference[0])
    assert len(folds) == len(all_folds) == 5
    for single, full_fold in zip(folds, all_folds, strict=True):
        assert single["fit_rows"] == full_fold["fit_rows"]
        assert single["family_overlap"] == full_fold["family_overlap"] == 0
        key = "primal_max_absolute_difference_by_arm"
        assert single[key] == {fit.ARMS[0]: full_fold[key][fit.ARMS[0]]}
        assert set(full_fold[key]) == set(fit.ARMS)
    with pytest.raises(ValueError, match="distinct original membership arms"):
        fit.grouped_heads(
            means[:2],
            target,
            data.folds,
            data.families,
            plan,
            arms=(fit.ARMS[0], fit.ARMS[0]),
        )


def test_private_compact_review_rejects_bad_modes_and_unreviewed_bytes(tmp_path):
    wrong = tmp_path / "fake-compact-job.json"
    wrong.write_text("{}\n")
    wrong.chmod(0o644)
    with pytest.raises(ValueError, match="owner-only mode 0600"):
        preflight.verify_transport(wrong, {}, None)
    wrong.chmod(0o600)
    with pytest.raises(ValueError, match="Unexpected protected manifest"):
        preflight.verify_transport(wrong, {}, None)
