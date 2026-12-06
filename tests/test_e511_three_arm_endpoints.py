import numpy as np

from scripts.ml import evaluate_e511_three_arm_endpoints as worker


def test_zero_discordances_do_not_claim_nonincrease():
    target = np.full(246, -0.5)
    scores = np.full(246, -0.4)
    result = worker.strong_high_risk_guard(target, scores, scores)

    assert result["delta_miss_rate"] == 0
    assert result["one_sided_95_upper"] > 0
    assert result["passes"] is False


def test_high_risk_guard_counts_direction_with_the_frozen_zero_convention():
    target = np.array([-0.50, -0.30, -0.25, 0.1])
    baseline = np.array([-0.2, 0.0, -0.4, 0.2])
    candidate = np.array([0.0, -0.1, 0.4, -0.2])
    result = worker.strong_high_risk_guard(target, candidate, baseline)

    assert result["strong_high_risk_patients"] == 2
    assert result["introduced"] == result["corrected"] == 1
    assert result["passes"] is False


def test_fixed_coverage_ties_depend_on_case_key_and_not_row_order():
    ids = np.array(["a", "b", "c", "d", "e", "f", "g"])
    scores = np.array([0.1, -0.1, 0.1, -0.1, 0.1, -0.1, 0.1])
    selected = worker.fixed_coverage_mask(scores, ids)
    shuffled = np.array([6, 4, 2, 0, 5, 3, 1])
    selected_shuffled = worker.fixed_coverage_mask(scores[shuffled], ids[shuffled])

    assert int(selected.sum()) == 3
    assert set(ids[selected]) == set(ids[shuffled][selected_shuffled])
