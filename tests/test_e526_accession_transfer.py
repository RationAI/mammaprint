import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.ml import run_e526_accession_transfer as worker
from scripts.ml.run_e492_nested_optimus_mitosis import Training


def fixture():
    rng = np.random.default_rng(42)
    n = 120
    families = np.array([f"family-{i:03d}" for i in range(n)])
    families[2] = families[81]
    target = np.tile([-0.5, 0.6, 0.2, -0.1, 0.0], n // 5)
    # Mix signs within every original fold after allocating by accession year.
    folds = (np.arange(n) // 5) % 5 + 1
    return Training(
        ids=np.array([f"synthetic-slide-{i:03d}" for i in range(n)]),
        families=families,
        folds=folds,
        target=target,
        formats=np.tile(["mrxs", "tiff"], n // 2),
        years=np.repeat([2023, 2024, 2025, 2026], [40, 40, 30, 10]),
        density=rng.uniform(0, 3, n),
        features={
            name: rng.normal(size=(n, 6)).astype(np.float32)
            for name in ("l2", worker.H1_KEY)
        },
    )


def test_complete_assessment_and_family_purged_fit_are_year_locked():
    data = fixture()
    fit, held, receipt = worker.partition(data, production=False)
    assert np.array_equal(held, np.arange(80, 110))
    assert np.array_equal(fit, np.r_[0:2, 3:80])
    assert receipt["family_purged_fit_rows"] == 1
    assert receipt["held"]["exact_zero_rows"] == 6
    assert receipt["matched_answers"] == 13
    assert not set(fit) & set(held)
    assert not set(data.families[fit]) & set(data.families[held])
    reasons = worker.support_gates(receipt)
    assert not any(reasons.values())
    with pytest.raises(ValueError, match="accession-year witness"):
        worker.partition(data)


def test_known_counts_cannot_replace_the_ordered_year_digest():
    data = fixture()
    _, _, receipt = worker.partition(data, production=False)
    years = data.years.copy()
    years[0], years[-1] = years[-1], years[0]
    _, _, reordered = worker.partition(replace(data, years=years), production=False)
    assert reordered["accession_year_counts"] == receipt["accession_year_counts"]
    assert (
        reordered["accession_year_array_sha256"]
        != receipt["accession_year_array_sha256"]
    )


def test_excluded_rows_and_assessment_targets_cannot_change_any_forward_score():
    data = fixture()
    fit, held, _ = worker.partition(data, production=False)
    scores, status = worker.forward_scores(data, fit, held)
    assert status == "measured"
    assert set(scores) == {worker.H1, worker.L2, worker.STACK, worker.DENSITY}
    target, density = data.target.copy(), data.density.copy()
    features = {key: block.copy() for key, block in data.features.items()}
    excluded = ~np.isin(np.arange(len(data.ids)), np.r_[fit, held])
    for block in features.values():
        block[excluded] = np.nan
    target[np.r_[held, np.flatnonzero(excluded)]] = np.nan
    density[excluded] = np.nan
    altered = replace(data, target=target, density=density, features=features)
    control, status = worker.forward_scores(altered, fit, held)
    assert status == "measured"
    for arm in scores:
        np.testing.assert_array_equal(control[arm], scores[arm])


def test_unsupported_secondary_leaves_primary_scores_available():
    data = fixture()
    fit, held, _ = worker.partition(data, production=False)
    altered = replace(data, density=np.zeros_like(data.density))
    scores, status = worker.forward_scores(altered, fit, held)
    assert status == "insufficient_fit_side_stacker_support"
    assert set(scores) == {worker.H1, worker.L2}


def test_training_witness_rejects_reordered_rows(tmp_path, monkeypatch):
    data = fixture()
    locked = tmp_path / "fit-lock.json"
    archive = tmp_path / "e503-training.npz"
    members = {
        key: getattr(data, key) for key in ("families", "folds", "ids", "target")
    }
    scores = np.linspace(-1, 1, len(data.ids))

    def seal():
        np.savez(archive, **members, scores=scores)
        digest = worker.sha256_file(archive)
        monkeypatch.setattr(worker, "E503_TRAINING_SHA", digest)
        locked.write_text(
            json.dumps(
                {
                    "scope": "train_only",
                    "e503_source_manifest_sha256": worker.E503_MANIFEST_SHA,
                    "training_attestation_sha256": digest,
                }
            )
        )
        monkeypatch.setattr(worker, "E508_LOCK_SHA", worker.sha256_file(locked))

    seal()
    np.testing.assert_array_equal(worker.witness_scores(locked, archive, data), scores)
    members["ids"] = members["ids"][::-1]
    seal()
    with pytest.raises(ValueError, match="does not match"):
        worker.witness_scores(locked, archive, data)


def test_exact_coverage_ties_and_primary_gates_ignore_secondary_gain():
    n = 581
    ids = np.array([f"synthetic-{i}" for i in range(n)])
    y = np.array([-1.0, 1.0] * 290 + [1.0])
    result = worker.evaluate(y, ids, ids, {worker.H1: y, worker.L2: -y}, draws_count=20)
    primary = result["contrasts"][f"{worker.H1}_vs_{worker.L2}"]
    assert result["passes_primary"]
    assert primary["matched_coverage"]["strong_high_risk"]["after_misses"] == 0
    for label in (worker.L2, worker.H1):
        assert result["mask_ties"][label] == {
            "absolute_cutoff": 1.0,
            "ties_at_cutoff": n,
            "selected_at_cutoff": 269,
        }
    no_promotion = worker.evaluate(
        y,
        ids,
        ids,
        {worker.H1: -y, worker.L2: y, worker.STACK: -y, worker.DENSITY: y},
        draws_count=20,
    )
    assert not no_promotion["passes_primary"]
    assert not no_promotion["primary_gates"][
        "zero_cutoff_no_net_strong_high_risk_increase"
    ]
    failed = no_promotion["contrasts"][f"{worker.H1}_vs_{worker.L2}"]["zero_cutoff"]
    assert failed["strong_high_risk"]["introduced"] == 290
    assert failed["strong_low_risk"]["introduced"] == 291
