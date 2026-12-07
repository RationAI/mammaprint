import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from scripts.ml import compare_h1_compact_mitosis as compact
from scripts.ml import run_e492_nested_optimus_mitosis as worker


@pytest.fixture
def training():
    rng = np.random.default_rng(42)
    n = 60
    index = np.arange(n)
    fold = index // 12 + 1
    year = 2023 + index % 4
    records = np.array([f"{yr}/{i:04d}-1" for i, yr in zip(index, year, strict=True)])
    records[18] = "2025/0002-2"
    records[38] = "2025/0002-3"
    arrays = {
        "ids": np.array([f"synthetic_{i:03d}" for i in index]),
        "records": records,
        "folds": fold,
        "target": rng.uniform(0.1, 0.9, n) * np.where(index % 2, 1, -1),
        "format": np.where(index % 3, "mrxs", "tiff"),
        "years": year,
        "density": rng.gamma(3, 0.2, n),
        "l2": rng.normal(size=(n, 8)).astype(np.float32),
        "l1_virchow2": rng.normal(size=(n, 7)).astype(np.float32),
        "l1_optimus_1": rng.normal(size=(n, 5)).astype(np.float32),
    }
    return arrays


def reference_base(x, target, train, held, *, normalized):
    center = x[train].mean(axis=0)
    centered = x[train] - center
    held_x = x[held] - center
    alpha = 100.0
    if normalized:
        scale = np.linalg.norm(centered) / np.sqrt(len(centered))
        centered /= scale
        held_x /= scale
        alpha = 1.0
    mean = target[train].mean()
    weights = np.linalg.solve(
        centered.T @ centered + alpha * np.eye(x.shape[1]),
        centered.T @ (target[train] - mean),
    )
    return held_x @ weights + mean


def test_nested_predictions_match_independent_primal(training):
    data = worker.training_arrays(training, production=False)
    actual, ledger = worker.fit_nested_optimus_mitosis(data)
    assert tuple(actual) == worker.ARMS
    assert len(ledger) == 20
    assert [row["outer_purged_rows"] for row in ledger[::4]] == [2, 2, 0, 2, 0]
    for outer in range(1, 6):
        held = np.flatnonzero(data.folds == outer)
        excluded = set(data.families[held])
        train = np.array(
            [i for i in range(len(data.ids)) if data.families[i] not in excluded]
        )
        format_levels = sorted(set(data.formats[train]))[1:]
        year_levels = sorted(set(data.years[train]))[1:]

        def nuisance(
            score, indices, format_levels=format_levels, year_levels=year_levels
        ):
            return np.column_stack(
                [np.ones(len(indices)), score]
                + [data.formats[indices] == lev for lev in format_levels]
                + [data.years[indices] == lev for lev in year_levels]
            )

        for key, arm in worker.STACKS.items():
            x = data.features[key].astype(float)
            normalized = key != "l2"
            held_score = reference_base(
                x, data.target, train, held, normalized=normalized
            )
            if not normalized:
                np.testing.assert_allclose(
                    actual[worker.INCUMBENT][held], held_score, rtol=0, atol=3e-13
                )
            inner = np.full(len(data.ids), np.nan)
            for fold in sorted(set(data.folds[train])):
                inner_held = train[data.folds[train] == fold]
                inner_families = set(data.families[inner_held])
                inner_fit = np.array(
                    [i for i in train if data.families[i] not in inner_families]
                )
                inner[inner_held] = reference_base(
                    x, data.target, inner_fit, inner_held, normalized=normalized
                )
            train_x = nuisance(inner[train], train)
            held_x = nuisance(held_score, held)
            for suffix in ("", "_mitosis"):
                if suffix:
                    train_x = np.column_stack((train_x, np.log1p(data.density[train])))
                    held_x = np.column_stack((held_x, np.log1p(data.density[held])))
                beta = np.linalg.solve(
                    train_x.T @ train_x, train_x.T @ data.target[train]
                )
                np.testing.assert_allclose(
                    actual[arm + suffix][held], held_x @ beta, rtol=0, atol=3e-13
                )


def test_held_family_labels_do_not_change_any_outer_prediction(training):
    data = worker.training_arrays(training, production=False)
    expected, _ = worker.fit_nested_optimus_mitosis(data)
    for fold in range(1, 6):
        held = data.folds == fold
        all_held_family = np.isin(data.families, data.families[held])
        target = data.target.copy()
        target[all_held_family] *= 21
        changed, _ = worker.fit_nested_optimus_mitosis(replace(data, target=target))
        for arm in worker.ARMS:
            np.testing.assert_array_equal(changed[arm][held], expected[arm][held])
            assert (
                changed[arm][~all_held_family] != expected[arm][~all_held_family]
            ).any()


def test_compact_mitosis_preserves_baseline_and_rejects_outer_rows(training):
    data = worker.training_arrays(training, production=False)
    n = len(data.ids)
    rng = np.random.default_rng(16)
    inner_scores = np.full((5, n), np.nan)
    outer_scores = rng.normal(size=n)
    for fold, fit, _ in worker.cross_validation(
        np.arange(n), data.folds, data.families, data.target
    ):
        inner_scores[fold - 1, fit] = rng.normal(size=len(fit))
    result = compact.fit(data, inner_scores, outer_scores)
    reference, _ = worker.fit_nested_optimus_mitosis(data)
    np.testing.assert_array_equal(result["mean"], reference[worker.OPTIMUS])
    np.testing.assert_array_equal(
        result["mean_density"], reference[worker.OPTIMUS + "_mitosis"]
    )
    inner_scores[0, data.folds == 1] = 0
    with pytest.raises(ValueError, match="outer-fit rows"):
        compact.fit(data, inner_scores, outer_scores)


def test_fixed_risk_and_paired_interaction_use_same_seven_arms(training):
    data = worker.training_arrays(training, production=False)
    predictions, _ = worker.fit_nested_optimus_mitosis(data)
    metrics, paired = worker.comparison_metrics(
        data.target, data.families, predictions, draws_count=31
    )
    risk = worker.risk_coverage(data.target, predictions)
    assert len(metrics) == 7
    assert len(risk) == 7 * len(worker.THRESHOLDS)
    assert {row["threshold"] for row in risk} == set(worker.THRESHOLDS)
    assert all(row["coverage"] == 1 for row in risk if row["threshold"] == 0)
    assert sum(row["priority"] == "primary" for row in paired) == 2
    primary = paired[0]
    observed_sign = data.target >= 0
    draws = worker.stratified_record_draws(
        observed_sign, data.families, 31, worker.SEED
    )
    expected_ci = np.quantile(
        [
            roc_auc_score(observed_sign[i], predictions[primary["candidate"]][i])
            - roc_auc_score(observed_sign[i], predictions[primary["baseline"]][i])
            for i in draws
        ],
        (0.025, 0.975),
    )
    np.testing.assert_allclose(
        (primary["delta_auroc_ci_low"], primary["delta_auroc_ci_high"]),
        expected_ci,
        atol=1e-14,
        rtol=0,
    )
    for metric in ("auroc", "index_mae"):
        inc = {
            row["candidate"]: row[f"delta_{metric}"]
            for row in paired
            if row["contrast"] == "difference"
            and row["candidate"] == row["baseline"] + "_mitosis"
        }
        assert paired[-1][f"delta_{metric}"] == pytest.approx(
            inc[worker.OPTIMUS + "_mitosis"] - inc[worker.VIRCHOW + "_mitosis"]
        )


def test_training_rejects_nonfinite_density(training):
    training["density"][0] = np.nan
    with pytest.raises(ValueError, match="metadata"):
        worker.training_arrays(training, production=False)


def test_hash_bound_training_handoff_and_terminal_receipt(
    training, tmp_path, monkeypatch
):
    monkeypatch.setattr(worker, "TRAIN_ROWS", len(training["ids"]))
    monkeypatch.setattr(
        worker, "WIDTHS", {key: training[key].shape[1] for key in worker.WIDTHS}
    )
    parity = {"synthetic": True}
    monkeypatch.setattr(worker, "verify_incumbent", lambda ids, score: parity)
    arrays = tmp_path / "inputs.npz"
    receipt = tmp_path / "manifest.json"
    config = tmp_path / "config.json"
    np.savez(arrays, **training)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = {
        "experiment": "E492",
        "schema_version": 1,
        "scope": "train_only",
        "training_rows": len(training["ids"]),
        "canonical_training_order_sha256": worker.canonical_sha(
            training["ids"].tolist()
        ),
        "inputs_npz_sha256": digest(arrays),
        "source_lock_sha256": "0" * 64,
        "arrays": {
            key: {
                "shape": list(value.shape),
                "dtype": value.dtype.str,
                "sha256": hashlib.sha256(np.ascontiguousarray(value)).hexdigest(),
            }
            for key, value in training.items()
        },
    }

    def pin_config():
        receipt.write_text(json.dumps(manifest))
        config.write_text(
            json.dumps(
                {
                    "inputs": {"path": str(arrays), "sha256": digest(arrays)},
                    "inputs_manifest": {
                        "path": str(receipt),
                        "sha256": digest(receipt),
                    },
                }
            )
        )

    pin_config()
    out = tmp_path / "output"
    worker.run(config, out, threads=1)
    result = json.loads((out / "manifest.json").read_bytes())
    assert result["historical_incumbent_parity"] == parity
    assert result["scope"] == "train_oof"
    assert result["archive_inputs"] == result["test_inputs"] == []
    assert result["inputs_manifest_sha256"] == digest(receipt)
    assert set(result["artifacts"]) == {
        "metrics.csv",
        "contrasts.csv",
        "risk-coverage.csv",
        "folds.csv",
        "predictions.private.npz",
    }
    assert all(digest(out / name) == sha for name, sha in result["artifacts"].items())

    manifest["arrays"]["density"]["sha256"] = "0" * 64
    pin_config()
    with pytest.raises(ValueError, match="identity differs"):
        worker.run(config, tmp_path / "corrupt", threads=1)
    assert not (tmp_path / "corrupt").exists()
