import csv
import io
import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from scripts.ml import assemble_e492_train_inputs as binder
from scripts.ml import fit_e498_l1_cm5_feature_fusion as worker


@pytest.fixture
def training():
    n = 60
    index = np.arange(n)
    rng = np.random.default_rng(498)
    features = (rng.normal(size=(n, 6)), rng.normal(size=(n, 8)))
    target = np.where(index % 2, 1, -1) * rng.uniform(0.1, 0.9, n)
    folds = 1 + index // 12
    records = np.asarray([f"2025/{i:04d}-1" for i in index])
    records[18] = "2025/0002-2"
    records[38] = "2025/0002-3"
    family = np.array([worker.canonical_family(s) for s in records])
    return features, target, folds, records, family


def reference_prediction(features, target, fit, held, w):
    x_train, x_held = [], []
    for data, weight in zip(features, (1 - w, w), strict=True):
        mean = data[fit].mean(axis=0)
        center = data[fit] - mean
        scaling = np.sqrt(weight) / np.sqrt(np.square(center).sum() / len(fit))
        x_train.append(center * scaling)
        x_held.append((data[held] - mean) * scaling)
    x_train, x_held = np.column_stack(x_train), np.column_stack(x_held)
    intercept = target[fit].mean()
    weights = np.linalg.solve(
        x_train.T @ x_train + np.eye(x_train.shape[1]),
        x_train.T @ (target[fit] - intercept),
    )
    return x_held @ weights + intercept


def test_nested_features_match_independent_primal(training):
    features, target, folds, _, family = training
    actual, ledger, parity = worker.nested_oof(features, target, folds, family)
    assert tuple(actual) == worker.ARMS
    assert max(parity.values()) < 2e-14
    assert [row["outer_family_purged_rows"] for row in ledger] == [2, 2, 0, 2, 0]
    for row in ledger:
        outer = row["outer_fold"]
        held = np.flatnonzero(folds == outer)
        fit = np.flatnonzero(~np.isin(family, family[held]))
        inner_scores = np.full((len(target), len(worker.VIRCHOW_WEIGHTS)), np.nan)
        for inner in sorted(set(folds[fit])):
            inner_held = fit[folds[fit] == inner]
            inner_fit = fit[~np.isin(family[fit], family[inner_held])]
            for col, weight in enumerate(worker.VIRCHOW_WEIGHTS):
                inner_scores[inner_held, col] = reference_prediction(
                    features, target, inner_fit, inner_held, weight
                )
        aucs = np.asarray(
            [roc_auc_score(target[fit] >= 0, col) for col in inner_scores[fit].T]
        )
        chosen = next(
            w
            for w, auc in zip(worker.VIRCHOW_WEIGHTS, aucs, strict=True)
            if auc == aucs.max()
        )
        assert row["selected_virchow_weight"] == chosen
        np.testing.assert_allclose(
            aucs,
            [row[f"inner_auroc_w_{w:.2f}"] for w in worker.VIRCHOW_WEIGHTS],
            rtol=0,
            atol=1e-14,
        )
        for arm, w in zip(worker.ARMS, (0.0, chosen, 0.50, 1.0), strict=True):
            expected = reference_prediction(features, target, fit, held, w)
            np.testing.assert_allclose(actual[arm][held], expected, rtol=0, atol=2e-14)


def test_held_family_target_perturbation_preserves_weight_and_every_held_score(
    training,
):
    features, target, folds, _, family = training
    before, ledger, _ = worker.nested_oof(features, target, folds, family)
    for outer in range(1, 6):
        held = folds == outer
        related = np.isin(family, family[held])
        changed_target = target.copy()
        changed_target[related] *= 19
        after, new_ledger, _ = worker.nested_oof(
            features, changed_target, folds, family
        )
        assert new_ledger[outer - 1] == ledger[outer - 1]
        for arm in worker.ARMS:
            np.testing.assert_array_equal(after[arm][held], before[arm][held])
            assert (after[arm][~related] != before[arm][~related]).any()


def test_ties_prefer_smaller_virchow_and_paired_interval(training):
    features, target, folds, _, family = training
    identical = np.tile(target[:, None], (1, len(worker.VIRCHOW_WEIGHTS)))
    inverted = identical.copy()
    inverted[:, :2] *= -1
    assert worker.select_weight(identical, target)[0] == 0
    assert worker.select_weight(inverted, target)[0] == 0.25
    scores, _, _ = worker.nested_oof(features, target, folds, family)
    metrics, paired = worker.summarize(target, family, scores, draws_count=31)
    assert len(metrics) == 4
    primary, *others = paired
    assert (primary["priority"], primary["arm"], primary["reference"]) == (
        "primary",
        worker.MIXTURE,
        worker.H1,
    )
    assert all(r["priority"] == "secondary" for r in others)
    draws = worker.stratified_record_draws(target >= 0, family, 31, worker.SEED)
    expected_ci = np.quantile(
        [
            roc_auc_score(target[i] >= 0, scores[worker.MIXTURE][i])
            - roc_auc_score(target[i] >= 0, scores[worker.H1][i])
            for i in draws
        ],
        (0.025, 0.975),
    )
    np.testing.assert_allclose(
        [primary["delta_auroc_ci_low"], primary["delta_auroc_ci_high"]],
        expected_ci,
        atol=2e-14,
        rtol=0,
    )


def test_source_loader_reads_only_interleaved_training_features(
    training, tmp_path, monkeypatch
):
    _, target, folds, records, family = training
    n = len(target)
    train_id = np.asarray([f"synthetic_{i:03d}" for i in range(n)])
    development = [("synthetic_archive0", "val", "2022/91-1", 0, np.nan)]
    development.extend(
        (sid, "train", record, int(fold), y)
        for sid, record, fold, y in zip(train_id, records, folds, target, strict=True)
    )
    development.insert(24, ("synthetic_archive1", "val", "2022/92-1", 0, np.nan))
    ids, splits, all_records, all_folds, y = [
        np.asarray(c) for c in zip(*development, strict=True)
    ]
    n_dev = len(ids)
    seed = np.arange(n_dev, dtype=np.float32)
    v2, h1 = (
        np.broadcast_to(
            np.where(splits == "train", seed, np.float32(np.nan))[:, None],
            (n_dev, width),
        ).copy()
        for width in (2560, 1536)
    )
    archive_path = tmp_path / "pooled.npz"
    np.savez(
        archive_path,
        slide_ids=ids,
        splits=splits,
        records=all_records,
        folds=all_folds,
        counts=np.ones(n_dev, dtype=np.int64),
        virchow2=v2,
        h_optimus_1=h1,
    )
    roster = tmp_path / "roster.csv"
    with roster.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["slide_id", "split", "record_num", "fold"])
        w.writerows(zip(ids, splits, all_records, all_folds, strict=True))
    mapping = tmp_path / "mapping.csv"
    with mapping.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["path", "split", "record_num", "mammaprint_index"])
        w.writerows(
            (f"{sid}.mrxs", split, r, value if split == "train" else "NOT A LABEL")
            for sid, split, r, value in zip(ids, splits, all_records, y, strict=True)
        )

    def pin(path):
        return {"path": str(path), "sha256": worker.file_digest(path)}

    receipt = tmp_path / "pool-manifest.json"
    receipt.write_text(
        json.dumps(
            {
                "group": "cm5",
                "coordinate_match": "exact_set",
                "coordinate_set_sha256": "1" * 64,
                "pooled_sha256": pin(archive_path)["sha256"],
                "roster_sha256": pin(roster)["sha256"],
                "split_counts": {"train": n, "val": n_dev - n},
                "dimensions": {"virchow2": 2560, "h_optimus_1": 1536},
                "tiles_by_split": {"train": n},
            }
        )
    )
    target_npy = io.BytesIO()
    np.lib.format.write_array(target_npy, target, version=(1, 0), allow_pickle=False)
    lock = tmp_path / "source.json"
    lock.write_text(
        json.dumps(
            {
                "original_roster_sha256": pin(roster)["sha256"],
                "original_mapping_sha256": pin(mapping)["sha256"],
                "e90_cm5_manifest_sha256": pin(receipt)["sha256"],
                "e90_cm5_pool_sha256": pin(archive_path)["sha256"],
                "e90_cm5_coordinate_set_sha256": "1" * 64,
                "training_rows": n,
                "normalized_family_count": len(set(family)),
                "canonical_training_order_sha256": worker.canonical_sha(
                    train_id.tolist()
                ),
                "canonical_raw_records_sha256": worker.canonical_sha(records.tolist()),
                "canonical_family_order_sha256": worker.canonical_sha(family.tolist()),
                "canonical_folds_sha256": worker.array_digest(folds),
                "e130_training_targets_npy_sha256": worker.digest_bytes(
                    target_npy.getvalue()
                ),
            }
        )
    )
    monkeypatch.setattr(worker, "SOURCE_LOCK", lock)
    monkeypatch.setattr(worker, "LOCK_SHA", pin(lock)["sha256"])
    monkeypatch.setattr(binder, "DEVELOPMENT", n_dev)
    monkeypatch.setattr(binder, "TRAIN", n)
    monkeypatch.setattr(binder, "ROSTER_SHA", pin(roster)["sha256"])
    config = {
        "reference_roster": pin(roster),
        "data_mapping": pin(mapping),
        "cm5_pool": {"pool": pin(archive_path), "pool_manifest": pin(receipt)},
    }
    output_ids, output_family, output_folds, output_target, output_features = (
        worker.load_training(config)
    )
    np.testing.assert_array_equal(output_ids, train_id)
    np.testing.assert_array_equal(output_family, family)
    np.testing.assert_array_equal(output_folds, folds)
    np.testing.assert_array_equal(output_target, target)
    np.testing.assert_array_equal(output_features[0], h1[splits == "train"])
    np.testing.assert_array_equal(output_features[1], v2[splits == "train"])
