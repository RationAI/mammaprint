"""Exercise the complete nested fit contract with fabricated cluster features."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from scipy.linalg import solve

from preprocessing.slide_statistics import file_digest
from scripts.ml import fit_e147_cluster_conditional_ridge as worker


def fixture():
    rng = np.random.default_rng(103)
    n = 50
    folds = np.repeat(worker.FOLDS, n // len(worker.FOLDS))
    families = np.array([f"family{i:02}" for i in range(n)])
    families[10], families[33] = families[0], families[14]
    data = worker.Training(
        np.array([f"slide{i:02}" for i in range(n)]),
        families,
        folds,
        rng.normal(size=(n, 3)).astype(np.float32),
        np.full(n, 16, dtype=np.int64),
    )
    target = np.tile([-0.5, 0.6, -0.3, 0.2, 0.4], 10) + rng.normal(0, 0.04, n)
    occupancy = np.full((n, 8), 0.125)
    occupancy[:9] = np.r_[np.full(4, 0.25), np.zeros(4)]
    blocks = {}
    for name in worker.compile_partitions(data):
        residual = rng.normal(size=(n, 8, 3))
        residual[:, 0, 1] += 3 * target
        present = occupancy > 0
        residual[~present] = 0
        residual -= (
            present[:, :, None]
            * (residual.sum(axis=1) / present.sum(axis=1)[:, None])[:, None, :]
        )
        blocks[name] = residual
    return data, target, occupancy, blocks


def oracle(data, target, blocks, outer):
    folds, families = data.folds, data.families
    outer_rows = np.flatnonzero(folds == outer)
    outer_fit = np.flatnonzero(~np.isin(families, families[outer_rows]))
    values, selected = {}, {}

    def predict(keys, arm, fit, held, alpha):
        mean = data.mean.astype(np.float64)
        centered = mean - mean[fit].mean(axis=0)
        if arm == worker.CLUSTERS:
            key = f"o{keys[0]}" + (f"_i{keys[1]}" if len(keys) == 2 else "")
            res = blocks[key].reshape(len(families), -1)
            dev = res - res[fit].mean(axis=0)
            scale = np.linalg.norm(centered[fit]) / np.linalg.norm(dev[fit])
            centered = np.column_stack((centered, dev * scale))
        a = centered[fit]
        y = target[fit]
        bias = y.mean()
        beta = solve(
            a.T @ a + np.eye(a.shape[1]) * alpha, a.T @ (y - bias), assume_a="pos"
        )
        return centered[held] @ beta + bias

    for arm in (worker.BASELINE, worker.CLUSTERS):
        loss = dict.fromkeys(worker.ALPHAS, 0.0)
        for inner in worker.FOLDS:
            if inner == outer:
                continue
            validation = outer_fit[folds[outer_fit] == inner]
            excluded = np.isin(folds, [outer, inner])
            train = np.flatnonzero(~np.isin(families, families[excluded]))
            for alpha in worker.ALPHAS:
                p = predict(
                    tuple(sorted((outer, inner))), arm, train, validation, alpha
                )
                loss[alpha] += abs(p - target[validation]).sum()
        alpha = min(worker.ALPHAS, key=lambda a: (loss[a], -a))
        values[arm] = predict((outer,), arm, outer_fit, outer_rows, alpha)
        selected[arm] = alpha
    return values, selected


def test_complete_nested_fit_matches_independent_primal_with_manifest(tmp_path):
    data, target, occupancy, blocks = fixture()
    partitions = worker.compile_partitions(data)
    assert len(partitions) == 15
    summary = worker.lock_contents(data, partitions)
    lock = tmp_path / "partition-lock.json"
    worker.write_json(lock, summary)
    manifest = {
        k: summary[k]
        for k in (
            "schema_version",
            "scope",
            "roster_sha256",
            "reference_pool_sha256",
            "dictionary_names",
        )
    }
    manifest["partition_lock_sha256"] = file_digest(lock)
    manifest["dictionaries"] = {}
    for name, residual in blocks.items():
        p = tmp_path / f"{name}.npz"
        np.savez(
            p,
            slide_ids=data.slide_ids,
            counts=data.counts,
            mean=data.mean,
            occupancy=occupancy,
            residuals=residual,
        )
        manifest["dictionaries"][name] = {
            "file": p.name,
            "sha256": file_digest(p),
            "allowed_families_sha256": summary["dictionaries"][name][
                "allowed_families_sha256"
            ],
        }
        part = partitions[name]
        assert not set(data.families[part.fit]) & set(data.families[part.held])
    ms = tmp_path / "manifest.json"
    worker.write_json(ms, manifest)
    assert (
        worker.check_feature_manifest(ms, file_digest(ms), summary, file_digest(lock))
        == manifest
    )

    ordered_reads = []

    def grams(name):
        ordered_reads.append(name)
        return worker.get_cluster_gram(tmp_path, manifest, name, data)

    x = data.mean.astype(np.float64)
    scores, details = worker.nested_fit(data, target, partitions, x @ x.T, grams)
    assert len(ordered_reads) == 15 and set(ordered_reads) == set(partitions)
    for outer in worker.FOLDS:
        expected, chosen = oracle(data, target, blocks, outer)
        for arm in (worker.BASELINE, worker.CLUSTERS):
            assert details[outer]["arms"][arm]["alpha"] == chosen[arm]
            np.testing.assert_allclose(
                scores[arm][data.folds == outer], expected[arm], rtol=0, atol=1e-12
            )
    assert worker.choose_alpha([1.0] * len(worker.ALPHAS)) == 1000
    summary = worker.compare(target, data.families, scores)
    assert len(summary["paired"]["auroc"]["paired_percentile_95"]) == 2

    broken = json.loads(ms.read_bytes())
    broken["dictionaries"]["o1"]["allowed_families_sha256"] = "0" * 64
    tampered = tmp_path / "wrong-lock.json"
    worker.write_json(tampered, broken)
    with TestCase().assertRaisesRegex(ValueError, "allowed family"):
        worker.check_feature_manifest(
            tampered,
            file_digest(tampered),
            worker.lock_contents(data, partitions),
            file_digest(lock),
        )
    with TestCase().assertRaisesRegex(ValueError, "preserve the exact slide order"):
        wrong_means = worker.Training(
            data.slide_ids, data.families, data.folds, data.mean + 10, data.counts
        )
        worker.get_cluster_gram(tmp_path, manifest, "o1", wrong_means)


def test_outer_holdout_family_labels_and_features_cannot_tune_or_fit():
    data, target, _, blocks = fixture()
    parts = worker.compile_partitions(data)

    def nested(data, target, blocks):
        x = data.mean.astype(np.float64)

        def grams(name):
            residual = blocks[name].reshape(len(data.folds), -1)
            return residual @ residual.T

        return worker.nested_fit(data, target, parts, x @ x.T, grams)

    scores, details = nested(data, target, blocks)
    for fold in worker.FOLDS:
        held = parts[f"o{fold}"].held
        affected = np.isin(data.families, data.families[held])
        perturbed_y = target.copy()
        perturbed_y[affected] = 2 - 3 * perturbed_y[affected]
        changed_scores, changed_details = nested(data, perturbed_y, blocks)
        assert details[fold] == changed_details[fold]
        for arm in scores:
            np.testing.assert_array_equal(scores[arm][held], changed_scores[arm][held])
        means = data.mean.copy()
        means[affected] -= 50
        changed_data = worker.Training(
            data.slide_ids, data.families, data.folds, means, data.counts
        )
        altered = {name: values.copy() for name, values in blocks.items()}
        for values in altered.values():
            values[affected] *= 3
        moved_scores, moved_details = nested(changed_data, target, altered)
        assert details[fold] == moved_details[fold]
        for arm in scores:
            assert np.max(abs(moved_scores[arm][held] - scores[arm][held])) > 1e-5


if __name__ == "__main__":
    with TemporaryDirectory() as temporary:
        test_complete_nested_fit_matches_independent_primal_with_manifest(
            Path(temporary)
        )
    test_outer_holdout_family_labels_and_features_cannot_tune_or_fit()
    print("E147 synthetic nested fit and held-family checks passed")
