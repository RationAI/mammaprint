import csv
import json
from stat import S_IMODE

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml import run_l2_cm5_mutils_context as e21
from scripts.ml import run_l2_cm5_mutils_til_context as worker


SEEDS = (11, 12, 13)


def test_conditional_controls_preserve_each_untied_and_tied_bin():
    rng = np.random.default_rng(16)
    xy = np.stack(np.unravel_index(np.arange(23), (5, 5)), axis=-1) * 112
    folds = (2, 5)
    epi = rng.integers(-2, 5, size=(len(xy), len(folds))) / 3.0
    til = np.column_stack((np.linspace(-0.2, 1.2, len(xy)), rng.random(len(xy))))
    weights = worker.tile_weights("fixture", xy, epi, til, folds, SEEDS)
    np.testing.assert_array_equal(weights[:, :, 0], 0.25 + 0.75 * epi.clip(0, 1))
    np.testing.assert_array_equal(weights[:, :, 1], 0.25 + 0.75 * til.clip(0, 1))
    for j in range(len(folds)):
        rank = sorted(range(len(xy)), key=lambda i: (epi[i, j], *xy[i]))
        for rows in np.array_split(rank, 5):
            names = weights[rows, j, 1:]
            expected = np.sort(names[:, 0])
            for candidate in names.T:
                np.testing.assert_array_equal(np.sort(candidate), expected)
    assert (weights[:, :, 2:] != weights[:, :, 1:2]).any(axis=(0, 1)).all()
    assert not np.array_equal(weights[:, :, 2], weights[:, :, 3])
    perm = rng.permutation(len(xy))
    permuted = worker.tile_weights(
        "fixture", xy[perm], epi[perm], til[perm], folds, SEEDS
    )
    np.testing.assert_array_equal(permuted, weights[perm])
    small = worker.tile_weights("few", xy[:4], epi[:4], til[:4], folds, SEEDS)
    np.testing.assert_array_equal(
        small[:, :, 2:], np.repeat(small[:, :, 1:2], 3, axis=2)
    )


def test_one_tile_matrix_matches_independent_weighted_means_and_e21_epi():
    rng = np.random.default_rng(26)
    xy = np.stack(np.unravel_index(np.arange(19), (4, 5)), axis=-1) * 112
    vectors = rng.normal(size=(len(xy), 7)).astype(np.float32)
    epi = (rng.normal(size=(2, 7)) * 0.2, np.array([0.3, 0.5]))
    til = (rng.normal(size=(2, 7)) * 0.2, np.array([0.1, 0.2]))
    folds = (1, 4)
    raw, contrasts, average, _, changed = worker.pool_moments(
        "fixture", xy, vectors, epi, til, folds, SEEDS
    )
    exact_mean = vectors.astype(np.float64).mean(axis=0)
    np.testing.assert_array_equal(raw, exact_mean.astype(np.float32))
    w = worker.tile_weights(
        "fixture",
        xy,
        vectors @ epi[0].T + epi[1],
        vectors @ til[0].T + til[1],
        folds,
        SEEDS,
    )
    np.testing.assert_allclose(average, w.mean(axis=0), rtol=0, atol=1e-15)
    np.testing.assert_array_equal(changed, (w[:, :, 2:] != w[:, :, 1:2]).mean(axis=0))
    for j in range(len(folds)):
        for k in range(w.shape[2]):
            expected = np.average(vectors, weights=w[:, j, k], axis=0) - exact_mean
            np.testing.assert_array_equal(contrasts[j, k], expected.astype(np.float32))
    baseline = e21.pool_moments("fixture", xy, vectors, np.ones(len(xy)), *epi, SEEDS)
    np.testing.assert_array_equal(contrasts[:, 0], baseline[2][:, 0])
    perm = rng.permutation(len(xy))
    permuted = worker.pool_moments(
        "fixture", xy[perm], vectors[perm], epi, til, folds, SEEDS
    )
    for observed, shuffled in zip(
        (raw, contrasts, average, changed), (*permuted[:3], permuted[4]), strict=True
    ):
        np.testing.assert_array_equal(observed, shuffled)


def test_held_rows_and_accession_siblings_do_not_change_scales_or_heads():
    rng = np.random.default_rng(43)
    mean = rng.normal(size=(8, 3))
    names = (worker.EPI, worker.TIL, *(worker.sham_branch(seed) for seed in SEEDS))
    extras = {name: rng.normal(size=(8, 3)).astype(np.float32) for name in names}
    target = np.array([-0.5, 0.3, -0.3, 0.2, 0.4, -0.2, -0.5, 0.2])
    records = ("2025/001-1", "r1", "r2", "r3", "r4", "r5", "2025/1-2", "r7")
    family = np.array([worker.canonical_family(s) for s in records])
    assert family[0] == family[6]
    fit, assess = np.arange(6), np.array([6, 7])
    arms = worker.arm_branches(SEEDS)
    predictions, heads, audit = worker.fit_part(
        mean, extras, target, family, fit, assess, arms
    )
    assert audit["purged_rows"] == 1
    assert audit["training_rows"] == 5
    for arm, branches in arms.items():
        assert heads[f"{arm}_weight"].shape == (3 * (1 + len(branches)),)
        for name in branches:
            branch = extras[name][1:6].astype(np.float64) * heads[f"{name}_scale"]
            variance_ratio = (
                np.var(branch, axis=0).sum() / np.var(mean[1:6], axis=0).sum()
            )
            np.testing.assert_allclose(variance_ratio, 0.25, rtol=0, atol=1e-14)
    e21_predictions, e21_heads, _ = e21.fit_part(
        mean, {worker.EPI: extras[worker.EPI]}, target, family, fit, assess
    )
    for name in e21_predictions:
        np.testing.assert_array_equal(predictions[name], e21_predictions[name])
    for name in e21_heads:
        np.testing.assert_array_equal(heads[name], e21_heads[name])
    withheld = np.r_[0, assess]
    target[withheld] *= -50
    mean[withheld] *= 100
    for feature in extras.values():
        feature[withheld] *= -100
    _, changed, _ = worker.fit_part(mean, extras, target, family, fit, assess, arms)
    for name in heads:
        np.testing.assert_array_equal(heads[name], changed[name])


def test_full_worker_reads_one_bag_and_replays_every_output_and_fold(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(11)
    width, tiles = 5, 12
    slide_ids = [f"synthetic_{i:02}" for i in range(14)]
    splits = np.array(["train"] * 10 + ["val"] * 4)
    records = np.array([f"record_{i:02}" for i in range(14)])
    target = np.tile([-0.3, 0.4], 7)
    fold_ids = np.r_[np.repeat(np.arange(1, 6), 2), np.zeros(4, dtype=int)]
    samples = rng.normal(size=(14, tiles, width)).astype(np.float32)
    means = samples.mean(axis=1, dtype=np.float64).astype(np.float32)
    xy = np.stack(np.unravel_index(np.arange(tiles), (3, 4)), axis=-1) * 112
    dirs = {s: tmp_path / s for s in ("train", "val")}
    for directory in dirs.values():
        directory.mkdir()
    for i, (slide, split) in enumerate(zip(slide_ids, splits, strict=True)):
        pq.write_table(
            pa.table(
                {
                    "x": xy[:, 0],
                    "y": xy[:, 1],
                    "embedding": pa.FixedSizeListArray.from_arrays(
                        pa.array(samples[i].ravel()), width
                    ),
                }
            ),
            dirs[split] / f"{slide}.parquet",
        )

    def lock(p):
        return {"path": str(p), "sha256": file_digest(p)}

    mapping = tmp_path / "mapping.csv"
    roster = tmp_path / "roster.csv"
    cache = tmp_path / "l2.npz"
    epi_file, til_file = tmp_path / "epi.npz", tmp_path / "til.npz"
    frozen = tmp_path / "frozen.npz"
    ranking, archived = tmp_path / "ranking.csv", tmp_path / "predictions.csv"
    weight, bias = worker.ridge(means[:10].astype(float), target[:10])
    predictions = means[10:] @ weight + bias
    worker.write_rows(
        archived,
        [
            {
                "level": level,
                "policy": "cm5",
                "slide_id": slide,
                "record_num": record,
                "target": label,
                "predicted_index": prediction,
            }
            for level in (1, 2)
            for slide, record, label, prediction in zip(
                slide_ids[10:], records[10:], target[10:], predictions, strict=True
            )
        ],
    )
    worker.write_rows(
        ranking,
        [
            {
                "level": level,
                "policy": "cm5",
                "alpha": 100,
                **worker.validation_metrics(target[10:], predictions),
            }
            for level in (1, 2)
        ],
    )
    worker.write_rows(
        mapping,
        [
            {
                "path": f"{slide}.svs",
                "split": split,
                "record_num": record,
                "mammaprint_index": label,
            }
            for slide, split, record, label in zip(
                slide_ids, splits, records, target, strict=True
            )
        ],
    )
    worker.write_rows(
        roster,
        [
            {"slide_id": slide, "split": split, "record_num": record, "fold": fold}
            for slide, split, record, fold in zip(
                slide_ids, splits, records, fold_ids, strict=True
            )
        ],
    )
    np.savez(
        cache,
        slide_ids=slide_ids,
        records=records,
        indices=target,
        splits=splits,
        policy_ids=["cm5"],
        features=means[None],
        counts=np.full((1, 14), tiles),
    )
    for file in (epi_file, til_file):
        pupils = (rng.normal(size=(6, width)) * 0.19).astype(np.float32)
        np.savez(
            file,
            folds=np.arange(6),
            weights=pupils,
            intercepts=np.linspace(0.1, 0.6, 6),
        )
    np.savez(frozen, model_ids=["l2/cm5"], weights=weight[None], intercepts=[bias])
    config = tmp_path / "config.json"
    output = tmp_path / "output"
    config.write_text(
        json.dumps(
            {
                "mapping_path": str(mapping),
                "mapping_sha256": file_digest(mapping),
                "reference_roster": lock(roster),
                "l2_cm5_cache": lock(cache),
                "pupil_heads": lock(epi_file),
                "til_pupil_heads": lock(til_file),
                "frozen_head": lock(frozen),
                "cm5": {"predictions": lock(archived), "ranking": lock(ranking)},
                "counts": [10, 4],
                "embedding_width": width,
                "output_root": str(output),
                "random_seeds": SEEDS,
                "l2_cm5": {
                    split: {
                        "uri": str(directory),
                        "inventory_sha256": digest(
                            worker.Archive.open(str(directory)).files
                        ),
                    }
                    for split, directory in dirs.items()
                },
            }
        )
    )
    read_bag = worker.Archive.table
    opened = []

    def counted_table(self, slide, *args):
        opened.append(slide)
        return read_bag(self, slide, *args)

    monkeypatch.setattr(worker.Archive, "table", counted_table)
    monkeypatch.setattr(worker, "BOOTSTRAP_REPLICATES", 20)
    old_umask = worker.os.umask(0o077)
    try:
        worker.run(config, tmp_path / "scratch", 2)
    finally:
        worker.os.umask(old_umask)
    assert sorted(opened) == slide_ids
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["all_cm5_mean_count_parity"]
    assert manifest["til_pupil_heads_sha256"] == file_digest(til_file)
    assert manifest["unpurged_archived_validation_max_abs_error"] < 1e-10
    assert manifest["train_core_tiles"] == 10 * tiles
    assert manifest["validation_core_tiles"] == 4 * tiles
    assert manifest["conditional_sham_bins"] == 5
    assert len(manifest["primary_comparisons"]) == 4
    for name, sha in manifest["artifacts"].items():
        assert file_digest(output / name) == sha
        assert S_IMODE((output / name).stat().st_mode) == 0o600

    with (output / "predictions.private.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with np.load(output / "heads.npz") as fitted:
        for i, row in enumerate(rows):
            fold = int(row["fold"])
            prefix = f"fold_{fold}_" if fold else ""
            epi = (
                samples[i].astype(float) @ fitted["pupil_weights"][fold]
                + fitted["pupil_intercepts"][fold]
            )
            til = (
                samples[i].astype(float) @ fitted["til_pupil_weights"][fold]
                + fitted["til_pupil_intercepts"][fold]
            )
            values = worker.tile_weights(
                slide_ids[i], xy, epi[:, None], til[:, None], (fold,), SEEDS
            )
            intact = samples[i].mean(axis=0, dtype=np.float64)
            branches = (
                worker.EPI,
                worker.TIL,
                *(worker.sham_branch(seed) for seed in SEEDS),
            )
            weighted = {
                name: (np.average(samples[i], axis=0, weights=values[:, 0, j]) - intact)
                .astype(np.float32)
                .astype(float)
                * fitted[f"{prefix}{name}_scale"]
                for j, name in enumerate(branches)
            }
            for arm, names in manifest["arm_branches"].items():
                feature = np.concatenate(
                    (
                        intact.astype(np.float32).astype(float),
                        *(weighted[name] for name in names),
                    )
                )
                predicted = (
                    feature @ fitted[f"{prefix}{arm}_weight"]
                    + fitted[f"{prefix}{arm}_intercept"]
                )
                np.testing.assert_allclose(
                    float(row[arm]), predicted, rtol=0, atol=1e-10
                )
