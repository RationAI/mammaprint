import csv
import json
from stat import S_IMODE

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml import run_l2_cm5_mutils_context as worker


def test_weights_match_multisets_and_ignore_parquet_row_order():
    xy = np.array([[112, 112], [112, 0], [0, 0], [0, 112], [0, 224]])
    old = np.array([0.5, 0.1, 0.5, 0.9, 0.9])
    pupil = np.array([[-0.1, 0.3], [0.2, 0.1], [0.3, 0.0], [0.7, 0.4], [1.1, 0.2]])
    old_weights, weights = worker.tile_weights("fixture", xy, old, pupil, (1, 2, 3))
    np.testing.assert_array_equal(old_weights, 0.25 + 0.75 * old)
    np.testing.assert_array_equal(weights[:, :, 0], 0.25 + 0.75 * pupil.clip(0, 1))
    np.testing.assert_array_equal(
        np.sort(weights, axis=0),
        np.repeat(np.sort(weights[:, :, :1], axis=0), 5, axis=2),
    )
    rank = np.lexsort((xy[:, 1], xy[:, 0], old))
    assert (np.diff(weights[rank, :, 1], axis=0) >= 0).all()
    perm = np.array([4, 1, 3, 2, 0])
    _, permuted = worker.tile_weights(
        "fixture", xy[perm], old[perm], pupil[perm], (1, 2, 3)
    )
    np.testing.assert_array_equal(permuted, weights[perm])


def test_pooling_equals_direct_weighted_minus_intact_mean_and_head():
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(11, 6)).astype(np.float32)
    xy = np.column_stack((np.arange(11) * 112, np.zeros(11, dtype=int)))
    old = rng.uniform(0, 1, len(vectors))
    pupils, bias = rng.normal(size=(2, 6)) * 0.1, np.array([0.2, 0.4])
    seeds = (1, 2, 3)
    raw, current, contrasts, _, _ = worker.pool_moments(
        "fixture", xy, vectors, old, pupils, bias, seeds
    )
    exact_mean = vectors.mean(axis=0, dtype=np.float64)
    np.testing.assert_array_equal(raw, exact_mean.astype(np.float32))
    old_weights, pupil_weights = worker.tile_weights(
        "fixture", xy, old, vectors.astype(np.float64) @ pupils.T + bias, seeds
    )
    np.testing.assert_allclose(
        current,
        np.average(vectors, weights=old_weights, axis=0) - exact_mean,
        atol=1e-8,
    )
    for fold in range(2):
        for arm in range(5):
            expected = np.average(vectors, weights=pupil_weights[:, fold, arm], axis=0)
            np.testing.assert_allclose(
                contrasts[fold, arm], expected - exact_mean, atol=1e-8
            )
    scale, bias = 0.6, 0.1
    weight = rng.normal(size=12)
    score = np.r_[raw, scale * contrasts[0, 0].astype(float)] @ weight + bias
    student_average = np.average(vectors, weights=pupil_weights[:, 0, 0], axis=0)
    np.testing.assert_allclose(
        score,
        raw @ weight[:6] + scale * (student_average - exact_mean) @ weight[6:] + bias,
    )


def test_assessment_and_normalized_sibling_cannot_change_training_head():
    rng = np.random.default_rng(9)
    mean = rng.normal(size=(8, 3))
    contrast = rng.normal(size=(8, 3))
    target = np.array([-0.5, 0.3, -0.3, 0.2, 0.4, -0.2, -0.5, 0.2])
    records = ["2025/001-1", "r1", "r2", "r3", "r4", "r5", "2025/1-2", "r7"]
    family = np.array([worker.canonical_family(s) for s in records])
    assert family[0] == family[6]
    fit, assess = np.arange(6), np.array([6, 7])
    _, heads, audit = worker.fit_part(
        mean, {worker.STUDENT: contrast}, target, family, fit, assess
    )
    assert audit["purged_rows"] == 1
    assert audit["training_rows"] == 5
    withheld = np.r_[0, assess]
    target[withheld] *= -50
    mean[withheld] *= 100
    contrast[withheld] *= -100
    _, changed, _ = worker.fit_part(
        mean, {worker.STUDENT: contrast}, target, family, fit, assess
    )
    for key in heads:
        np.testing.assert_array_equal(heads[key], changed[key])


def test_locked_worker_streams_each_bag_once_and_uses_matching_fold(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(29)
    width, tiles = 5, 8
    slide_ids = [f"synthetic_{i:02}" for i in range(14)]
    splits = np.array(["train"] * 10 + ["val"] * 4)
    records = np.array([f"record_{i:02}" for i in range(14)])
    target = np.tile([-0.3, 0.4], 7)
    fold_ids = np.r_[np.repeat(np.arange(1, 6), 2), np.zeros(4, dtype=int)]
    samples = rng.normal(size=(14, tiles, width)).astype(np.float32)
    means = samples.mean(axis=1, dtype=np.float64).astype(np.float32)
    x = np.arange(tiles) * 112
    y = np.zeros(tiles, dtype=int)
    dirs = {s: tmp_path / s for s in ("train", "val", "scores")}
    for directory in dirs.values():
        directory.mkdir()
    score_rows = []
    for i, (slide, split) in enumerate(zip(slide_ids, splits, strict=True)):
        pq.write_table(
            pa.table(
                {
                    "x": x,
                    "y": y,
                    "embedding": pa.FixedSizeListArray.from_arrays(
                        pa.array(samples[i].ravel()), width
                    ),
                }
            ),
            dirs[split] / f"{slide}.parquet",
        )
        score_rows.extend(
            {
                "slide_id": i,
                "x": px,
                "y": 0,
                "epithelium_overlap": rng.random(),
                "cancer_overlap": rng.random(),
            }
            for px in x
        )
    pq.write_table(pa.Table.from_pylist(score_rows), dirs["scores"] / "tiles.parquet")
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": i,
                    "path": f"{slide}.svs",
                    "level": 2,
                    "tile_extent_x": 224,
                    "tile_extent_y": 224,
                    "stride_x": 112,
                    "stride_y": 112,
                }
                for i, slide in enumerate(slide_ids)
            ]
        ),
        dirs["scores"] / "slides.parquet",
    )

    def lock(p):
        return {"path": str(p), "sha256": file_digest(p)}

    mapping = tmp_path / "mapping.csv"
    roster = tmp_path / "roster.csv"
    cache = tmp_path / "l2.npz"
    pupil_file = tmp_path / "pupils.npz"
    frozen = tmp_path / "frozen.npz"
    rankings, archived = tmp_path / "ranking.csv", tmp_path / "predictions.csv"
    weight, bias = worker.ridge(means[:10].astype(float), target[:10])
    predictions = means[10:] @ weight + bias
    worker.write_rows(
        archived,
        [
            {
                "level": level,
                "policy": "cm5",
                "slide_id": s,
                "record_num": r,
                "target": z,
                "predicted_index": p,
            }
            for level in (1, 2)
            for s, r, z, p in zip(
                slide_ids[10:], records[10:], target[10:], predictions, strict=True
            )
        ],
    )
    worker.write_rows(
        rankings,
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
            {"path": f"{s}.svs", "split": t, "record_num": r, "mammaprint_index": z}
            for s, t, r, z in zip(slide_ids, splits, records, target, strict=True)
        ],
    )
    worker.write_rows(
        roster,
        [
            {"slide_id": s, "split": t, "record_num": r, "fold": f}
            for s, t, r, f in zip(slide_ids, splits, records, fold_ids, strict=True)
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
    pupils = (rng.normal(size=(6, width)) * 0.15).astype(np.float32)
    bias_pupils = np.linspace(0.1, 0.6, 6)
    np.savez(pupil_file, folds=np.arange(6), weights=pupils, intercepts=bias_pupils)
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
                "pupil_heads": lock(pupil_file),
                "frozen_head": lock(frozen),
                "cm5": {"predictions": lock(archived), "ranking": lock(rankings)},
                "counts": [10, 4],
                "embedding_width": width,
                "output_root": str(output),
                "l2_cm5": {
                    split: {
                        "uri": str(dirs[split]),
                        "inventory_sha256": digest(
                            worker.Archive.open(str(dirs[split])).files
                        ),
                    }
                    for split in ("train", "val")
                },
                "scores": {
                    "uri": str(dirs["scores"]),
                    "sha256": {
                        n: file_digest(dirs["scores"] / n)
                        for n in ("tiles.parquet", "slides.parquet")
                    },
                },
            }
        )
    )
    original_table = worker.Archive.table
    opened = []

    def counted_table(self, slide, *args):
        opened.append(slide)
        return original_table(self, slide, *args)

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
    assert manifest["unpurged_archived_validation_max_abs_error"] < 1e-10
    for name, sha in manifest["artifacts"].items():
        assert file_digest(output / name) == sha
        assert S_IMODE((output / name).stat().st_mode) == 0o600

    with (output / "predictions.private.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with np.load(output / "heads.npz") as fitted:
        for i, row in enumerate(rows):
            fold = int(row["fold"])
            prefix = f"fold_{fold}_" if fold else ""
            pupil = fitted["pupil_weights"][fold]
            floor = fitted["tile_weight_floor"]
            tile_score = (
                samples[i].astype(float) @ pupil + fitted["pupil_intercepts"][fold]
            )
            w = floor + (1 - floor) * tile_score.clip(0, 1)
            weighted = np.average(samples[i], axis=0, weights=w)
            intact = samples[i].mean(axis=0, dtype=np.float64)
            feature = np.r_[
                intact.astype(np.float32).astype(float),
                (weighted - intact).astype(np.float32).astype(float)
                * fitted[prefix + worker.STUDENT + "_scale"],
            ]
            expected = (
                feature @ fitted[prefix + worker.STUDENT + "_weight"]
                + fitted[prefix + worker.STUDENT + "_intercept"]
            )
            np.testing.assert_allclose(
                float(row[worker.STUDENT]), expected, rtol=0, atol=1e-10
            )
