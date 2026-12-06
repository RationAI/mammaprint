import csv
import io
import stat

import numpy as np
import pytest

from scripts.ml import assemble_e492_train_inputs as binder
from scripts.ml import replay_e499_l1_fold_heads as replay


def csv_bytes(fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(fields)
    writer.writerows(rows)
    return stream.getvalue().encode()


@pytest.fixture
def detached(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    rng = np.random.default_rng(20261206)
    n = 40
    ids = np.asarray([f"synthetic_{i:03d}" for i in range(n)])
    records = np.asarray([f"2026/{100 + i}-1" for i in range(n)])
    families = np.asarray([record.split("-")[0] for record in records])
    folds = np.repeat(np.arange(1, 6), 8)
    y = np.tile([-0.8, 0.6, -0.5, 0.8, -0.7, 0.7, -0.9, 0.95], 5)
    encoders = replay.attribution.ENCODERS
    core = {encoder: rng.normal(size=(n, 4)).astype(np.float32) for encoder in encoders}
    expected = {}
    for encoder, features in core.items():
        features = features.astype(np.float64)
        held = np.empty(n)
        for fold in replay.FOLDS:
            assessing = folds == fold
            fit_x = features[~assessing]
            fit_y = y[~assessing]
            center = fit_x.mean(axis=0)
            z = fit_x - center
            energy = np.mean(np.sum(z**2, axis=1))
            w = np.linalg.solve(
                z.T @ z + energy * np.eye(z.shape[1]), z.T @ (fit_y - fit_y.mean())
            )
            held[assessing] = (features[assessing] - center) @ w + fit_y.mean()
        expected[encoder] = held

    row_num = np.insert(np.arange(n), (1, 21), -1)
    splits = np.where(row_num < 0, "val", "train")
    full_ids = np.where(
        row_num < 0, [f"archive_{i}" for i in range(len(row_num))], ids[row_num]
    )
    full_records = np.where(
        row_num < 0, [f"2025/{i + 1}" for i in range(len(row_num))], records[row_num]
    )
    full_folds = np.where(row_num < 0, 0, folds[row_num])
    full_means = {}
    for encoder, width in zip(encoders, (1536, 2560), strict=True):
        matrix = np.zeros((len(row_num), width), dtype=np.float32)
        matrix[row_num < 0] = np.nan
        matrix[row_num >= 0, :4] = core[encoder]
        full_means[encoder] = matrix

    def write(name, raw):
        path = tmp_path / name
        path.write_bytes(raw)
        path.chmod(0o600)
        return path

    roster = write(
        "roster.csv",
        csv_bytes(
            ("slide_id", "split", "record_num", "fold"),
            zip(full_ids, splits, full_records, full_folds, strict=True),
        ),
    )
    mapping = write(
        "mapping.csv",
        csv_bytes(
            ("path", "split", "record_num", "mammaprint_index"),
            (
                (f"{slide}.mrxs", split, record, y[row] if row >= 0 else "not a target")
                for slide, split, record, row in zip(
                    full_ids, splits, full_records, row_num, strict=True
                )
            ),
        ),
    )
    pool = tmp_path / "pool.npz"
    np.savez(
        pool,
        slide_ids=full_ids,
        splits=splits,
        records=full_records,
        folds=full_folds,
        counts=np.ones(len(row_num), dtype=np.int64),
        **full_means,
    )
    pool.chmod(0o600)
    digest = replay.training.file_digest
    manifest = write(
        "manifest.json",
        replay.pairing.encode(
            {
                "group": "cm5",
                "coordinate_match": "exact_set",
                "coordinate_set_sha256": "1" * 64,
                "pooled_sha256": digest(pool),
                "roster_sha256": digest(roster),
                "split_counts": {"train": n, "val": 2},
                "dimensions": {"h_optimus_1": 1536, "virchow2": 2560},
                "tiles_by_split": {"train": n},
            }
        ),
    )
    sources = {
        "roster": roster,
        "mapping": mapping,
        "pool": pool,
        "pool_manifest": manifest,
    }
    target_bytes = io.BytesIO()
    np.lib.format.write_array(target_bytes, y, version=(1, 0), allow_pickle=False)
    lock = write(
        "lock.json",
        replay.pairing.encode(
            {
                **{
                    sha_key: digest(sources[key])
                    for key, (sha_key, _) in replay.SOURCE_FILES.items()
                },
                "e90_cm5_coordinate_set_sha256": "1" * 64,
                "training_rows": n,
                "normalized_family_count": n,
                "canonical_training_order_sha256": replay.training.canonical_sha(
                    ids.tolist()
                ),
                "canonical_raw_records_sha256": replay.training.canonical_sha(
                    records.tolist()
                ),
                "canonical_family_order_sha256": replay.training.canonical_sha(
                    families.tolist()
                ),
                "canonical_folds_sha256": replay.training.array_digest(folds),
                "e130_training_targets_npy_sha256": replay.pairing.sha(
                    target_bytes.getvalue()
                ),
            }
        ),
    )
    monkeypatch.setattr(replay.training, "SOURCE_LOCK", lock)
    monkeypatch.setattr(replay.training, "LOCK_SHA", digest(lock))
    monkeypatch.setattr(binder, "DEVELOPMENT", len(row_num))
    monkeypatch.setattr(binder, "TRAIN", n)
    monkeypatch.setattr(binder, "ROSTER_SHA", digest(roster))
    monkeypatch.setattr(
        replay,
        "SOURCE_FILES",
        {
            key: (sha_key, sources[key].stat().st_size)
            for key, (sha_key, _) in replay.SOURCE_FILES.items()
        },
    )

    raw_rows = [
        (
            "cm5",
            "h_optimus_1",
            "fixed",
            "archive_1",
            "val",
            "ignored",
            "not a target",
            "not a score",
        )
    ]
    raw_rows.extend(
        (
            "cm5",
            encoder,
            "fixed",
            slide,
            "train_oof",
            records[i],
            y[i],
            expected[encoder][i],
        )
        for encoder in encoders
        for i, slide in enumerate(ids)
    )
    pairs = ((4, 2), (24, 8))
    group_records = []
    for ordinal, pair in enumerate(pairs, start=1):
        members = []
        for i, role in zip(pair, replay.pairing.ROLES, strict=True):
            members.append(
                {
                    "status": "provisional_probe_only",
                    "eligible_to_view": None,
                    "role": role,
                    "owner_candidate": {
                        "slide_id": ids[i],
                        "record_num": records[i],
                        "normalized_family": families[i],
                        "role": role,
                        "fold": int(folds[i]),
                        "scope": "train_oof",
                        "group": "cm5",
                        "method": "fixed",
                        "recorded_index": str(y[i]),
                        **{encoder: str(expected[encoder][i]) for encoder in encoders},
                    },
                }
            )
        group_records.append({"provisional_pair": ordinal, "files": members})
    tranche = write(
        "scope.private.json",
        replay.pairing.encode({"experiment": "E499", "records": group_records}),
    )
    monkeypatch.setattr(replay, "TRANCHE_SHA", digest(tranche))
    return (
        sources,
        tranche,
        raw_rows,
        full_means,
        row_num,
        [i for pair in pairs for i in pair],
    )


def test_detached_end_to_end_and_changed_historic_target(
    detached, tmp_path, monkeypatch
):
    sources, tranche, rows, means, row_num, chosen = detached

    def pin_predictions():
        raw = csv_bytes(replay.projection.PREDICTION_FIELDS, rows)
        monkeypatch.setattr(replay.projection, "PREDICTION_BYTES", len(raw))
        monkeypatch.setattr(
            replay.projection,
            "load_reference",
            lambda: {"source_sha256": replay.pairing.sha(raw)},
        )
        return raw

    output = tmp_path / "proof"
    result = replay.run(sources, pin_predictions(), tranche, output)
    assert result["held_rows_by_fold"] == [8] * 5
    assert result["held_rows_by_encoder"] == dict.fromkeys(
        replay.attribution.ENCODERS, 40
    )
    assert max(result["maximum_abs_primal_error_by_encoder"].values()) < 1e-12
    assert {p.name for p in output.iterdir()} == {
        replay.PRIVATE_NAME,
        "receipt.json",
    }
    assert b"synthetic_" not in (output / "receipt.json").read_bytes()
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    numeric = output / replay.PRIVATE_NAME
    assert stat.S_IMODE(numeric.stat().st_mode) == 0o600
    with np.load(numeric, allow_pickle=False) as arrays:
        assert set(arrays.files) == {
            *(
                f"fold_{fold}_{encoder}_{parameter}"
                for fold in (1, 2, 4)
                for encoder in replay.attribution.ENCODERS
                for parameter in ("weights", "intercept")
            ),
            *(f"selected_{encoder}_means" for encoder in replay.attribution.ENCODERS),
        }
        for encoder in replay.attribution.ENCODERS:
            np.testing.assert_array_equal(
                arrays[f"selected_{encoder}_means"],
                means[encoder][row_num >= 0][chosen],
            )

    wrong = list(rows[-1])
    wrong[-2] += 0.125
    rows[-1] = tuple(wrong)
    rejected = tmp_path / "rejected"
    with pytest.raises(binder.BindingError, match="e90_predictions"):
        replay.run(sources, pin_predictions(), tranche, rejected)
    assert not rejected.exists()
