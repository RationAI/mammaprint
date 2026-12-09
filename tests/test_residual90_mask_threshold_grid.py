import csv
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from preprocessing.slide_statistics import file_digest
from scripts.ml.run_l1_residual90_and_tile_budget import budget_means
from scripts.ml.run_l1_residual90_and_tile_budget import run as run_tile_budget
from scripts.ml.run_l2_mask_threshold_grid import fit_arm, run
from scripts.ml.summarize_l1_residual90_top10_tile_budget import aggregate


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize(
    ("level", "mode", "stride"), [(1, "embedded", 224), (5, "scan", 112)]
)
def test_residual90_grid_filters_before_all_thresholds(tmp_path, level, mode, stride):
    fixture = {
        name: tmp_path / name for name in ("train", "val", "scan", "result", "scratch")
    }
    for folder in ("train", "val", "scan"):
        fixture[folder].mkdir()
    roster, mapping, slide_rows, tile_rows = [], [], [], []

    for i in range(14):
        split = "train" if i < 10 else "val"
        stem = f"slide-{i}"
        record = {0: "2024/001-1", 10: "2024/1-2"}.get(i, f"2024/{100 + i}")
        path = f"{stem}.svs"
        roster.append(
            {
                "slide_id": stem,
                "split": split,
                "record_num": record,
                "fold": i % 5 + 1 if i < 10 else 0,
            }
        )
        mapping.append(
            {
                "path": path,
                "record_num": record,
                "split": split,
                "mammaprint_index": (i % 2 - 0.5) * 0.8,
            }
        )
        slide_rows.append(
            {
                "id": i,
                "path": path,
                "level": level,
                "stride_x": stride,
                "stride_y": stride,
                "tile_extent_x": 224,
                "tile_extent_y": 224,
            }
        )
        scores = {
            "tissue_overlap": [0.4, 0.8, 0.99],
            "epithelium_overlap": [0.99, 0.55, 0.85],
            "cancer_overlap": [0.99, 0.25, 0.65],
            "residual_overlap": [0.9, 0.94, 0.98] if i != 10 else [0.89, 0.90, 0.85],
        }
        coordinates = {"x": [0, stride, 2 * stride], "y": [0, 0, 0]}
        table = pa.table(
            dict(
                coordinates,
                embedding=[[100.0, 100.0], [1.0, float(i)], [4.0, float(i)]],
            )
        )
        if mode == "embedded":
            for name, values in scores.items():
                table = table.append_column(name, pa.array(values))
        pq.write_table(table, fixture[split] / f"{stem}.parquet")
        for j in (2, 1, 0):
            tile_rows.append(
                {"slide_id": i, **{k: v[j] for k, v in (coordinates | scores).items()}}
            )

    for filename, rows in (("roster.csv", roster), ("mapping.csv", mapping)):
        write_rows(tmp_path / filename, rows)
    pq.write_table(pa.Table.from_pylist(slide_rows), fixture["scan"] / "slides.parquet")
    pq.write_table(pa.Table.from_pylist(tile_rows), fixture["scan"] / "tiles.parquet")
    config = {
        "experiment": "fixture",
        "level": level,
        "residual_cutoff": 0.9,
        "mapping_path": str(tmp_path / "mapping.csv"),
        "mapping_sha256": file_digest(tmp_path / "mapping.csv"),
        "reference_roster": {
            "path": str(tmp_path / "roster.csv"),
            "sha256": file_digest(tmp_path / "roster.csv"),
        },
        "counts": {"train": 10, "val": 4},
        "embeddings": {split: str(fixture[split]) for split in ("train", "val")},
        "scores": {"mode": mode, "uri": str(fixture["scan"])},
        "stride": stride,
        "width": 2,
        "alpha": 100,
        "tissue_floor": 0.25,
        "combined_grid": "cartesian",
        "thresholds": (np.arange(5, 101, 5) / 100).tolist(),
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    run(config_path, fixture["result"], fixture["scratch"], workers=2)

    with (fixture["result"] / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 861
    assert rows[0]["validation_fit_slides"] == "9"
    assert rows[0]["val_nonempty"] == "3"
    assert rows[0]["val_tile_fraction_of_source"] == "0.5"

    by_cutoffs = {
        (r["mask"], r["epithelium_threshold"], r["cancer_threshold"]): r for r in rows
    }
    assert by_cutoffs["and", "0.8", "0.3"]["val_nonempty"] == "3"
    assert by_cutoffs["and", "0.3", "0.8"]["val_nonempty"] == "0"
    receipt = json.loads((fixture["result"] / "receipt.json").read_text())
    assert receipt["base_counts"]["val"] == {
        "source_tiles": 12,
        "retained_tiles": 6,
        "empty_bags": 1,
    }
    assert "combined_mask_heatmaps.png" in receipt["artifacts"]

    if mode == "embedded":
        reference = fixture["result"] / "ridge_weights.npz"
        selected = by_cutoffs["and", "0.8", "0.3"]
        config["fixed_and_replay"] = {
            "epithelium": 0.8,
            "cancer": 0.3,
            "reference_weights": {
                "path": str(reference),
                "sha256": file_digest(reference),
            },
            "expected": [
                {
                    "mask": row["mask"],
                    "val_nonempty": int(row["val_nonempty"]),
                    "val_with_fallback_auroc": float(row["val_with_fallback_auroc"]),
                    "train_oof_with_fallback_mae": float(
                        row["train_oof_with_fallback_mae"]
                    ),
                }
                for row in (rows[0], selected)
            ],
        }
        config_path.write_text(json.dumps(config))
        replay_output = tmp_path / "replay"
        run(config_path, replay_output, fixture["scratch"], workers=2)
        with (replay_output / "metrics.csv").open() as stream:
            assert list(csv.DictReader(stream)) == [rows[0], selected]
        parity = json.loads((replay_output / "sweep_parity.json").read_text())
        assert parity["max_absolute_weight_difference"] == {
            "all_tiles": 0.0,
            "and_e0.80_c0.30": 0.0,
        }

        config.update(
            tile_budgets=[1, 2, 4],
            seeds=[100, 101],
            exact_cohort_minimum=2,
            bootstrap_draws=12,
            bootstrap_seed=99,
            export_bootstrap=True,
        )
        config["fixed_and_replay"].update(
            epithelium=0.5,
            cancer=0.2,
            expected=[{"val_nonempty": 3}, {"val_nonempty": 3}],
        )
        config_path.write_text(json.dumps(config))
        budget_output = tmp_path / "budget"
        run_tile_budget(config_path, budget_output, fixture["scratch"], workers=2)
        with (budget_output / "curve.csv").open() as stream:
            curve = {
                (row["cohort"], row["split"], row["budget"]): row
                for row in csv.DictReader(stream)
            }
        assert curve["full_roster", "validation", "1"]["tiles_used"] == "3"
        assert curve["full_roster", "validation", "4"]["tiles_used"] == "6"
        assert (
            curve["full_roster", "validation", "4"]["pct_slides_reaching_budget"]
            == "0.0"
        )
        assert curve["full_roster", "validation", "2"]["delta_auroc_vs_full"] == "0.0"
        assert curve["exact_count", "validation", "2"]["slides"] == "3"
        assert (
            curve["exact_count", "validation", "2"]["pct_slides_reaching_budget"]
            == "100.0"
        )
        assert ("exact_count", "validation", "4") not in curve
        assert (budget_output / "tile_budget_curves.png").is_file()
        with np.load(
            budget_output / "family_bootstrap.npz", allow_pickle=False
        ) as bootstrap:
            assert bootstrap["train_oof_auroc"].shape == (4, 12)
            assert bootstrap["validation_mae"].shape == (4, 12)
            assert len(bootstrap["validation_draws_sha256"].item()) == 64


def test_empty_base_bag_uses_fitted_train_mean():
    features = np.array([[0.5], [2.0], [np.nan], [np.nan]])
    counts = np.array([4, 3, 0, 0])
    target = np.array([-0.5, 0.25, 9.0, -9.0])
    predicted, _ = fit_arm(features, counts, target, np.arange(3), np.array([3]), 100)
    assert predicted.tolist() == [-0.125]


def test_tile_budget_prefixes_are_nested_and_use_full_small_bags():
    vectors = np.eye(8, dtype=np.float32)
    full = vectors.mean(axis=0)
    means = budget_means(vectors, full, "fixture", [100, 101, 102], [1, 2, 4, 8, 16])
    assert np.array_equal(
        means, budget_means(vectors, full, "fixture", [100, 101, 102], [1, 2, 4, 8, 16])
    )
    support = means > 0
    assert np.all(support[:-1] <= support[1:])
    np.testing.assert_array_equal(
        support.sum(axis=-1), np.repeat([[1], [2], [4], [8], [8]], 3, axis=1)
    )
    np.testing.assert_array_equal(means[-1], np.tile(full, (3, 1)))


def test_top_masks_average_paired_differences_by_draw():
    study = {"tile_budgets": [8], "bootstrap_draws": 2, "configs": []}
    reports = []
    for rank, (baseline, change) in enumerate(((0.8, -0.02), (0.9, -0.04)), 1):
        expected, report = {}, {"rank": rank, "rows": [], "bootstrap": {}}
        for split, prefix in (("train_oof", "train_oof"), ("validation", "val")):
            for budget, delta in (("8", change), ("full", 0.0)):
                report["rows"].append(
                    {
                        "budget": budget,
                        "split": split,
                        "auroc": baseline + delta,
                        "mae": 0.2,
                        "mean_tiles_nonempty": 8,
                    }
                )
            sign = 1 if rank == 1 else -1
            report["bootstrap"].update(
                {
                    f"{split}_draws_sha256": np.asarray("shared"),
                    f"{split}_auroc": np.array(
                        [
                            [
                                baseline + change + 0.01 * sign,
                                baseline + change - 0.01 * sign,
                            ],
                            [baseline, baseline],
                        ]
                    ),
                    f"{split}_mae": np.full((2, 2), 0.2),
                }
            )
            expected[f"{prefix}_with_fallback_auroc"] = baseline
            expected[f"{prefix}_with_fallback_mae"] = 0.2
        study["configs"].append({"rank": rank, "expected": expected})
        reports.append(report)
    summary, individual = aggregate(reports, study)
    assert len(individual) == 16
    auc = next(
        r
        for r in summary
        if (r["split"], r["metric"], r["budget"]) == ("validation", "auroc", "8")
    )
    assert auc["mean_score"] == pytest.approx(0.82)
    for key in (
        "mean_delta_from_full",
        "paired_family_ci_low",
        "paired_family_ci_high",
    ):
        assert auc[key] == pytest.approx(-0.03)
    reports[1]["bootstrap"]["validation_draws_sha256"] = np.asarray("different")
    with pytest.raises(ValueError, match="paired family draws"):
        aggregate(reports, study)
