"""Checks for the October sweep exporter on synthetic MLflow runs."""

import csv
import json
from types import SimpleNamespace

import pytest

from scripts.ml import export_sweep_dashboard as exporter
from scripts.ml.dataset_catalog import join_sweep
from scripts.ml.export_validation_sweep import export as export_validation


TEST_SCORE = 0.25
VALIDATION_SCORE = 0.75


def fake_run(config, seed, status="FINISHED", scored=True):
    names = exporter.metric_names(config["objective"])
    metrics = dict.fromkeys(names.values(), TEST_SCORE)
    metrics |= {
        name.replace("test/", "valid/"): VALIDATION_SCORE for name in names.values()
    }
    name = exporter.run_name(config, seed)
    return SimpleNamespace(
        info=SimpleNamespace(
            run_name=name,
            run_id=f"id-{name}",
            status=status,
            start_time=1_000,
            end_time=2_000,
        ),
        data=SimpleNamespace(metrics=metrics if scored else {}, tags={}),
    )


class Page(list):
    token = None


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    expected, excluded, _ = exporter.grid()
    runs = [fake_run(config, seed) for config in expected for seed in exporter.SEEDS]
    # The archived state: level 3 transformers scored at seed 0, level 2 never scored.
    runs += [fake_run(config, 0, scored=config["level"] == 3) for config in excluded]
    client = SimpleNamespace(search_runs=lambda *_args, **_kwargs: Page(runs))
    output = tmp_path_factory.mktemp("sweep") / "snapshot"
    return output, exporter.export(client, "3", output)


def test_metric_columns_name_the_test_split(snapshot):
    output, meta = snapshot
    rows = read_csv(output / "sweep-runs.csv")
    assert len(rows) == meta["run_count"] == 1_512
    for metric in exporter.METRICS:
        # The old names stay because the dashboard and dataset catalog read them.
        assert all(row[f"test_{metric}"] == row[metric] for row in rows)
    regression = [row for row in rows if row["objective"] == "regression"]
    assert {row["test_mae"] for row in regression} == {str(TEST_SCORE)}
    assert meta["metric_split"].startswith("test")


def test_excluded_configurations_are_listed_with_their_finished_seeds(snapshot):
    output, meta = snapshot
    rows = read_csv(output / "missing-configurations.csv")
    assert len(rows) == meta["missing_configuration_count"] == 72
    assert meta["missing_finished_run_count"] == 36
    assert {
        (
            row["level"],
            row["aggregation"],
            row["finished_seeds"],
            row["seeds_without_finished_run"],
        )
        for row in rows
    } == {("2", "transformer", "", "0 1 2"), ("3", "transformer", "0", "1 2")}
    exported = {row["run_name"] for row in read_csv(output / "sweep-runs.csv")}
    assert not any("-l3-" in name and "-transformer-" in name for name in exported)


def test_an_unexpected_gap_still_stops_the_export(tmp_path):
    expected, _, _ = exporter.grid()
    runs = [fake_run(config, 0) for config in expected]
    client = SimpleNamespace(search_runs=lambda *_args, **_kwargs: Page(runs))
    with pytest.raises(ValueError, match="1008 missing"):
        exporter.export(client, "3", tmp_path)


def test_readers_accept_the_new_snapshot(snapshot, tmp_path):
    output, _ = snapshot
    rows = read_csv(output / "sweep-runs.csv")
    (output / "mlflow").mkdir()
    fields = ("run_id", "run_name", "seed", *exporter.grid()[2])
    with (output / "mlflow/checkpoint-aligned-validation.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, [*fields, "best_validation_f1"])
        writer.writeheader()
        writer.writerows(
            {field: row[field] for field in fields} | {"best_validation_f1": 0.5}
            for row in rows
        )
    export_validation(output, tmp_path / "validation")
    assert len(read_csv(tmp_path / "validation/validation-ranking.csv")) == 504

    card = {"kind": "embedded", "encoder": "Virchow2", "family": "cancer_mask_5"}
    card |= {"level": 3, "issues": [], "notes": []}
    (joined,) = join_sweep([card], output / "sweep-runs.csv")
    assert joined["sweep"]["median_test_auroc"] == TEST_SCORE


def test_an_old_snapshot_still_renders(snapshot, tmp_path):
    output, _ = snapshot
    payload = json.loads((output / "snapshot.json").read_text())
    payload["rows"] = [
        {key: value for key, value in row.items() if not key.startswith("test_")}
        for row in payload["rows"]
    ]
    exporter.render_dashboard(tmp_path, payload)
    assert "__SWEEP_DATA__" not in (tmp_path / "index.html").read_text()
