import base64
import csv
import hashlib
import json
import lzma

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ml import render_e513_adaptive_tile_cap_job as job
from scripts.ml import run_e513_adaptive_tile_cap as screen


def test_routes_match_cost_even_with_ties_and_short_bags():
    scores = np.array([0, -0.01, 0.01, 0.01, 0.02, 0.03, 0.2, 0.3])
    extra = np.array([0, 1000, 1000, 2000, 2000, 800, 2000, 2000])
    slides = np.array(list("abcdeghi"))
    # 2,160 extra tiles: the fit rule excludes the entire tied group, while the
    # held ranking can take the first two lexicographically with 2,000 tiles.
    assert screen.fit_threshold(scores, extra) == 0.01
    rank = screen.rank_at_budget(np.abs(scores), extra, slides)
    np.testing.assert_array_equal(np.flatnonzero(rank), [1, 2])
    control = screen.matched_hash(extra, rank, slides)
    np.testing.assert_array_equal(np.sort(extra[control]), np.sort(extra[rank]))
    assert not control[0]
    empty = extra == -1
    assert not screen.matched_hash(extra, empty, slides).any()
    assert screen.fit_threshold(scores, np.zeros_like(extra)) == 0


def write_rows(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def fixture(tmp_path, monkeypatch):
    cap = screen.cap
    archive_path = tmp_path / "bags"
    archive_path.mkdir()
    roster = tmp_path / "roster.csv"
    mapping = tmp_path / "mapping.csv"
    rows = [(f"s{i:02}", "train", f"2026/{i + 1}", i // 8 + 1) for i in range(40)]
    # Two distinct raw records normalize to one family across folds.
    rows[8] = ("s08", "train", "2026/0001-2", 2)
    write_rows(
        roster,
        ("slide_id", "split", "record_num", "fold"),
        [*rows, ("v", "val", "2026/99", 0)],
    )
    targets = np.tile([-0.6, 0.7, -0.05, 0.1, -0.4, 0.3, -0.2, 0.25], 5)
    mapping_rows = [
        (f"{slide}.svs", split, record, target)
        for (slide, split, record, _), target in zip(rows, targets, strict=True)
    ]
    write_rows(
        mapping,
        ("path", "split", "record_num", "mammaprint_index"),
        [
            *mapping_rows,
            ("v.svs", "val", "2026/99", "unused"),
            ("t.svs", "test", "2026/100", "unused"),
        ],
    )
    rng = np.random.default_rng(42)
    counts = np.resize([900, 1000, 1750, 2500, 3000, 3000, 3000], len(rows))
    for (slide, _, _, _), target, count in zip(rows, targets, counts, strict=True):
        xy = rng.permutation(count) * cap.STRIDE
        data = rng.normal(size=(count, 3)).astype(np.float32)
        data[:, 0] += target + rng.normal(0, 0.1)
        pq.write_table(
            pa.table(
                {
                    "x": xy,
                    "y": np.zeros_like(xy),
                    "embedding": pa.FixedSizeListArray.from_arrays(
                        pa.array(data.ravel()), 3
                    ),
                }
            ),
            archive_path / f"{slide}.parquet",
        )
    archive = cap.Archive.open(str(archive_path))
    monkeypatch.setattr(cap, "TRAIN_ARCHIVE", str(archive_path))
    monkeypatch.setattr(cap, "TRAIN_INVENTORY_SHA256", cap.digest(archive.files))
    monkeypatch.setattr(
        cap, "TRAIN_LISTED_BYTES", sum(row["bytes"] for row in archive.files.values())
    )
    monkeypatch.setattr(cap, "TRAIN_SLIDES", len(rows))
    monkeypatch.setattr(cap, "TRAIN_FAMILIES", len(rows) - 1)
    monkeypatch.setattr(cap, "TRAIN_TILES", int(counts.sum()))
    monkeypatch.setattr(cap, "WIDTH", 3)
    config = {
        "reference_roster": {"path": str(roster), "sha256": cap.file_digest(roster)},
        "data_mapping": {"path": str(mapping), "sha256": cap.file_digest(mapping)},
    }
    return config, counts, mapping_rows


def source_fixture_reference(config, scratch, output, monkeypatch):
    cap = screen.cap
    _, folds, families, target, _, full, _ = screen.load_training(
        config,
        scratch,
        {
            "archive_inventory_sha256": cap.TRAIN_INVENTORY_SHA256,
            "roster_sha256": config["reference_roster"]["sha256"],
            "mapping_sha256": config["data_mapping"]["sha256"],
        },
    )
    score = screen.point(target, cap.grouped_scores(full, target, folds, families))
    monkeypatch.setattr(
        cap, "E90_BASELINES", ((score["auroc"], score["mae"], score["wrong_signs"]),)
    )
    return cap.compare(config, output, scratch)


def test_end_to_end_and_cap_parity_precedes_routing(tmp_path, monkeypatch):
    config, counts, _ = fixture(tmp_path, monkeypatch)
    expected = source_fixture_reference(config, tmp_path, tmp_path / "cap", monkeypatch)
    monkeypatch.setattr(screen, "load_cap_reference", lambda: expected)
    result = screen.run(config, tmp_path / "e513", tmp_path)
    assert result["published_cap_parity"] == expected
    assert result["arms"]["cap_3000"]["total_tiles"] == int(counts.sum())
    for fold in result["folds"].values():
        assert (
            fold["fit_escalation_cost"]["additional_tiles"] <= fold["fit_budget_tiles"]
        )
        routes = fold["held_routes"]
        assert routes["offline_rank"]["additional_tiles"] <= fold["held_budget_tiles"]
        for name in ("offline_rank", "threshold"):
            assert routes[name] == routes[f"{name}_hash"]
    assert result["folds"][1]["fit_slides"] == 31
    assert result["arms"]["threshold"]["slides_escalated"] > 0
    saved = (tmp_path / "e513" / "metrics.json").read_text()
    assert '"s00"' not in saved
    assert json.loads(saved)["arms"] == result["arms"]

    expected["candidate_tiles"] += 1
    monkeypatch.setattr(
        screen, "fit_threshold", lambda *_: pytest.fail("calibration ran before parity")
    )
    with pytest.raises(
        ValueError, match="Published tile-cap parity failed for candidate_tiles"
    ):
        screen.run(config, tmp_path / "parity-failed", tmp_path)
    assert not (tmp_path / "parity-failed").exists()


def test_threshold_does_not_use_held_or_purged_family_targets(tmp_path, monkeypatch):
    config, _, mapping_rows = fixture(tmp_path, monkeypatch)
    before_expected = source_fixture_reference(
        config, tmp_path, tmp_path / "before", monkeypatch
    )
    before = screen.evaluate(config, tmp_path, before_expected)
    mapping = tmp_path / "mapping.csv"
    changed = [
        (*row[:3], -row[3] if i <= 8 else row[3]) for i, row in enumerate(mapping_rows)
    ]
    write_rows(mapping, ("path", "split", "record_num", "mammaprint_index"), changed)
    config["data_mapping"]["sha256"] = screen.cap.file_digest(mapping)
    after_expected = source_fixture_reference(
        config, tmp_path, tmp_path / "after", monkeypatch
    )
    after = screen.evaluate(config, tmp_path, after_expected)
    assert before["folds"][1]["threshold"] == after["folds"][1]["threshold"]
    assert before["folds"][2]["threshold"] != after["folds"][2]["threshold"]


def test_render_pins_training_worker_and_reviewed_receipt():
    rendered = job.render()
    meta = rendered["metadata"]
    assert meta["name"] == job.JOB
    assert meta["namespace"] == "rationai-jobs-ns"
    assert (
        meta["annotations"]["mammaprint.rationai.org/target-context"] == "kubas-cluster"
    )
    pod = rendered["spec"]["template"]["spec"]
    (container,) = pod["containers"]
    assert pod["automountServiceAccountToken"] is False
    assert set(container["resources"]["requests"]) == {
        "cpu",
        "memory",
        "ephemeral-storage",
    }
    for mount in container["volumeMounts"]:
        if mount["mountPath"].startswith("/fit-input/"):
            assert mount["readOnly"] is True
    env = {row["name"]: row["value"] for row in container["env"]}
    payload = base64.b64decode(env["MAMMAPRINT_MASK_SCREEN_PAYLOAD"])
    assert (
        hashlib.sha256(payload).hexdigest()
        == meta["annotations"]["mammaprint.rationai.org/source-payload-sha256"]
    )
    files = json.loads(lzma.decompress(payload))
    assert (
        hashlib.sha256(files[job.CAP_WORKER].encode()).hexdigest()
        == job.CAP_WORKER_SHA256
    )
    assert (
        hashlib.sha256(files[screen.CAP_RECEIPT].encode()).hexdigest()
        == screen.CAP_RECEIPT_SHA256
    )
    config = json.loads(files[job.CONFIG_NAME])
    assert set(config) == {"reference_roster", "data_mapping"}
    reference = screen.load_cap_reference()
    assert config["reference_roster"]["sha256"] == reference["roster_sha256"]
    assert config["data_mapping"]["sha256"] == reference["mapping_sha256"]
