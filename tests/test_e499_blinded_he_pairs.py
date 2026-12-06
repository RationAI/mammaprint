import csv
import io
import json
import stat

import pytest

from scripts.ml import select_e499_blinded_he_pairs as worker


def row(
    slide, index, h1, *, record, fold="1", fmt="mrxs", tiles="1000", eligible="true"
):
    return (
        slide,
        record,
        "train_oof",
        "cm5",
        "fixed",
        fold,
        fmt,
        index,
        "-.1" if h1 else ".1",
        ".1" if h1 else "-.1",
        tiles,
        eligible,
    )


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(worker.FIELDS)
    writer.writerows(rows)
    return stream.getvalue().encode()


def matches(rows):
    cases = worker.parse_cases(csv_bytes(rows))
    return [
        (e.h1.slide, e.v2.slide)
        for e in worker.select_pairs(worker.eligible_pairs(cases))
    ]


def test_maximum_cardinality_beats_greedy_same_fold_pair():
    rows = [
        row("synthetic-A", "-.50", True, record="2025/1-1"),
        row("synthetic-B", "-.42", True, record="2025/2-1", fold="2"),
        row("synthetic-C", "-.50", False, record="2025/3-1"),
        row("synthetic-D", "-.59", False, record="2025/4-1", fold="2"),
    ]
    expected = {("synthetic-A", "synthetic-D"), ("synthetic-B", "synthetic-C")}
    assert set(matches(rows)) == expected
    assert matches(rows) == matches(list(reversed(rows)))


def test_scope_and_cross_pair_family_disjointness():
    rows = [
        row("synthetic-A", "-.39", True, record="2025/1-1"),
        row("synthetic-B", "-.49", False, record="2025/2-1"),
        row("synthetic-C", "-.85", True, record="02025/00002-4"),
        row("synthetic-D", "-.85", False, record="2025/4-1"),
        row("synthetic-E", "-.39", False, record="2025/5-1", fmt="tiff"),
        row("synthetic-F", "-.39", False, record="2025/6-1", eligible="false"),
        row("synthetic-G", "-.39", False, record="2025/0001-9"),
        row("synthetic-H", "-.289999", False, record="2025/8-1"),
    ]
    with pytest.raises(ValueError, match="strong-negative"):
        matches(rows)
    cases = worker.parse_cases(csv_bytes(rows[:-1]))
    edges = worker.eligible_pairs(cases)
    assert {(p.h1.slide, p.v2.slide) for p in edges} == {
        ("synthetic-A", "synthetic-B"),
        ("synthetic-C", "synthetic-D"),
    }
    assert matches(rows[:-1]) == [("synthetic-C", "synthetic-D")]


def test_pair_preferences_and_seed_order_invariance():
    a = row("synthetic-A", "-.50", True, record="2025/1-1")
    candidates = [
        row("synthetic-B", "-.50", False, record="2025/2-1", fold="2"),
        row("synthetic-C", "-.50", False, record="2024/3-1"),
        row("synthetic-D", "-.53", False, record="2025/4-1"),
        row("synthetic-E", "-.51", False, record="2025/5-1", tiles="800"),
        row("synthetic-F", "-.51", False, record="2025/6-1", tiles="990"),
        row("synthetic-G", "-.51", False, record="2025/7-1", tiles="990"),
    ]
    pair = matches([a, *candidates])
    assert pair == matches([*reversed(candidates), a])
    assert pair[0][1] in {"synthetic-F", "synthetic-G"}


def test_owner_projection_verification_and_separate_aggregate(tmp_path):
    rows = [
        row(f"synthetic-{i:02}", "-.50", i < 6, record=f"2025/{i + 1}-1")
        for i in range(13)
    ]
    owner_input = tmp_path / "owner.csv"
    raw = csv_bytes(rows)
    owner_input.write_bytes(raw)
    owner_input.chmod(0o600)
    output = tmp_path / "panel"
    result = worker.run(owner_input, worker.sha(raw), output)
    assert result["reference_strong_negative_slides"] == 246
    assert result["reference_strong_negative_families"] == 243
    assert result["selected_pairs"] == 2
    assert result["eligible_cross_role_edges"] == 42
    assert result["viewed_fields"] == 0
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    aggregate_file = output / "aggregate.json"
    assert "synthetic-" not in aggregate_file.read_text()
    assert worker.sha(raw) not in aggregate_file.read_text()
    private = output / "pairs.private.json"
    assert stat.S_IMODE(private.stat().st_mode) == 0o600
    document = json.loads(private.read_bytes())
    assert document["source_projection_sha256"] == worker.sha(raw)
    assert document["aggregate_sha256"] == worker.sha(aggregate_file.read_bytes())

    with pytest.raises(ValueError, match="digest"):
        worker.run(owner_input, "0" * 64, tmp_path / "bad_hash")
    raw = csv_bytes(rows[:-1])
    owner_input.write_bytes(raw)
    with pytest.raises(ValueError, match="complete verified"):
        worker.run(owner_input, worker.sha(raw), tmp_path / "incomplete")


def test_missing_preview_flag_and_wrong_scope_are_rejected():
    valid = row("synthetic-R", "-.31", True, record="2025/1-1")
    with pytest.raises(ValueError, match="missing"):
        matches([(*valid[:-1], "")])
    with pytest.raises(ValueError, match="scope"):
        matches([(*valid[:2], "test", *valid[3:])])
