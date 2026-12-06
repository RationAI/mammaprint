import csv
import io
import json
import stat

import pytest

from scripts.ml import project_e499_blinded_he_candidates as preflight
from scripts.ml import select_e499_blinded_he_pairs as pairing


def as_csv(header, lines):
    text = io.StringIO(newline="")
    writer = csv.writer(text)
    writer.writerow(header)
    writer.writerows(lines)
    return text.getvalue().encode()


@pytest.fixture
def sources(tmp_path, monkeypatch):
    # 3 compatible edges with a single size-two solution. The extra TIFF cannot pair.
    known = (
        ("demo-A", "-.50", "-.2", ".2", ".mrxs"),
        ("demo-B", "-.42", "-.2", ".2", ".mrxs"),
        ("demo-C", "-.50", ".2", "-.2", ".mrxs"),
        ("demo-D", "-.59", ".2", "-.2", ".mrxs"),
        ("demo-E", ".60", ".2", ".3", ".mrxs"),
        ("demo-F", "-.60", ".2", ".1", ".mrxs"),
        ("demo-G", "-.60", "-.2", "-.1", ".mrxs"),
        ("demo-H", "-.49", ".2", "-.2", ".tiff"),
    )
    roster_rows = []
    scores = []
    slides = []
    for i, (slide, index, h1, v2, fmt) in enumerate(known, start=1):
        record = f"2025/{i}-1"
        roster_rows.append((slide, "train", record, (i - 1) % 5 + 1))
        for encoder, score in zip(preflight.ENCODERS, (h1, v2), strict=True):
            scores.append(
                ("cm5", encoder, "fixed", slide, "train_oof", record, index, score)
            )
        slides.append(
            {
                "slide_id": slide,
                "split": "train",
                "tile_count": 1100,
                "path": slide + fmt,
                "level": 1,
                "status": "selected",
            }
        )
    scores.extend(
        (
            (
                "cm5",
                "h_optimus_1",
                "fixed",
                "demo-archive",
                "val",
                "unused",
                "BAD",
                "BAD",
            ),
            (
                "tissue",
                "virchow2",
                "fixed",
                "demo-other",
                "train_oof",
                "unused",
                "BAD",
                "BAD",
            ),
            (
                "cm5",
                "virchow2",
                "nested",
                "demo-other",
                "train_oof",
                "unused",
                "BAD",
                "BAD",
            ),
        )
    )
    roster_rows.append(("demo-archive", "val", "2025/99-1", 0))
    slides.extend(
        (
            {"split": "val", "tile_count": "unused"},
            {"split": "train", "tile_count": 0},
        )
    )
    roster_path = tmp_path / "roster.csv"
    fcos_path = tmp_path / "fcos.json"
    roster_path.write_bytes(
        as_csv(("slide_id", "split", "record_num", "fold"), roster_rows)
    )
    fcos_path.write_bytes(
        pairing.encode(
            {
                "level": 1,
                "cap": 3000,
                "seed": 42,
                "digest": preflight.FCOS_SELECTION_DIGEST,
                "slides": slides,
            }
        )
    )
    raw = as_csv(preflight.PREDICTION_FIELDS, scores)

    def counts(slides, both_correct):
        return {
            "slides": slides,
            "families": slides,
            "both_correct": both_correct,
            "both_wrong": 1,
            pairing.H1: 2,
            pairing.V2: 3,
        }

    ref = {
        "error_strata": {"all": counts(8, 2), "strong_negative_index": counts(7, 1)},
        "source_sha256": pairing.sha(raw),
    }
    monkeypatch.setattr(preflight, "FCOS_SHA", pairing.sha(fcos_path.read_bytes()))
    monkeypatch.setattr(preflight, "ROSTER_SHA", pairing.sha(roster_path.read_bytes()))
    monkeypatch.setattr(preflight, "FCOS_TRAIN_TILES", 8800)
    monkeypatch.setattr(preflight, "PREDICTION_BYTES", len(raw))
    monkeypatch.setattr(preflight, "load_reference", lambda: ref)
    return raw, fcos_path, roster_path, scores


def test_offline_owner_projection_keeps_geometry_unknown_and_no_final_pairs(
    sources, tmp_path
):
    raw, fcos, roster, _ = sources
    output = tmp_path / "result"
    report = preflight.run(raw, fcos, roster, output)
    assert report["number_of_same_format_caliper_edges"] == 3
    assert report["number_of_family_disjoint_two_pair_matchings"] == 1
    assert report["number_of_distinct_four_family_sets"] == 1
    assert report["maximum_metadata_pair_count_capped_at_two"] == 2
    assert report["registration_and_field_support_unknown_rows"] == 5
    assert (
        report["registration_or_field_support_eligible_pairs_established"]
        == report["pairs_selected_for_viewing"]
        == 0
    )
    aggregate = (output / "aggregate.json").read_bytes()
    assert b"demo-" not in aggregate
    assert {p.name for p in output.iterdir()} == {
        "aggregate.json",
        "candidates.private.json",
    }
    owner_path = output / "candidates.private.json"
    assert stat.S_IMODE(owner_path.stat().st_mode) == 0o600
    owner = json.loads(owner_path.read_bytes())
    assert owner["aggregate_sha256"] == pairing.sha(aggregate)
    assert {r["slide_id"] for r in owner["candidates"]} == {
        "demo-A",
        "demo-B",
        "demo-C",
        "demo-D",
        "demo-H",
    }
    for row in owner["candidates"]:
        assert (
            row["registration_eligible"]
            is row["field_support_eligible"]
            is row["pre_view_eligible"]
            is None
        )
        assert row["fcos_manifest_tile_count"] == 1100
        assert row["original_E90_bag_count_verified"] is False


def test_predigested_source_and_duplicate_or_wrong_record_rejected(sources, tmp_path):
    raw, fcos, roster_path, scores = sources
    with pytest.raises(ValueError, match="previously verified"):
        preflight.run(raw + b"!", fcos, roster_path, tmp_path / "tampered")
    roster = preflight.load_reference_roster(
        {"reference_roster": {"path": str(roster_path), "sha256": preflight.ROSTER_SHA}}
    )
    train = {k: v for k, v in roster.items() if v["split"] == "train"}
    with pytest.raises(ValueError, match="violates"):
        preflight.predictions(
            as_csv(preflight.PREDICTION_FIELDS, [*scores, scores[0]]), train
        )
    invalid = (*scores[0][:5], "2025/99999-1", *scores[0][6:])
    with pytest.raises(ValueError, match="violates"):
        preflight.predictions(
            as_csv(preflight.PREDICTION_FIELDS, [invalid, *scores[1:]]), train
        )


def test_two_pair_sets_report_shared_family_reuse_and_alternate_pairings():
    def candidate(slide, family, role):
        return {
            "slide_id": slide,
            "normalized_family": family,
            "role": role,
            "file_format": "tiff",
            "recorded_index": "-.30",
        }

    rows = [
        candidate(str(i), str(i), pairing.H1 if i < 2 else pairing.V2) for i in range(4)
    ]
    assert (
        preflight.feasibility(rows)["number_of_family_disjoint_two_pair_matchings"] == 2
    )
    assert preflight.feasibility(rows)["number_of_distinct_four_family_sets"] == 1
    rows[3]["normalized_family"] = rows[0]["normalized_family"]
    assert preflight.feasibility(rows)["maximum_metadata_pair_count_capped_at_two"] == 1
