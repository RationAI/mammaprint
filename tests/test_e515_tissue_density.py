"""Synthetic checks for E515 measurement, original fitting and qualification."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tifffile

from ml.explainability.dataset_mask_assets import _Frame
from scripts.ml import prepare_e515_tissue_packet as packet
from scripts.ml.assemble_e492_train_inputs import FORMAT_ROOTS, LOCK_SHA, array_digest
from scripts.ml.e147_cluster_feature_contract import canonical_sha
from scripts.ml.fit_e515_tissue_density import (
    FULL_BASE,
    FULL_DENSITY,
    TISSUE,
    compare,
    fit,
)
from scripts.ml.prepare_e515_control_panel import (
    FCOS_SELECTION_DIGEST,
    choose_panel,
    original_training_rows,
)
from scripts.ml.prepare_e515_tissue_packet import (
    native_tissue,
    source_member_sha256,
    verify_qualification,
)
from scripts.ml.recount_fcos_tissue import FIELD, recount
from scripts.ml.run_e492_nested_optimus_mitosis import OPTIMUS, Training
from scripts.ml.run_e514_h1_cap_density import fit_pair


def field(gx, gy, *, sample=True, read_ok=True, fraction=1.0):
    return {
        "gx": gx,
        "gy": gy,
        "x0": gx * FIELD,
        "y0": gy * FIELD,
        "sample": sample,
        "read_ok": read_ok,
        "cancer_fraction": fraction,
        "cancer_fraction_p30": fraction,
        "cancer_fraction_p70": fraction,
        "cancer_mm2": fraction * (FIELD * 0.25 / 1000) ** 2,
    }


def detection(field_index, x, y, score, *, value=200):
    return {
        "field": field_index,
        "x": x,
        "y": y,
        "score": score,
        "cancer_value": value,
        "in_cancer": value >= 128,
    }


def test_recount_preserves_legacy_counts_and_areas():
    cm5 = np.array([[200, 200], [200, 200]], dtype=np.uint8)
    tissue = np.ones((8, 8), dtype=np.uint8)
    tissue[:, 2:4] = 0
    fields = [field(0, 0), field(1, 0, sample=False), field(0, 1, read_ok=False)]
    detections = [
        detection(0, 511.5, 800, 0.8),
        detection(0, 512, 800, 0.9),
        detection(0, 2, 4, 0.548),
        detection(1, 1200, 800, 0.9),
    ]
    source = {
        "wsi_dimensions": (2048, 2048),
        "wsi_pitch": (0.25, 0.3),
        "tissue_pitch": (64, 76.8),
    }
    result = recount(fields, detections, cm5, tissue, **source)
    assert result.original_count == 2
    assert result.tissue_count == 1
    assert result.tissue_area == result.original_area / 2
    assert result.physical_tissue_cancer_area == result.physical_cancer_area / 2
    identity = recount(fields, detections, cm5, np.ones_like(tissue), **source)
    assert (identity.original_count, identity.original_area) == (
        identity.tissue_count,
        identity.tissue_area,
    )
    empty = recount(fields, detections, cm5, np.zeros_like(tissue), **source)
    assert (empty.tissue_count, empty.tissue_area) == (0, 0)
    try:
        recount(fields, detections, cm5, tissue[:, :3], **source)
    except ValueError as error:
        assert "registered mask canvas" in str(error)
    else:
        raise AssertionError("A clipped mask must fail")
    shifted = cm5.copy()
    shifted[0, 0] = 201
    try:
        recount(fields, detections, shifted, tissue, **source)
    except ValueError as error:
        assert "candidate-center CM5" in str(error)
    else:
        raise AssertionError("A changed original candidate center must fail")


def test_fit_reproduces_e492_and_handles_constant_coverage():
    generator = np.random.default_rng(42)
    n = 100
    x = generator.normal(size=(n, 24)).astype(np.float32)
    target = np.tile([-0.5, 0.5], n // 2) + generator.normal(0, 0.05, size=n)
    density = generator.uniform(0, 2, n)
    formats = generator.choice(["mrxs", "tiff"], n)
    years = generator.choice([2023, 2024, 2025, 2026], n)
    training = Training(
        np.array([f"fixture-{i}" for i in range(n)]),
        np.array([f"family-{i}" for i in range(n)]),
        np.tile(np.arange(1, 6), n // 5),
        target,
        formats,
        years,
        density,
        {"l1_optimus_1": x},
    )
    # One family spans two folds and must be excluded from each opposing fit.
    training = replace(
        training,
        families=np.concatenate((training.families[:-1], training.families[:1])),
    )
    base, raw = fit_pair(
        x, target, training.families, training.folds, formats, years, density
    )
    retention = generator.uniform(0.5, 1, n)
    reference = {OPTIMUS: base, OPTIMUS + "_mitosis": raw}
    scores, parity, nonestimable = fit(training, density, retention, reference)
    assert np.array_equal(scores[FULL_BASE], base)
    assert np.array_equal(scores[FULL_DENSITY], raw)
    assert np.array_equal(scores[TISSUE], raw)
    assert set(parity["max_absolute_difference"].values()) == {0.0}
    assert not nonestimable
    identical, null_parity, null_folds = fit(training, density, np.ones(n), reference)
    assert set(identical) == {FULL_BASE, FULL_DENSITY, TISSUE}
    assert null_folds == [1, 2, 3, 4, 5]
    np.testing.assert_array_equal(identical[TISSUE], identical[FULL_DENSITY])
    assert null_parity == parity


def test_native_registration_verifies_actual_evidence(monkeypatch):
    original = np.arange(128 * 128, dtype=np.uint8).reshape((128, 128))
    color = np.repeat(original[:, :, None], 3, axis=2)
    wsi = _Frame(1024, 1024, 0.25, 0.30)
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        path = root / "fixture.tiff"
        tifffile.imwrite(
            path,
            color,
            photometric="rgb",
            tile=(16, 16),
            compression="deflate",
            resolution=(5000, 100000 / 24),
            resolutionunit="CENTIMETER",
        )
        with native_tissue(path, wsi) as (raster, pitch):
            np.testing.assert_allclose(pitch, (2.0, 2.4), rtol=1e-10)
            np.testing.assert_array_equal(raster[27:32, 9:19], original[27:32, 9:19])
        qualification_fixture(root, original, path, monkeypatch)


def test_archived_empty_or_null_overlap_is_rejected():
    np.testing.assert_array_equal(
        packet.retained_tissue_fractions([{"255": 1.0}, {"0": 0.25, "255": 0.75}]),
        [1.0, 0.75],
    )
    for missing in (None, {}):
        with pytest.raises(ValueError, match="no readable tissue overlap"):
            packet.retained_tissue_fractions([{"255": 1.0}, missing])


def test_archived_l2_uses_the_recorded_fractional_downsample(monkeypatch, tmp_path):
    wsi = _Frame(256, 257, 0.25, 0.30)
    factor = 4.125
    expected_pitch = (factor * wsi.mpp_x, factor * wsi.mpp_y)
    geometry = {
        "level": 2,
        "downsample": factor,
        "mpp_x": expected_pitch[0],
        "mpp_y": expected_pitch[1],
        "extent_x": 62,
        "extent_y": 62,
        "tile_extent_x": 224,
        "tile_extent_y": 224,
        "stride_x": 112,
        "stride_y": 112,
    }
    xy = np.array([[0, 0], [112, 0]])
    fractions = np.array([0.75, 1.0])

    def replay(path, coordinates, pitch):
        assert path == tmp_path / "synthetic.tiff"
        assert pitch == expected_pitch
        np.testing.assert_array_equal(coordinates, xy)
        return fractions

    monkeypatch.setattr(packet, "historical_l2_overlap", replay)
    packet.verify_archived_l2(
        wsi, tmp_path / "synthetic.tiff", (geometry, xy, fractions)
    )
    for wrong in ({"downsample": 4.0}, {"downsample": float("inf")}, {"extent_y": 64}):
        with pytest.raises(ValueError, match="geometry disagrees"):
            packet.verify_archived_l2(
                wsi, tmp_path / "synthetic.tiff", (geometry | wrong, xy, fractions)
            )


def test_full_coverage_null_cannot_pass_promotion():
    rng = np.random.default_rng(42)
    n = 1428
    ids = np.array([f"synthetic-{i}" for i in range(n)])
    target = np.tile([-0.5, 0.5], n // 2)
    training = Training(ids, ids, np.ones(n), target, ids, np.ones(n), np.ones(n), {})
    base = target + rng.normal(0, 0.7, n)
    raw = target + rng.normal(0, 0.6, n)
    report = compare(training, {FULL_BASE: base, FULL_DENSITY: raw, TISSUE: raw.copy()})
    contrast = report["comparisons"][f"{TISSUE}_vs_{FULL_DENSITY}"]
    assert contrast["delta_auroc"] == contrast["delta_index_mae"] == 0
    assert contrast["at_662"]["common_answered"] == 662
    assert contrast["at_662"]["strong_high_risk"]["introduced"] == 0
    assert contrast["at_662"]["strong_high_risk"]["corrected"] == 0
    assert not report["passes_promotion"]


def test_control_panel_reads_locked_training_metadata_only(tmp_path):
    roster = tmp_path / "roster.csv"
    fcos = tmp_path / "fcos.json"
    ids = [f"fixture-{i}" for i in range(10)]
    records = [f"2025/{i}-1" for i in range(len(ids))]
    records[5] = "2025/0-2"
    folds = [1] * len(ids)
    formats = ["mrxs"] * 5 + ["tiff"] * 5
    header = "slide_id,split,record_num,fold\n"
    roster.write_text(
        header
        + "".join(
            f"{slide},train,{record},{fold}\n"
            for slide, record, fold in zip(ids, records, folds, strict=True)
        )
        + "ignored, val,2025/100-1,0\n"
    )
    metadata = {
        "level": 1,
        "cap": 3000,
        "seed": 42,
        "digest": FCOS_SELECTION_DIGEST,
        "slides": [
            {
                "slide_id": slide,
                "path": str(FORMAT_ROOTS[f".{fmt}"] / f"{slide}.{fmt}"),
                "tile_count": 10,
                "level": 1,
                "status": "selected",
                "split": "train",
            }
            for slide, fmt in zip(ids, formats, strict=True)
        ]
        + [{"split": "test", "unread_outcome": "fixture"}],
    }
    fcos.write_text(json.dumps(metadata))
    families = [record.split("-")[0] for record in records]
    lock = {
        "original_roster_sha256": fixture_entry(roster)["sha256"],
        "detector_selection_manifest_sha256": fixture_entry(fcos)["sha256"],
        "training_rows": len(ids),
        "canonical_training_order_sha256": canonical_sha(ids),
        "canonical_raw_records_sha256": canonical_sha(records),
        "canonical_family_order_sha256": canonical_sha(families),
        "normalized_family_count": len(set(families)),
        "format_array_sha256": array_digest(np.array(formats, dtype="<U4")),
        "canonical_folds_sha256": array_digest(np.array(folds, dtype="<i8")),
        "accession_year_array_sha256": array_digest(
            np.full(len(ids), 2025, dtype="<i8")
        ),
    }
    rows = original_training_rows(roster, fcos, lock)
    picks = choose_panel(rows)
    assert picks == choose_panel(list(reversed(rows)))
    assert [row["format"] for row in picks] == ["mrxs"] * 3 + ["tiff"] * 3
    assert len({row["family"] for row in picks}) == 6
    assert {row["id"] for row in rows} == set(ids)
    with pytest.raises(ValueError, match="three distinct"):
        choose_panel([row for row in rows if row["format"] == "mrxs"])
    metadata["slides"][0]["path"] = "/wrong-path/fixture-0.mrxs"
    fcos.write_text(json.dumps(metadata))
    lock["detector_selection_manifest_sha256"] = fixture_entry(fcos)["sha256"]
    with pytest.raises(ValueError, match="disagrees with E492"):
        original_training_rows(roster, fcos, lock)


def fixture_entry(path):
    data = path.read_bytes()
    return {"file": path.name, "bytes": len(data), "sha256": sha256(data).hexdigest()}


def fixture_samples(path, pixels):
    np.save(path, pixels)
    return fixture_entry(path)


def qualification_fixture(root, tissue, tissue_path, monkeypatch):
    rgb = np.arange(16 * 16 * 3, dtype=np.uint8).reshape((16, 16, 3))
    rgb_entry = fixture_samples(root / "rgb.npy", rgb)
    edge_samples = {
        "interior": {
            "native_roi": [3, 5, 2, 2],
            "samples": fixture_samples(root / "interior.npy", tissue[5:7, 3:5]),
        },
        "right": {
            "native_roi": [64, 32, 64, 64],
            "samples": fixture_samples(root / "right.npy", tissue[32:96, 64:128]),
        },
        "bottom": {
            "native_roi": [32, 64, 64, 64],
            "samples": fixture_samples(root / "bottom.npy", tissue[64:128, 32:96]),
        },
    }
    overlaps = [
        {
            "native_roi": [x, 0, 1, 1],
            "foreground_fraction": float(x),
            "samples": fixture_samples(
                root / f"overlap-{x}.npy", tissue[0:1, x : x + 1]
            ),
        }
        for x in (0, 1)
    ]
    rows = []
    receipts = []
    selection_rows = []
    l2_slides, l2_tiles = [], []
    for i, fmt in enumerate(["mrxs"] * 3 + ["tiff"] * 3):
        source = f"synthetic/slide-{i}.{fmt}"
        row = {
            "id": f"slide-{i}",
            "format": fmt,
            "wsi_source": f"/mnt/{source}",
            "wsi_dimensions": [1024, 1024],
            "wsi_pitch": [0.25, 0.30],
            "artifacts": {"tissue": fixture_entry(tissue_path)},
        }
        rows.append(row)
        selection_rows.append(
            {
                "training_ordinal": i,
                "id": row["id"],
                "family": f"2025/{i}",
                "format": fmt,
                "wsi_source": row["wsi_source"],
            }
        )
        l2_slides.append(
            {
                "id": i,
                "path": row["wsi_source"],
                "level": 2,
                "mpp_x": 1.0,
                "mpp_y": 1.2,
                "extent_x": 256,
                "extent_y": 256,
                "tile_extent_x": 224,
                "tile_extent_y": 224,
                "stride_x": 112,
                "stride_y": 112,
                "downsample": 4,
            }
        )
        l2_tiles.extend(
            [
                {"slide_id": i, "x": 112, "y": 0, "tissue_overlap": 1.0},
                {"slide_id": i, "x": 0, "y": 0, "tissue_overlap": 0.75},
            ]
        )
        fingerprint = source_member_sha256(row)
        review = root / f"landmark-{i}.json"
        review.write_text(
            json.dumps(
                {
                    "scope": "native_he_then_masks_no_outcomes",
                    "source_member_sha256": fingerprint,
                    "rgb_sha256": rgb_entry["sha256"],
                    "l0_roi": [0, 0, 16, 16],
                    "foreground_and_background_l0": [[8, 8], [0, 0]],
                }
            )
        )
        scores = root / f"overlap-{i}.json"
        scores.write_text(
            json.dumps({"source_member_sha256": fingerprint, "windows": overlaps})
        )
        receipts.append(
            {
                "training_ordinal": i,
                "source_member_sha256": fingerprint,
                "landmark": {
                    "wsi_source": row["wsi_source"],
                    "l0_roi": [0, 0, 16, 16],
                    "rgb": rgb_entry,
                    "blinded_review": fixture_entry(review),
                },
                "first_ifd": edge_samples,
                "overlap": {
                    "source": "independent_lossless_native_tissue",
                    "scores": fixture_entry(scores),
                },
            }
        )
    l2_slides.append(
        l2_slides[0] | {"id": 6, "path": "unselected-fixture", "level": 99}
    )
    l2_tiles.append({"slide_id": 6, "x": 0, "y": 0, "tissue_overlap": -500.0})
    l2_assets = {}
    for role, data in (("slides", l2_slides), ("tiles", l2_tiles)):
        file = root / f"{role}.parquet"
        pq.write_table(pa.Table.from_pylist(data), file)
        l2_assets[role] = fixture_entry(file) | {
            "run_id": packet.ORIGINAL_L2_TILER,
            "artifact": f"{packet.L2_TILING}/{role}.parquet",
        }
    monkeypatch.setattr(
        packet,
        "L2_ARTIFACT_BYTES",
        {role: entry["bytes"] for role, entry in l2_assets.items()},
    )

    def replay(fixture_path, xy, pitch):
        assert fixture_path == tissue_path
        np.testing.assert_array_equal(xy, [[0, 0], [112, 0]])
        assert pitch == (1.0, 1.2)
        return np.array([0.75, 1.0])

    monkeypatch.setattr(packet, "historical_l2_overlap", replay)
    panel = {"controls": choose_panel(selection_rows)}
    qualification = {
        "experiment": "E515",
        "source_lock_sha256": LOCK_SHA,
        "inventory_sha256": "fixture",
        "control_panel_sha256": "panel",
        "controls": [receipts[row["training_ordinal"]] for row in panel["controls"]],
        "production_l2": l2_assets,
    }
    assert (
        verify_qualification(root, qualification, rows, "fixture", panel, "panel") == 12
    )
    with pytest.raises(ValueError, match="outcome-blind mixed-format controls"):
        verify_qualification(
            root, qualification | {"controls": []}, rows, "fixture", panel, "panel"
        )
    with pytest.raises(ValueError, match="exact inventory and control selection"):
        verify_qualification(
            root, qualification, rows, "different-inventory", panel, "panel"
        )
    with pytest.raises(ValueError, match="exact inventory and control selection"):
        verify_qualification(
            root, qualification, rows, "fixture", panel, "different-panel"
        )
    monkeypatch.setattr(
        packet, "historical_l2_overlap", lambda *_: np.array([1.0, 1.0])
    )
    with pytest.raises(ValueError, match="tissue overlaps did not reproduce"):
        verify_qualification(root, qualification, rows, "fixture", panel, "panel")
    monkeypatch.setattr(packet, "historical_l2_overlap", replay)
    bottom = edge_samples["bottom"]
    corner = {
        "native_roi": [64, 64, 64, 64],
        "samples": fixture_samples(root / "corner.npy", tissue[64:128, 64:128]),
    }
    edge_samples["bottom"] = corner
    with pytest.raises(ValueError, match="distinct preregistered native edge windows"):
        verify_qualification(root, qualification, rows, "fixture", panel, "panel")
    edge_samples["bottom"] = bottom
    edge_samples["bottom"]["samples"] = fixture_samples(
        root / "wrong.npy", np.zeros((64, 64), dtype=np.uint8)
    )
    with pytest.raises(ValueError, match="first-IFD window differs"):
        verify_qualification(root, qualification, rows, "fixture", panel, "panel")
