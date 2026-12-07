"""Synthetic checks for E515 measurement, original fitting and qualification."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from ml.explainability.dataset_mask_assets import _Frame
from scripts.ml.assemble_e492_train_inputs import LOCK_SHA
from scripts.ml.fit_e515_tissue_density import (
    FULL_BASE,
    FULL_DENSITY,
    TISSUE,
    compare,
    fit,
)
from scripts.ml.prepare_e515_tissue_packet import (
    E486_SELECTION_SHA256,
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


def test_native_registration_verifies_actual_evidence():
    original = np.arange(32 * 32, dtype=np.uint8).reshape((32, 32))
    color = np.repeat(original[:, :, None], 3, axis=2)
    wsi = _Frame(256, 256, 0.25, 0.30)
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
        qualification_fixture(root, original, path)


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


def fixture_entry(path):
    data = path.read_bytes()
    return {"file": path.name, "bytes": len(data), "sha256": sha256(data).hexdigest()}


def fixture_samples(path, pixels):
    np.save(path, pixels)
    return fixture_entry(path)


def qualification_fixture(root, tissue, tissue_path):
    rgb = np.arange(16 * 16 * 3, dtype=np.uint8).reshape((16, 16, 3))
    rgb_entry = fixture_samples(root / "rgb.npy", rgb)
    edge_samples = {
        "right": {
            "native_roi": [30, 0, 2, 2],
            "samples": fixture_samples(root / "right.npy", tissue[0:2, 30:32]),
        },
        "bottom": {
            "native_roi": [0, 30, 2, 2],
            "samples": fixture_samples(root / "bottom.npy", tissue[30:32, 0:2]),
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
    e486_members = []
    for i, fmt in enumerate(["mrxs"] * 3 + ["tiff"] * 3):
        source = f"synthetic/slide-{i}.{fmt}"
        row = {
            "id": f"slide-{i}",
            "format": fmt,
            "wsi_source": f"/mnt/{source}",
            "wsi_dimensions": [256, 256],
            "wsi_pitch": [0.25, 0.30],
            "artifacts": {"tissue": fixture_entry(tissue_path)},
        }
        rows.append(row)
        fingerprint = source_member_sha256(row)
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
                    "foreground_and_background_l0": [[8, 8], [0, 0]],
                },
                "near_boundary": edge_samples,
                "overlap": {
                    "source": "independent_lossless_native_tissue",
                    "scores": fixture_entry(scores),
                },
            }
        )
        e486_members.append({"original_production_raster_locators": {"wsi": source}})
    qualification = {
        "experiment": "E515",
        "source_lock_sha256": LOCK_SHA,
        "inventory_sha256": "fixture",
        "e486_selection_sha256": E486_SELECTION_SHA256,
        "controls": receipts,
    }
    frozen_controls = {"experiment": "E486", "members": e486_members}
    verify_qualification(root, qualification, rows, "fixture", frozen_controls)
    try:
        verify_qualification(
            root, qualification | {"controls": []}, rows, "fixture", frozen_controls
        )
    except ValueError as error:
        assert "outcome-blind mixed-format controls" in str(error)
    else:
        raise AssertionError("A placeholder qualification must fail")
    edge_samples["bottom"]["samples"] = fixture_samples(
        root / "wrong.npy", np.zeros((2, 2), dtype=np.uint8)
    )
    try:
        verify_qualification(root, qualification, rows, "fixture", frozen_controls)
    except ValueError as error:
        assert "raster edge differs" in str(error)
    else:
        raise AssertionError(
            "A mismatched edge must fail even with a valid file digest"
        )
