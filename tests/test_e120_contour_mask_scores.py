import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from shapely import box, union_all
from shapely.geometry import Polygon, mapping

from scripts.ml import audit_e120_contour_mask_scores as audit
from scripts.ml import validate_e119_contour_return as contour


def near(actual, expected):
    assert math.isclose(actual, expected, abs_tol=1e-12, rel_tol=0), (actual, expected)


def annotations(**regions):
    return {name: regions.get(name, union_all([])) for name in contour.CLASSES}


def unit_grid():
    return audit.GridGeometry(
        (4, 3), (3, 2), (1.0, 1.5), (2.0, 3.0), ((0.25, 0.5), (2.25, 2.0))
    )


def test_fractional_anisotropic_grid_hole_and_shared_quality():
    geometry = unit_grid()
    planes = np.array([[[0.8, 0.6, 1], [0.5, 0.2, 1]], [[0.2, 0.4, 0], [0.5, 0.8, 0]]])
    epithelial = box(0, 0, 2, 3).difference(box(0.5, 1.5, 1, 2.5))
    first = annotations(
        epithelial_looking_definite=epithelial,
        collagen_rich_stroma=box(2, 0, 3.5, 3),
        cohesive_unresolved=box(3.5, 0, 4, 3),
        artifact_ungradable=box(0, 0, 0.5, 2),
    )
    second = first | {"artifact_ungradable": box(0.25, 1, 0.75, 2.5)}
    scored = audit.score_field(
        geometry, planes, [("reviewed", first), ("reviewed", second)]
    )
    expected_px2 = {
        "all": [[1, 2, 0.5], [2, 4, 1]],
        "epithelial_looking_definite": [[1, 0.5, 0], [1.75, 1, 0]],
        "collagen_rich_stroma": [[0, 1.5, 0], [0, 3, 0]],
        "cohesive_unresolved": [[0, 0, 0.5], [0, 0, 1]],
        "unannotated": [[0, 0, 0], [0.25, 0, 0]],
    }
    assert scored["native_area_um2"] == 18
    assert scored["quality_excluded_area_um2"] == 2.25
    assert scored["readers"][0] == scored["readers"][1]
    reader = scored["readers"][0]
    overall = scored["all_gradable"]
    all_area = np.array(expected_px2["all"]) * 1.5
    total_mass = (planes * all_area).sum(axis=(1, 2))
    for label, pixels in expected_px2.items():
        actual = overall if label == "all" else reader["regions"][label]
        area = np.array(pixels) * 1.5
        near(actual["area_um2"], area.sum())
        for plane, channel, mass in zip(
            planes, audit.CHANNELS, total_mass, strict=True
        ):
            expected = (area * plane).sum()
            measured = actual["channels"][channel]
            near(measured["probability_mass_um2"], expected)
            near(measured["mean_probability"], expected / area.sum())
            near(measured["fraction_of_gradable_probability_mass"], expected / mass)
    no_area = reader["regions"]["background_other"]["channels"]["tumor"]
    assert no_area == {
        "probability_mass_um2": 0,
        "mean_probability": None,
        "fraction_of_gradable_probability_mass": 0,
    }
    sensitivity = reader["sensitivity_epithelial_definite_plus_cohesive_unresolved"]
    near(sensitivity["area_um2"], (4.25 + 1.5) * 1.5)
    near(
        sensitivity["channels"]["tumor"]["probability_mass_um2"],
        reader["regions"]["epithelial_looking_definite"]["channels"]["tumor"][
            "probability_mass_um2"
        ],
    )


def test_triangle_full_exclusion_zero_mass_and_wrong_calibration():
    geometry = unit_grid()
    planes = np.stack((np.ones((2, 3)), np.zeros((2, 3))))
    triangle = Polygon([(0, 0), (1.5, 0), (0, 1)])
    ready = annotations(epithelial_looking_definite=triangle)
    score = audit.score_field(geometry, planes, [("reviewed", ready)])
    triangle_score = score["readers"][0]["regions"]["epithelial_looking_definite"]
    near(triangle_score["area_um2"], 1.125)
    assert triangle_score["channels"]["stroma"]["mean_probability"] == 1
    assert triangle_score["channels"]["tumor"]["mean_probability"] == 0
    assert (
        triangle_score["channels"]["tumor"]["fraction_of_gradable_probability_mass"]
        is None
    )
    gone = audit.score_field(
        geometry, planes, [("reviewed", ready), ("ungradable", annotations())]
    )
    assert gone["all_gradable"]["area_um2"] == 0
    assert gone["all_gradable"]["fraction_of_gradable_area"] is None
    assert gone["all_gradable"]["channels"]["tumor"]["mean_probability"] is None
    assert gone["quality_excluded_area_um2"] == gone["native_area_um2"]
    with unittest.TestCase().assertRaisesRegex(
        ValueError, "pitch and verified grid bounds"
    ):
        replace(geometry, native_mpp_xy=(1, 1.6))
    with unittest.TestCase().assertRaisesRegex(
        ValueError, "calibrated, finite probability planes"
    ):
        audit.score_field(geometry, planes[..., :-1], [("reviewed", ready)])


def json_bytes(path, value):
    raw = json.dumps(value, sort_keys=True).encode()
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    path.write_bytes(raw)
    return frozen_hash(raw)


def frozen_hash(raw):
    return audit.frozen.sha256(raw)


def make_reader(path):
    path.mkdir(mode=0o700)
    rows = (
        "field_id,review_status,notes\n"
        + "".join(f"{a},reviewed,\n" for a in contour.ALIASES)
    ).encode()
    (path / "review.csv").write_bytes(rows)
    fields = {}
    for alias in contour.ALIASES:
        forms = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": mapping(box(0, 0, 1344, 672)),
                    "properties": {"classification": {"name": "collagen_rich_stroma"}},
                }
            ],
        }
        fields[alias] = {
            "review_status": "reviewed",
            "geojson_sha256": json_bytes(path / f"{alias}.geojson", forms),
            "excluded_px2": 0,
            "gradable_px2": 1344**2,
            "unannotated_gradable_px2": 1344**2 / 2,
            "primary_class_gradable_px2": {
                name: 1344**2 / 2 if name == "collagen_rich_stroma" else 0
                for name in contour.PRIMARY
            },
        }
    seal = path / "contour-validation.json"
    digest = json_bytes(
        seal,
        {
            "experiment": "E119",
            "status": "blinded_contour_geometry_validated",
            "packet_manifest_sha256": audit.PACKET_SHA,
            "review_csv_sha256": frozen_hash(rows),
            "fields": fields,
        },
    )
    return seal, digest


def test_changed_geojson_and_status_rejected_before_private_route():
    with TemporaryDirectory() as work, patch.object(audit, "bind_geometry") as bind:
        root = Path(work)
        seal, digest = make_reader(root / "reader")
        assert len(audit.read_sealed_reader(seal, digest)) == 4
        for name in ("C01.geojson", "review.csv"):
            path = seal.parent / name
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with unittest.TestCase().assertRaisesRegex(
                ValueError, "Pinned E113 input differs"
            ):
                audit.run(
                    SimpleNamespace(
                        output=root / "never.json",
                        annotation_seal=[seal],
                        annotation_sha256=[digest],
                    )
                )
            path.write_bytes(original)
        bind.assert_not_called()
        assert not (root / "never.json").exists()


def synthetic_geometry(tmp_path):
    """Use E113's real metadata code on small fabricated maps and four contours."""
    e110, e81, e89 = (tmp_path / name for name in ("e110", "e81", "e89"))
    pitch, native_mpp, grid_shape = [0.5, 0.5], [1 / 1024, 1 / 512], [4, 6]
    side_um = [1344 * value for value in native_mpp]
    radial = [128, 64, 128 + 1344, 64 + 1344]
    old, reg, records, cases, route, maps = [], [], [], [], {}, []
    for index, alias in enumerate(contour.ALIASES, 1):
        parent = f"field-{index}"
        slot = f"fabricated-{(index + 1) // 2}"
        role = "high" if index % 2 else "low"
        source_id = f"no-image-{slot}"
        target = {
            "existing_context_field": parent,
            "direction": role,
            "native_mpp_xy": native_mpp,
            "native_l0_box_xyxy": radial,
            "exact_future_url": f"https://example.invalid/?slide_id={source_id}",
        }
        if index % 2:
            cases.append({"source_slot": slot, "rois": []})
        cases[-1]["rois"].append(target)
        old.append(
            {
                "field": parent,
                "alias": slot,
                "source_id": source_id,
                "l1_mpp": [2 * n for n in native_mpp],
                "center_um": [1, 1.5],
            }
        )
        reg.append(
            {
                "field": parent,
                "alias": slot,
                "model_spacing_um": 0.5,
                "center_um": [1, 1.5],
                "core_origin_um": [0, 0],
                "source_sha256": f"reference-{index}",
            }
        )
        records.append(
            {
                "sealed_l1_native_reference_sha256": f"reference-{index}",
                "status": "verified_native_registration",
                "fixed_beats_shift_and_mirror": True,
                "native_mpp_verified_relative_to_L1": True,
                "native_mpp_xy_from_source_metadata": native_mpp,
                "native_capture_size_xy": [1344, 1344],
                "physical_native_crop_side_um_xy": side_um,
                "sealed_native_png_sha256": f"no-png-{index}",
            }
        )
        route[alias] = {
            "native_source_ordinal": index,
            "private_pair_slot": slot,
            "protected_evidence_direction": role,
            "native_mpp_xy": native_mpp,
            "original_png_sha256": f"no-png-{index}",
        }
        archive = e89 / "posteriors" / f"{parent}-stroma-tumor.npz"
        archive.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        np.savez(
            archive,
            probabilities=np.broadcast_to(
                np.array([0.75, 0.25], dtype=np.float32)[:, None, None], (2, 6, 4)
            ),
        )
        maps.append(
            {
                "field": parent,
                "posterior_path": archive.name,
                "posterior_sha256": frozen_hash(archive.read_bytes()),
            }
        )
    plan_sha = json_bytes(
        e110 / "native-request-plan.private.json", {"case_packets": cases}
    )
    native_sha = json_bytes(
        e110 / "locked-native-batch/verified-source-crops.private.json",
        {
            "input_request_plan_sha256": plan_sha,
            "status": "verified_all_twelve",
            "ordered_verified_sources": [
                r | {"input_request_plan_sha256": plan_sha} for r in records
            ],
        },
    )
    old_sha = json_bytes(e81 / "request-plan.private.json", {"fields": old})
    reg_sha = json_bytes(
        e81 / "registered/ready-manifest.json",
        {"fields": reg, "request_plan_sha256": old_sha},
    )
    posterior_sha = json_bytes(
        e89 / "posteriors/manifest.json", {"fields_sha256": reg_sha, "fields": maps}
    )
    lock = tmp_path / "lock.json"
    lock_sha = json_bytes(
        lock,
        {
            "pins": {
                "e110_request_plan": plan_sha,
                "e110_verified_native_registrations": native_sha,
                "e81_request_plan": old_sha,
                "e81_registered_fields": reg_sha,
                "e89_stroma_tumor_inference": posterior_sha,
            },
            "expected_regions": 4,
            "scoring_grid_mpp_xy": pitch,
            "scoring_grid_shape_xy": grid_shape,
            "native_roi_shape_xy": [1344, 1344],
            "input_groups": {"e89": [{"name": "stroma"}, {"name": "tumor"}]},
            "numeric_checks": {"physical_area_absolute_tolerance_um2": 1e-7},
        },
    )
    blind_route = tmp_path / "route.json"
    route_sha = json_bytes(
        blind_route,
        {
            "blinded_packet_manifest_sha256": audit.PACKET_SHA,
            "source_e117_exact_join_sha256": audit.JOIN_SHA,
            "native_source_verified_sha256": native_sha,
            "protected_route": route,
        },
    )
    args = SimpleNamespace(
        e110=e110, e81=e81, e89=e89, e113_lock=lock, route=blind_route
    )
    return args, route_sha, lock_sha


def test_four_field_execution_uses_e113_geometry_on_fabricated_archives():
    with TemporaryDirectory() as work:
        root = Path(work)
        args, route_sha, lock_sha = synthetic_geometry(root)
        args.output = root / "scores.json"
        seal, digest = make_reader(root / "reader")
        args.annotation_seal = [seal]
        args.annotation_sha256 = [digest]
        with (
            patch.object(audit, "ROUTE_SHA", route_sha),
            patch.object(audit.frozen, "LOCK_SHA", lock_sha),
        ):
            audit.run(args)
            replay = root / "replay.json"
            original = args.output
            args.output = replay
            audit.run(args)
            assert replay.read_bytes() == original.read_bytes()
        result = json.loads(args.output.read_bytes())
        assert set(result["fields"]) == set(contour.ALIASES)
        assert len(result["protected_evidence_order_for_pairs"]) == 2
        for field in result["fields"].values():
            near(field["all_gradable"]["channels"]["tumor"]["mean_probability"], 0.25)
            stroma = field["readers"][0]["regions"]["collagen_rich_stroma"]
            near(stroma["fraction_of_gradable_area"], 0.5)
        raw_route = json.loads(args.route.read_bytes())
        raw_route["protected_route"]["C04"]["native_mpp_xy"] = [1, 1]
        altered_sha = json_bytes(args.route, raw_route)
        args.output = root / "bad-grid.json"
        with (
            patch.object(audit, "ROUTE_SHA", altered_sha),
            patch.object(audit.frozen, "LOCK_SHA", lock_sha),
            patch.object(audit.np, "load") as opened_posterior,
            unittest.TestCase().assertRaisesRegex(ValueError, "alias calibration"),
        ):
            audit.run(args)
        opened_posterior.assert_not_called()
        assert not args.output.exists()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(test)
        for test in (
            test_fractional_anisotropic_grid_hole_and_shared_quality,
            test_triangle_full_exclusion_zero_mass_and_wrong_calibration,
            test_changed_geojson_and_status_rejected_before_private_route,
            test_four_field_execution_uses_e113_geometry_on_fabricated_archives,
        )
    )
