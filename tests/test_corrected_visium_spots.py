"""GEO spots land on their true TIFF pixels, and reruns re-read them there."""

import csv
import gzip
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy import ndimage

from scripts.ml import audit_e343_lyon_m2_registration as e343
from scripts.ml import audit_e347_lyon_m2_nominal_scale as e347
from scripts.ml import audit_e348_lyon_m2_spot_scores as scoring
from scripts.ml import run_corrected_visium_spots as rerun
from scripts.ml.visium_spot_offset import (
    exchanged_fraction,
    moved_spots,
    offset_correction,
)


# E346 imports its helper as a top-level script module.
sys.modules.setdefault("audit_e343_lyon_m2_registration", e343)
# E380, E381 and E401 need onnxruntime only for the real session.
STUB = types.ModuleType("onnxruntime")
if importlib.util.find_spec("onnxruntime") is None:
    sys.modules["onnxruntime"] = STUB

from scripts.ml import audit_e346_lyon_m2_native_registration as e346  # noqa: E402
from scripts.ml import audit_e371_p13_native_confirmation as e371  # noqa: E402
from scripts.ml import (  # noqa: E402
    audit_e375_p13_focus_and_epithelial_channels as e375,
)
from scripts.ml import audit_e376_lyon_m2_epithelial_channels as e376  # noqa: E402
from scripts.ml import audit_e381_hoibo_m2_p13_focus as e381  # noqa: E402
from scripts.ml import audit_e401_p22_model_grid_blur as e401  # noqa: E402


if sys.modules["onnxruntime"] is STUB:
    del sys.modules["onnxruntime"]


PIN = {"checkpoint_sha256": "a" * 64}


def save(path, value):
    path.write_text(json.dumps(value))
    path.chmod(0o600)
    return e343.sha(path)


def register_synthetic_pair(root):
    """Run E346 on a TIFF that is the full-resolution image rotated by 180 degrees."""
    factor, side = 11, 256
    preview_xy = np.array([120, 110])
    width, height = (preview_xy * factor).tolist()
    noise = np.random.default_rng(0).standard_normal((height, width))
    field = ndimage.gaussian_filter(noise, 12)
    field = 40 + 175 * (field - field.min()) / np.ptp(field)
    full = np.repeat(np.rint(field).astype(np.uint8)[..., None], 3, axis=2)
    boxes = full.reshape(preview_xy[1], factor, preview_xy[0], factor, 3)
    Image.fromarray(np.rint(boxes.mean(axis=(1, 3))).astype(np.uint8)).save(
        root / "preview.png"
    )
    columns, rows = -(-width // side), -(-height // side)
    tiff = np.zeros((rows * side, columns * side, 3), np.uint8)
    tiff[:height, :width] = full[::-1, ::-1]

    tile_bytes = side * side * 3
    end = 8 + rows * columns * tile_bytes
    matrices = [
        [[a, 0], [0, b]] if straight else [[0, a], [b, 0]]
        for straight in (True, False)
        for a in (1, -1)
        for b in (1, -1)
    ]
    lock = {
        "source": {
            "geo_hires_scalef": 1 / factor,
            "native_shape_xy": [width, height],
            "native_tile_side": side,
            "native_tile_columns": columns,
            "native_bytes": end,
            "native_bytes_per_tile": tile_bytes,
            "native_bytes_per_stored_row": side * 3,
            "native_first_payload_byte": 8,
            "native_last_payload_byte_inclusive": end - 1,
        },
        "geometry": {
            "candidate_matrices_xy_order": matrices,
            "scout_max_translation_preview_equivalent_px_per_axis": 5,
            "later_max_translation_from_rounded_scout_preview_equivalent_px_per_axis": 5,
        },
        "landmarks": {"patch_side_preview_px": 21},
        "registration": {
            "minimum_scout_correlation": 0.8,
            "minimum_scout_margin_over_next_orientation": 0.1,
            "minimum_scout_margin_over_next_position_outside_3_px_chebyshev": 0.1,
            "minimum_other_landmark_correlation": 0.8,
            "maximum_fit_residual_euclidean_preview_equivalent_px": 0.2,
            "maximum_each_holdout_residual_euclidean_preview_equivalent_px": 0.2,
        },
        "transport": {
            "max_combined_native_ranges": 1000,
            "max_combined_native_bytes": end,
        },
    }
    protocol = root / "protocol.json"
    points = {
        "scout_fit": [59, 54],
        "fit_1": [25, 25],
        "fit_2": [95, 85],
        "holdout_1": [95, 25],
        "holdout_2": [25, 85],
    }
    centers = e343.offsets(
        lock,
        preview_xy,
        [np.array(points["scout_fit"])],
        np.array(matrices),
        np.zeros(2),
    )
    selection = root / "selection.json"
    base = {
        "protocol": protocol,
        "protocol_sha": save(protocol, lock),
        "selection": selection,
        "preview": root / "preview.png",
    }
    scout = e343.row_plan(lock, centers, 19 * factor, "scout")
    base["selection_sha"] = save(
        selection,
        {
            "phase": "planned_scout",
            "preview_sha256": e343.sha(root / "preview.png"),
            "preview_shape_xy": preview_xy.tolist(),
            "landmarks": {role: {"xy": xy} for role, xy in points.items()},
            "scout": scout,
        },
    )

    def transfer(stage, plans):
        folder = root / stage
        folder.mkdir()
        receipts = []
        for row in (row for plan in plans for row in plan["ranges"]):
            x, y = np.array(row["tile_xy"]) * side
            pixels = tiff[
                y + row["first_stored_row"] : y + row["last_stored_row"] + 1,
                x : x + side,
            ]
            (folder / row["file"]).write_bytes(pixels.tobytes())
            receipts.append(
                {key: row[key] for key in ("file", "bytes", "start", "end_inclusive")}
                | {
                    "status": 206,
                    "content_range": f"bytes {row['start']}-{row['end_inclusive']}/{end}",
                    "sha256": e343.sha(folder / row["file"]),
                }
            )
        save(folder / "receipt.json", {"ranges": receipts})
        return folder / "receipt.json"

    stage2 = root / "stage2.json"
    e346.registration_result(
        SimpleNamespace(
            **base,
            receipt=transfer("scout", [scout]),
            output=stage2,
            stage2_plan=None,
            stage2_sha=None,
        )
    )
    plans = json.loads(stage2.read_text())["confirmation_plans"]
    e346.registration_result(
        SimpleNamespace(
            **base,
            receipt=transfer("confirm", plans.values()),
            output=root / "result.json",
            stage2_plan=stage2,
            stage2_sha=e343.sha(stage2),
        )
    )
    return json.loads((root / "result.json").read_text()), (width, height), 1 / factor


class OffsetTest(unittest.TestCase):
    def test_registered_spots_miss_their_pixel_until_corrected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, native_xy, scale = register_synthetic_pair(root)
            self.assertTrue(result["native_axis_and_origin_verified"])
            affine = result["native_xy_from_geo_fullres_col_row"]

            # GEO positions are pixel indices in the full-resolution image.
            spots = np.array([[300, 400], [700, 420], [500, 900], [1000, 650]])
            names = ("tumor cells", "fibrous tissue") * 2
            rows = [
                {"barcode": f"B{i}", "exact_author_name": name}
                for i, name in enumerate(names)
            ]
            save(
                root / "spots.json",
                {
                    "exact_near_interface_spots": rows[:2],
                    "separated_named_controls": rows[2:],
                },
            )
            with gzip.open(root / "positions.csv.gz", "wt", newline="") as stream:
                writer = csv.writer(stream)
                for i in range(4992):
                    x, y = spots[i] if i < 4 else (0, 0)
                    writer.writerow([f"B{i}", 1, i, 0, y, x])

            def error(offset):
                native, _ = e347.spot_positions(
                    root / "spots.json",
                    root / "positions.csv.gz",
                    affine | {"offset_xy": offset},
                )
                # Edge coordinate of the centre of the rotated pixel.
                return native - (np.array(native_xy) - 1 - spots + 0.5)

            archived = np.array(affine["offset_xy"])
            corrected = archived + offset_correction(affine["matrix"], scale)
            np.testing.assert_allclose(error(archived), -5.0, atol=0.15)
            np.testing.assert_allclose(error(corrected), 0.0, atol=0.15)

    def test_p13_offsets_are_the_artefact(self):
        scale = 0.08851124
        perfect = {
            "translation_xy_preview_equivalent": [0.0, 0.0],
            "interior_peak": True,
            "correlation": 1.0,
        }
        payload = (
            {"exact_new_fit_bytes": 0},
            {
                "loupe_geometry": {"geo_hires_scalef": scale},
                "author_preview_dimensions_xy": [2000, 2000],
            },
            {
                "scores_by_matrix_index": [perfect],
                "best_matrix_index": 0,
                "best_matrix": [[1, 0], [0, 1]],
            },
            {
                "registration": {
                    "maximum_fit_residual_euclidean_preview_equivalent_px": 1,
                    "minimum_other_landmark_correlation": 0.5,
                }
            },
            {"new_fit_ranges": []},
            {"ome_dimensions_xy": [22596, 22596]},
            None,
        )
        matched = dict.fromkeys(e371.FITS, perfect), {}, {}
        with patch.object(e371, "match_roles", return_value=matched):
            fit = e371.fit_stage(None, payload)
        offset = fit["fit_only_candidate_geo_fullres_to_native_xy"]["offset_xy"]
        correction = offset_correction(np.eye(2), scale)
        # A perfect identity registration should not move the spots.
        np.testing.assert_allclose(offset, 5.149, atol=1e-3)
        np.testing.assert_allclose(offset + correction, 0, atol=1e-3)
        # The offsets recorded for E371.
        np.testing.assert_allclose(
            np.array([5.120993, 5.214601]) + correction, 0, atol=0.07
        )

    def test_exchanged_fraction_matches_counted_disks(self):
        y, x = np.mgrid[-40:40:0.05, -40:40:0.05]
        inside = np.hypot(x, y) <= 27.5
        lost = inside & (np.hypot(x - 3.22, y) > 27.5)
        self.assertAlmostEqual(
            exchanged_fraction(3.22, 55), lost.sum() / inside.sum(), places=3
        )


def synthetic_capture(plan="E347"):
    """Build a consistent geometry seal at a coarse 2 um per native pixel."""
    mpp = [1.96, 2.0, 2.04]
    lock = {
        "pins": {scoring.E347_LOCK: "b" * 64},
        "nominal_mpp": mpp,
        "primary_diameter_um": 55,
        "secondary_diameter_native_px": 32,
        "model": PIN,
    }
    centers = {
        name: np.array([500.0 + 800 * i, 500.0])
        for i, name in enumerate(scoring.CONTEXT_IDS)
    }
    offsets = dict.fromkeys(scoring.SPOT_CONTEXT, np.zeros(2))
    offsets |= {
        "adjacent_tumor": np.array([20.3, 5.1]),
        "adjacent_fibrous": np.array([-20.3, -5.1]),
    }
    contexts = {}
    for name, center in centers.items():
        variants = []
        for scale, value in zip(scoring.SCALES, mpp, strict=True):
            lo, hi = scoring.edges(center, value)
            box = scoring.outward(lo, hi)
            variants.append(
                {
                    "hypothesis_id": scale,
                    "mpp_nominal": value,
                    "continuous_bounds_xyxy": np.r_[lo, hi].tolist(),
                    "outward_bounds_xyxy": box.tolist(),
                    "shape_xy": (box[2:] - box[:2]).tolist(),
                    "within_tiff": True,
                }
            )
        contexts[name] = {
            "center_tiff_edge_xy": center.tolist(),
            "maximum_bounds_xyxy": variants[0]["outward_bounds_xyxy"],
            "variants": variants,
        }
    spots = {}
    for name, offset in offsets.items():
        axis, hull = float(np.max(np.abs(offset))), 300.0
        spots[name] = {
            "context_id": scoring.SPOT_CONTEXT[name],
            "center_tiff_edge_xy": (
                centers[scoring.SPOT_CONTEXT[name]] + offset
            ).tolist(),
            "disk_center_hull_margin_native_px": hull,
            "variants": [
                {
                    "hypothesis_id": scale,
                    "radius_native_px": 27.5 / value,
                    "disk_margin_with_guard_native_px": hull - 27.5 / value,
                    "core_margin_nominal_um": scoring.CORE_HALF_UM
                    - axis * value
                    - 27.5,
                }
                for scale, value in zip(scoring.SCALES, mpp, strict=True)
            ],
            "author_pixel_disk_margin_with_guard_native_px": hull - 16,
            "author_pixel_disk_min_core_margin_nominal_um": scoring.CORE_HALF_UM
            - (axis + 16) * mpp[-1],
        }
    geometry = {
        "experiment": plan,
        "lock_sha256": "b" * 64,
        "native_reads_qualified": True,
        "native_bytes_read": 0,
        "optional_author_px_disk_qualified": True,
        "native_fit_residual_guard_px": 0.0,
        "source": {"native_shape_xy": [2600, 1000], "geo_hires_scalef": 0.25},
        "mpp_hypotheses": [
            {"id": scale, "multiplier": factor, "mpp_nominal": value}
            for scale, factor, value in zip(
                scoring.SCALES, (0.98, 1, 1.02), mpp, strict=True
            )
        ],
        "contexts": contexts,
        "spots": spots,
    }
    return geometry, lock


class RerunTest(unittest.TestCase):
    def test_e348_reads_a_painted_spot_at_its_true_centre(self):
        geometry, lock = synthetic_capture()
        # The archived centre is 1.5 px short of the true one on both axes.
        x, y = geometry["spots"]["adjacent_tumor"]["center_tiff_edge_xy"]
        rows, columns = np.mgrid[:1000, :2600] + 0.5
        distance = np.hypot(columns - x - 1.5, rows - y - 1.5)
        tissue = np.clip(27.5 / 2 + 0.5 - distance, 0, 1)
        native = np.repeat(
            np.rint(255 * (1 - tissue)).astype(np.uint8)[..., None], 3, axis=2
        )

        def predictor(_):
            def model(rgb):
                core = rgb[1088:1600, 1088:1600, 0]
                return {scoring.CHANNEL: (1 - core / 255).astype(np.float32)}

            return model

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            crops = {}
            for name, context in geometry["contexts"].items():
                x0, y0, x1, y1 = context["maximum_bounds_xyxy"]
                path = root / f"{name}.png"
                Image.fromarray(native[y0:y1, x0:x1]).save(path)
                path.chmod(0o600)
                crops[name] = {
                    "native_context_png": path.name,
                    "native_context_sha256": e343.sha(path),
                    "maximum_bounds_xyxy": context["maximum_bounds_xyxy"],
                    "rgb_dimensions_xy": [x1 - x0, y1 - y0],
                    "native_tile_row_registration_verified": True,
                }
            pins = {"geometry": save(root / "geometry.json", geometry)}
            pins["crop-manifest"] = save(
                root / "crop-manifest.json",
                {
                    "experiment": "E347",
                    "geometry_sha256": pins["geometry"],
                    "transport_receipt_sha256": "c" * 64,
                    "contexts": crops,
                },
            )
            pins["quality-seal"] = save(
                root / "quality-seal.json",
                {
                    "schema_version": 1,
                    "experiment": "E348",
                    "geometry_sha256": pins["geometry"],
                    "crop_manifest_sha256": pins["crop-manifest"],
                    "independent_he_review_sha256": "d" * 64,
                    "independent_review_closed": True,
                    "masked_roles": True,
                    "masked_model_scores": True,
                    "operator_release": True,
                    "contexts": {
                        name: {
                            "he_quality_pass": True,
                            "native_registration_pass": True,
                        }
                        for name in scoring.CONTEXT_IDS
                    },
                },
            )
            lock |= {
                "e347_exact_geometry_sha256": pins["geometry"],
                "e347_exact_crop_manifest_sha256": pins["crop-manifest"],
            }
            command = ["score", "--assets", str(root)]
            for name, digest in pins.items():
                command += [f"--{name}", str(root / f"{name}.json")]
                command += [f"--{name}-sha256", digest]
            archive = root / rerun.RERUNS["E348-1"][1]

            def start(output):
                rerun.run("E348-1", [*command, "--output", str(output)])

            with (
                patch.object(scoring, "REPORT", root),
                patch.object(scoring, "load_lock", return_value=lock),
                patch.object(scoring, "loaded_model_pin", return_value=PIN),
                patch.object(scoring, "predictor", predictor),
            ):
                with self.assertRaisesRegex(SystemExit, "Missing archived result"):
                    start(root / "early.json")
                with patch.object(
                    sys, "argv", ["e348", *command, "--output", str(archive)]
                ):
                    scoring.main()
                start(root / "rerun.json")
                archived = json.loads(archive.read_text())
            result = json.loads((root / "rerun.json").read_text())

        shift = result["spot_shift_by_context_plan"]["E347"]
        self.assertEqual(shift["shift_native_px_xy"], [1.5, 1.5])
        self.assertEqual(result["contrast_sign_changes"], [])
        for row in result["readouts"]:
            old, new = (
                row[key]["total"]["nominal_55um"]["spot_means"]["adjacent_tumor"]
                for key in ("archived", "corrected")
            )
            self.assertEqual(
                old,
                archived["per_scale"][row["scale"]]["nominal_55um"]["spot_means"][
                    "adjacent_tumor"
                ],
            )
            self.assertGreater(new - old, 0.04)
            if row["scale"] == "base":
                self.assertGreater(new, 0.96)

    def test_dose_readouts_report_a_reversed_contrast(self):
        geometry, lock = synthetic_capture()
        scope = {"geometry_lock_sha256": "b" * 64}
        # Tissue enters the tumour disk and leaves the fibrous disk when both move
        # by +3 um on each axis. Columns are x and one posterior pixel is 0.5 um.
        invasive = np.zeros((512, 512), np.float32)
        for (x, y), side in (((40, 10), 1), ((-40, -10), -1)):
            column, row = (int(2 * (128 + center + side * 20.5)) for center in (x, y))
            invasive[row - 2 : row + 2, column - 2 : column + 2] = 1
        five = np.zeros((5, 512, 512), np.float32)
        five[3], five[0] = invasive, 1 - invasive
        four = np.zeros((1, 1024, 1024, 4), np.float32)
        four[0, 384:640, 384:640, 1] = invasive[::2, ::2]
        four[..., 0] = 1 - four[..., 1]
        grids = dict.fromkeys(scoring.CONTEXT_IDS, np.zeros((1024, 1024, 3), np.uint8))
        radii = {"nominal_55um": 27.5, "author_native_px_disk": 32.0}
        reference = {"per_scale": {"base": dict.fromkeys(radii)}}
        e375_channels = dict(
            zip(e375.CHANNELS, (invasive, invasive, 0 * invasive), strict=True)
        )
        e376_model = SimpleNamespace(
            predict_center=lambda grid, center_pixels: SimpleNamespace(
                probabilities=five
            )
        )
        session = SimpleNamespace(run=lambda names, inputs: (four,))

        def p13(spots):
            return e375.score_dose(
                lambda grid: e375_channels, grids, spots, 2.0, radii, 0.0
            )

        def m2(spots):
            return e376.score_dose(e376_model, grids, spots, 2.0, radii, 0.0)

        def hoibo(spots):
            capture = grids, spots, radii, 2.0, reference
            return e381.evaluate(capture, (session, "in", "out"), 0.0)

        cases = {
            "E375-1": (e375, p13, ["beetle"]),
            "E376-1": (e376, m2, ["beetle"]),
            "E381-1": (e381, hoibo, ["hoibo"]),
            "E401-1": (e401, lambda s: (p13(s), hoibo(s)), ["beetle", "hoibo"]),
        }
        plain = scoring.validate_geometry(geometry, lock, **scope)[1]
        for experiment, (module, call, models) in cases.items():
            with self.subTest(experiment):
                scores, result = self.repeat(experiment, module, call, geometry, lock)
                self.assertEqual(scores, call(plain))
                self.assertEqual(result["experiment"], experiment)
                changes = [
                    row
                    for row in result["contrast_sign_changes"]
                    if row["disk_rule"] == "nominal_55um"
                    and row["channel"].startswith("invasive")
                ]
                self.assertEqual([row["model"] for row in changes], models)
                for row in changes:
                    self.assertEqual(row["pair"], "adjacent")
                    self.assertLess(row["archived"], 0)
                    self.assertGreater(row["corrected"], 0)
        with self.assertRaisesRegex(ValueError, "did not replay"):
            self.repeat("E376-1", e376, m2, geometry, lock, archived={})

    def repeat(self, experiment, module, call, geometry, lock, archived=None):
        """Run the entry point around a worker reduced to one readout."""
        scores = []
        summary = {"experiment": experiment.removesuffix("-1")}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def worker_main():
                _, spots, _, _ = scoring.validate_geometry(
                    geometry, lock, geometry_lock_sha256="b" * 64
                )
                scores.append(call(spots))
                scoring.write(root / "out.json", summary)

            save(
                root / rerun.RERUNS[experiment][1],
                summary if archived is None else archived,
            )
            with (
                patch.object(scoring, "REPORT", root),
                patch.object(module, "main", worker_main),
            ):
                rerun.run(experiment, [])
            return scores[0], json.loads((root / "out.json").read_text())

    def test_a_disk_outside_its_support_is_refused(self):
        geometry, lock = synthetic_capture("E372")
        _, spots, hypotheses, _ = scoring.validate_geometry(
            geometry, lock, experiment="E372", geometry_lock_sha256="b" * 64
        )
        moved, shift = moved_spots(geometry, spots, hypotheses, lock)
        self.assertEqual(shift["shift_native_px_xy"], [-1.5, -1.5])
        np.testing.assert_array_equal(moved["tumor_control"], [-1.5, -1.5])
        geometry["spots"]["tumor_control"]["disk_center_hull_margin_native_px"] = 16.5
        with self.assertRaisesRegex(ValueError, "leaves the landmark hull"):
            moved_spots(geometry, spots, hypotheses, lock)


if __name__ == "__main__":
    unittest.main()
