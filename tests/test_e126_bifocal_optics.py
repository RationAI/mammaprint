import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile

from scripts.ml import audit_e126_bifocal_optics as audit


def write_stack(
    path, size=(34, 30), n=21, xy=(0.75, 1.25), units=("µm", "µm"), **overrides
):
    width, height = size
    y, x = np.indices((height, width))
    dark = ((x + y) % 4 < 2).astype(np.uint8)
    roi = np.stack((90 + 45 * dark, 35 + 55 * dark, 140 + 70 * dark), axis=-1)
    data = np.stack([np.roll(roi, (i - 10) % 3, axis=1) for i in range(n)])
    metadata = {
        "axes": "ZYXS",
        "PhysicalSizeX": xy[0],
        "PhysicalSizeXUnit": units[0],
        "PhysicalSizeY": xy[1],
        "PhysicalSizeYUnit": units[1],
        "PhysicalSizeZ": 0.5,
        "PhysicalSizeZUnit": "µm",
    }
    metadata.update(overrides.pop("metadata", {}))
    tifffile.imwrite(
        path,
        data,
        ome=True,
        photometric="rgb",
        metadata=metadata,
        compression=overrides.pop("compression", "deflate"),
        **overrides,
    )
    mpp = (
        xy[0] * audit.UNIT_TO_UM.get(units[0], 1),
        xy[1] * audit.UNIT_TO_UM.get(units[1], 1),
    )
    return audit.Scanner(size, mpp, 12, path.stat().st_size, audit.sha256(path), -1.0)


class TestBifocalOptics(unittest.TestCase):
    def test_anisotropic_two_scanner_fixed_geometry_and_support(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            first, second = root / "first.ome.tif", root / "second.ome.tif"
            earlier = write_stack(
                first,
                xy=(750, 0.00125),
                units=("nm", "mm"),
                metadata={
                    "Plane": {
                        "PositionZ": [100 + 0.5 * i for i in range(21)],
                        "PositionZUnit": ["µm"] * 21,
                    },
                },
            )
            later = replace(
                write_stack(second, size=(40, 36), xy=(0.5, 0.8)),
                metadata_focus_anchor_um=-1.5,
            )
            assets = {"hamamatsu_s60": first, "olympus_vs200": second}
            specs = dict(zip(assets, (earlier, later), strict=True))
            with patch.object(
                tifffile.TiffPage,
                "asarray",
                side_effect=AssertionError("lock decoded pixels"),
            ):
                locked = audit.geometry_lock(assets, specs)
            h, o = locked["scanners"].values()
            self.assertEqual(h["mpp_xy"], [0.75, 1.25])
            self.assertEqual(h["native_roi_xyxy_px"], [11, 9, 23, 21])
            self.assertEqual(o["native_roi_xyxy_px"], [14, 12, 26, 24])
            self.assertEqual(h["z_offsets_reference"], "OME_positions_confirmed")
            self.assertEqual(
                o["z_offsets_reference"], "published_order_and_verified_OME_spacing"
            )
            self.assertEqual(
                locked["comparison_scope"],
                "within_scanner_only_shared_tissue_unverified",
            )

            with (
                patch.object(audit, "read_roi", wraps=audit.read_roi) as decode,
                patch.object(
                    audit.ndimage,
                    "gaussian_filter",
                    wraps=audit.ndimage.gaussian_filter,
                ) as blur,
            ):
                result = audit.score(assets, specs, locked)
            self.assertEqual(decode.call_count, 42)
            self.assertEqual(blur.call_count, 4)
            self.assertEqual(blur.call_args_list[0].args[1], (0.4, 2 / 3, 0))
            self.assertEqual(blur.call_args_list[1].args[1], (0.8, 4 / 3, 0))
            for name, info in locked["scanners"].items():
                profile = result[name]
                self.assertEqual(
                    profile["native_roi_xyxy_px"], info["native_roi_xyxy_px"]
                )
                # Only z0 is captured with a Gaussian halo. Every other plane uses the exact locked ROI.
                calls = [
                    (c.args[1], c.args[3])
                    for c in decode.call_args_list
                    if c.args[2] == specs[name]
                ]
                self.assertEqual({i for i, _ in calls}, set(range(21)))
                self.assertEqual(len(calls), 21)
                self.assertTrue(
                    all(
                        bounds == info["native_roi_xyxy_px"]
                        for i, bounds in calls
                        if i != 10
                    )
                )
                self.assertEqual(profile["z0_sobel_support_pixels"], 100)
                self.assertEqual(
                    [
                        r["z_relative_um"]
                        for r in profile["optical_planes"]
                        if r["primary_plane"]
                    ],
                    [-2, -1, 0, 1, 2],
                )
                anchor = info["metadata_focus_proxy_anchor_um"]
                self.assertEqual(
                    [
                        r["z_relative_um"]
                        for r in profile["optical_planes"]
                        if r["secondary_metadata_anchor_offset_um"] is not None
                    ],
                    [anchor + dx for dx in (-1, -0.5, 0, 0.5, 1)],
                )
                controls = profile["digital_controls_on_z0"]
                self.assertEqual(controls["native_z0"]["sobel_relative_to_z0"], 1)
                self.assertLess(
                    controls["gaussian_sigma_1.0_um"]["sobel_relative_to_z0"],
                    controls["gaussian_sigma_0.5_um"]["sobel_relative_to_z0"],
                )
            self.assertEqual(
                json.dumps(result, sort_keys=True),
                json.dumps(audit.score(assets, specs, locked), sort_keys=True),
            )

    def test_rejects_bad_calibration_axis_order_ifds_and_plane_positions(self):
        with TemporaryDirectory() as work:
            path = Path(work)
            checks = (
                ("unit", {"units": ("pixel", "µm")}, "physical unit"),
                ("count", {"n": 20}, "OME size"),
                ("axes", {"metadata": {"axes": "TYXS"}}, "OME size"),
                ("zstep", {"metadata": {"PhysicalSizeZ": 0.25}}, "z spacing"),
                ("ifd_compression", {"compression": None}, "deflate pages"),
                (
                    "reversed_z",
                    {
                        "metadata": {
                            "Plane": {
                                "PositionZ": [100 - 0.5 * i for i in range(21)],
                                "PositionZUnit": ["µm"] * 21,
                            }
                        }
                    },
                    "relative z order",
                ),
            )
            for label, kwargs, message in checks:
                with self.subTest(label):
                    file = path / f"{label}.ome.tif"
                    spec = write_stack(file, **kwargs)
                    with self.assertRaisesRegex(ValueError, message):
                        audit.fixed_geometry(file, spec)
            file = path / "bad-pitch.ome.tif"
            spec = write_stack(file)
            with self.assertRaisesRegex(ValueError, "x/y pitch"):
                audit.fixed_geometry(
                    file, replace(spec, mpp_xy=(spec.mpp_xy[1], spec.mpp_xy[0]))
                )

            file = path / "author-rounding.ome.tif"
            spec = write_stack(file, xy=(0.75002, 1.250008))
            fixed = audit.fixed_geometry(file, replace(spec, mpp_xy=(0.75, 1.25)))
            self.assertEqual(fixed["mpp_xy"], [0.75002, 1.250008])

    def test_byte_pins_and_changed_geometry_stop_before_decoding(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "stack.ome.tif"
            spec = write_stack(path)
            assets, specs = {"synthetic": path}, {"synthetic": spec}
            fixed = audit.geometry_lock(assets, specs)
            fixed["scanners"]["synthetic"]["native_roi_xyxy_px"][0] += 1
            with patch.object(audit, "read_roi") as decode:
                with self.assertRaisesRegex(ValueError, "geometry does not match"):
                    audit.score(assets, specs, fixed)
                decode.assert_not_called()
            changed = bytearray(path.read_bytes())
            changed[-1] ^= 1
            path.write_bytes(changed)
            with patch.object(tifffile, "TiffFile") as open_tiff:
                with self.assertRaisesRegex(ValueError, "checksum- and size-pinned"):
                    audit.geometry_lock(assets, specs)
                open_tiff.assert_not_called()

    def test_drift_reports_direction_and_never_resamples(self):
        native = np.random.default_rng(42).integers(
            50, 180, size=(32, 32, 3), dtype=np.uint8
        )
        original_native = native.copy()
        moving = np.roll(native, (-1, 2), axis=(0, 1))
        weight = np.outer(np.hanning(32), np.hanning(32))
        result = audit.drift_diagnostic(
            audit.drift_spectrum(native, weight),
            audit.drift_spectrum(moving, weight),
            (32, 32),
            (0.75, 1.25),
        )
        self.assertEqual(result["integer_shift_xy_px"], [2, -1])
        self.assertEqual(result["integer_shift_xy_um"], [1.5, -1.25])
        np.testing.assert_array_equal(native, original_native)
