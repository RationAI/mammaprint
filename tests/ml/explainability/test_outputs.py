"""Tests for pathologist-facing tile explanation outputs."""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import tifffile

from ml.explainability.data import SlideGeometry
from ml.explainability.outputs import (
    TILE_TABLE_COLUMNS,
    build_tile_geojson,
    cohort_percentile_scale,
    make_tile_table,
    rasterize_tile_scores,
    scale_signed_scores,
    write_manifest,
    write_pathologist_report,
    write_signed_ome_tiffs,
    write_summary_png,
    write_tile_table,
)


def _geometry(width: int = 6, height: int = 4) -> SlideGeometry:
    return SlideGeometry(
        width=width,
        height=height,
        downsample=4.0,
        mpp_x=2.0,
        mpp_y=2.5,
    )


class TileTableTest(unittest.TestCase):
    def test_wide_table_round_trip_preserves_values(self) -> None:
        frame = make_tile_table(
            slide_id="slide-1",
            x=[0, 2],
            y=[1, 1],
            attributions={
                "luminal_a_logit": {
                    "integrated_gradients": [np.pi, -np.e],
                    "leave_one_out": [0.25, -0.5],
                }
            },
            predictions={"luminal_a_logit": 0.75},
            labels={"luminal_a_logit": 1.0},
        )
        self.assertEqual(tuple(frame.columns), TILE_TABLE_COLUMNS)
        self.assertEqual(len(frame), 2)

        with tempfile.TemporaryDirectory() as directory:
            path = write_tile_table(frame, Path(directory) / "slide-1.parquet")
            restored = pd.read_parquet(path)
        np.testing.assert_array_equal(
            restored["integrated_gradients"], frame["integrated_gradients"]
        )
        np.testing.assert_array_equal(restored["leave_one_out"], frame["leave_one_out"])
        np.testing.assert_array_equal(restored["x"], frame["x"])
        self.assertTrue(restored["single"].isna().all())
        self.assertTrue(restored["attention"].isna().all())


class RasterizationTest(unittest.TestCase):
    def test_overlaps_are_averaged_and_coverage_is_counted(self) -> None:
        raster = rasterize_tile_scores(
            x=[0, 2],
            y=[0, 0],
            scores=[2.0, 4.0],
            geometry=_geometry(),
            tile_extent=4,
            stride=2,
        )
        expected_values = np.tile([2, 2, 3, 3, 4, 4], (4, 1))
        expected_coverage = np.tile([1, 1, 2, 2, 1, 1], (4, 1))
        np.testing.assert_allclose(raster.values, expected_values)
        np.testing.assert_array_equal(raster.coverage, expected_coverage)

    def test_boundary_tiles_are_clipped_to_exact_slide_dimensions(self) -> None:
        raster = rasterize_tile_scores(
            x=[2],
            y=[2],
            scores=[3.0],
            geometry=_geometry(width=5, height=5),
            tile_extent=4,
            stride=2,
        )
        self.assertEqual(raster.values.shape, (5, 5))
        np.testing.assert_array_equal(raster.values[2:, 2:], 3.0)
        np.testing.assert_array_equal(raster.coverage[2:, 2:], 1)
        np.testing.assert_array_equal(raster.coverage[:2], 0)
        np.testing.assert_array_equal(raster.coverage[:, :2], 0)

    def test_downsampled_raster_preserves_ratiopath_overlap_means(self) -> None:
        raster = rasterize_tile_scores(
            x=[0, 2],
            y=[0, 0],
            scores=[2.0, 4.0],
            geometry=_geometry(),
            tile_extent=4,
            stride=2,
            raster_downsample=2,
        )
        np.testing.assert_array_equal(raster.values, [[2.0, 3.0, 4.0]] * 2)
        np.testing.assert_array_equal(raster.coverage, [[1, 2, 1]] * 2)

    def test_misaligned_coordinates_are_rejected_instead_of_snapped(self) -> None:
        with self.assertRaisesRegex(ValueError, "configured stride"):
            rasterize_tile_scores(
                x=[1],
                y=[0],
                scores=[2.0],
                geometry=_geometry(),
                tile_extent=4,
                stride=2,
            )


class ScalingTest(unittest.TestCase):
    def test_cohort_scale_uses_absolute_finite_values(self) -> None:
        values = [np.array([-4.0, 1.0, np.nan]), np.array([2.0, np.inf])]
        self.assertEqual(cohort_percentile_scale(values, percentile=100), 4.0)
        self.assertEqual(cohort_percentile_scale([np.zeros(3)]), 1.0)

    def test_signed_scores_are_separated_and_clipped(self) -> None:
        positive, negative = scale_signed_scores([-4, -1, 0, 1, 4], scale=2)
        np.testing.assert_array_equal(positive, [0, 0, 0, 128, 255])
        np.testing.assert_array_equal(negative, [255, 128, 0, 0, 0])


class GeoJsonTest(unittest.TestCase):
    def test_top_and_bottom_polygons_use_true_level_zero_coordinates(self) -> None:
        geojson = build_tile_geojson(
            slide_id="case",
            x=[1, 10, 20, 30],
            y=[2, 5, 6, 7],
            scores=[-3.0, 0.0, 1.0, 4.0],
            geometry=_geometry(width=40, height=20),
            tile_extent=4,
            target="mammaprint_index",
            method="ig",
            fraction=0.05,
        )
        self.assertEqual(geojson["type"], "FeatureCollection")
        self.assertEqual(len(geojson["features"]), 2)
        low, high = geojson["features"]
        self.assertEqual(low["properties"]["direction"], "bottom")
        self.assertEqual(low["properties"]["effect"], "lowers")
        self.assertEqual(low["geometry"]["coordinates"][0][0], [4.0, 8.0])
        self.assertEqual(high["properties"]["direction"], "top")
        self.assertEqual(high["properties"]["effect"], "raises")
        self.assertEqual(high["geometry"]["coordinates"][0][0], [120.0, 28.0])

    def test_attention_geojson_is_labeled_diagnostic_not_causal(self) -> None:
        geojson = build_tile_geojson(
            slide_id="case",
            x=[1, 10],
            y=[2, 5],
            scores=[0.2, 0.8],
            geometry=_geometry(width=20, height=20),
            tile_extent=4,
            target="luminal_a_logit",
            method="attention",
            fraction=0.5,
        )
        self.assertTrue(
            all(
                feature["properties"]["effect"] == "diagnostic_weight"
                for feature in geojson["features"]
            )
        )
        self.assertIn(
            "50% attention diagnostic",
            geojson["features"][0]["properties"]["classification"]["name"],
        )


class OmeTiffTest(unittest.TestCase):
    def test_bigtiff_pyramid_compression_metadata_and_values(self) -> None:
        geometry = _geometry(width=48, height=32)
        with tempfile.TemporaryDirectory() as directory:
            paths = write_signed_ome_tiffs(
                directory,
                "ig__mammaprint_index",
                x=[0, 16],
                y=[0, 0],
                scores=[1.0, -2.0],
                geometry=geometry,
                tile_extent=16,
                stride=16,
                scale=2.0,
                pyramid_factors=(1, 2, 4),
                tile_size=16,
            )
            self.assertEqual(paths.pyramid_factors, (1, 2, 4))
            with tifffile.TiffFile(paths.positive) as image:
                self.assertTrue(image.is_bigtiff)
                self.assertTrue(image.is_ome)
                self.assertEqual(
                    [level.shape for level in image.series[0].levels],
                    [(32, 48), (16, 24), (8, 12)],
                )
                base_page = cast("Any", image.pages[0])
                self.assertEqual(base_page.tilewidth, 16)
                self.assertEqual(base_page.compression.name, "DEFLATE")
                self.assertIn('PhysicalSizeX="2.0"', image.ome_metadata or "")
                self.assertIn('PhysicalSizeY="2.5"', image.ome_metadata or "")
                base = image.series[0].levels[0].asarray()
                self.assertTrue(np.all(base[:16, :16] == 128))
                self.assertTrue(np.all(base[:16, 16:32] == 0))
            with tifffile.TiffFile(paths.negative) as image:
                base = image.series[0].levels[0].asarray()
                self.assertTrue(np.all(base[:16, :16] == 0))
                self.assertTrue(np.all(base[:16, 16:32] == 255))


class ManifestTest(unittest.TestCase):
    def test_manifest_adds_schema_and_serializes_numpy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_manifest(
                Path(directory) / "manifest.json",
                {"scale": np.float32(2.0), "geometry": _geometry()},
            )
            manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], "1.0")
        self.assertEqual(manifest["geometry"]["width"], 6)
        self.assertEqual(manifest["scale"], 2.0)


class SummaryPngTest(unittest.TestCase):
    def test_writes_wsi_overlay_with_record_number(self) -> None:
        thumbnail = np.full((8, 12, 3), 180, dtype=np.uint8)
        attribution = np.array([[0.0, 0.25, 0.5], [-0.5, -0.25, 0.0]], dtype=np.float32)
        coverage = np.ones_like(attribution, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = write_summary_png(
                Path(directory) / "summary.png",
                slide_id="slide-a",
                record_num="REC-001",
                thumbnail=thumbnail,
                attribution_maps={"Luminal A evidence · Tile removal": attribution},
                attribution_coverages={"Luminal A evidence · Tile removal": coverage},
                attribution_limits={"Luminal A evidence · Tile removal": 0.5},
                prediction_text="Luminal A probability=0.8",
            )
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)

            with self.assertRaisesRegex(ValueError, "coverage"):
                write_summary_png(
                    Path(directory) / "invalid.png",
                    slide_id="slide-a",
                    thumbnail=thumbnail,
                    attribution_maps={"map": attribution},
                    attribution_coverages={"map": np.ones((1, 1))},
                    prediction_text="prediction",
                )


class PathologistReportTest(unittest.TestCase):
    def test_report_embeds_preview_and_presents_review_workflow(self) -> None:
        slides = [
            {
                "record_num": "REC-001",
                "slide_id": "slide-a",
                "task": "both",
                "status": "ok",
                "class": "Luminal A",
                "mammaprint_index": 0.125,
                "prediction_raw/luminal_a_logit": 1.5,
                "prediction_probability/luminal_a_logit": 0.817574,
                "prediction_raw/mammaprint_index": 0.20314,
                "tile_count": 42,
                "ig_completeness_relative/luminal_a_logit": 0.01,
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = root / "summary.png"
            summary.write_bytes(b"\x89PNG\r\n\x1a\npreview")
            path = write_pathologist_report(
                root / "report.html",
                slides=slides,
                summary_paths={"REC-001": summary},
                viewer_urls={
                    "REC-001": "https://xopat.example/view?slide=slide-a&mode=ig"
                },
                metadata={"Source run": "source-123"},
            )
            report = path.read_text(encoding="utf-8")

        self.assertIn("Pathologist overview", report)
        self.assertIn("REC-001", report)
        self.assertIn("Slide slide-a", report)
        self.assertIn("Class + index", report)
        self.assertIn("Luminal A probability", report)
        self.assertIn("0.818", report)
        self.assertIn("0.2031", report)
        self.assertRegex(report, r"data:image/(?:jpeg|png);base64,")
        self.assertIn("Open interactive overlay in xOpat", report)
        self.assertIn("https://xopat.example/view?slide=slide-a&amp;mode=ig", report)
        self.assertIn("Integrated gradients (primary)", report)
        self.assertIn("Leave-one-tile-out (primary)", report)
        self.assertIn("<details><summary>Model diagnostics</summary>", report)
        self.assertIn('data-review="prediction"', report)
        self.assertIn('data-review="regions"', report)
        self.assertIn('data-review="missed-regions"', report)
        self.assertIn('data-review="reviewer"', report)
        self.assertIn('data-review="review-comment"', report)
        self.assertIn('"missed_relevant_regions"', report)
        self.assertIn('"reviewer"', report)
        self.assertIn('"review_comment"', report)
        self.assertIn("Download review CSV", report)
        self.assertIn("They are not sent back to MLflow", report)
        self.assertNotIn("<script src=", report)
        self.assertNotIn("<link", report)

    def test_report_escapes_values_and_rejects_unsafe_viewer_links(self) -> None:
        slides = [
            {
                "record_num": '<REC&"1>',
                "slide_id": "<script>alert(1)</script>",
                "task": "class",
                "status": "failed",
                "error": '<img src=x onerror="alert(1)">',
                "viewer_url": "javascript:alert(1)",
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = write_pathologist_report(
                Path(directory) / "report.html",
                slides=slides,
                title="<Unsafe report>",
                metadata={"<key>": '<value&"quoted">'},
                warnings=("<warning>",),
            )
            report = path.read_text(encoding="utf-8")

        self.assertIn("&lt;Unsafe report&gt;", report)
        self.assertIn("&lt;REC&amp;&quot;1&gt;", report)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", report)
        self.assertIn("&lt;img src=x onerror=&quot;alert(1)&quot;&gt;", report)
        self.assertIn("&lt;key&gt;", report)
        self.assertIn("&lt;warning&gt;", report)
        self.assertNotIn("<Unsafe report>", report)
        self.assertNotIn("<script>alert(1)</script>", report)
        self.assertNotIn("javascript:alert(1)", report)
        self.assertNotIn("Open interactive overlay in xOpat", report)
        self.assertIn("Preview unavailable", report)

    def test_report_accepts_slide_id_key_and_empty_cohort(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = root / "slide.png"
            summary.write_bytes(b"\x89PNG\r\n\x1a\nslide")
            populated = write_pathologist_report(
                root / "populated.html",
                slides=[
                    {
                        "record_num": "REC-2",
                        "slide_id": "slide-b",
                        "status": "ok",
                        "prediction_raw/mammaprint_index": -0.5,
                    }
                ],
                summary_paths={"slide-b": summary},
            ).read_text(encoding="utf-8")
            empty = write_pathologist_report(
                root / "empty.html",
                slides=[],
            ).read_text(encoding="utf-8")

        self.assertIn("data:image/png;base64,", populated)
        self.assertIn("Index", populated)
        self.assertIn("-0.5000", populated)
        self.assertIn("No slides were available", empty)


if __name__ == "__main__":
    unittest.main()
