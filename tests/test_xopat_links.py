import json
import unittest
from html import escape, unescape
from urllib.parse import parse_qs, quote, unquote, urlsplit

from ml.explainability.xopat_links import (
    build_xopat_artifact_url,
    build_xopat_viewer_url,
    rewrite_xopat_report_links,
)


HOST = "https://viewer.example"
RUN = "1" * 32
FOLDER = f"secure_mlflow/84/{RUN}/artifacts/val"


def decode(url):
    return json.loads(unquote(urlsplit(url).fragment))


class TestXopatLinks(unittest.TestCase):
    def test_artifact_url_has_full_preview_path(self):
        url = urlsplit(build_xopat_artifact_url(HOST, f"{FOLDER}/a b.html"))
        self.assertEqual(url.path, f"/{FOLDER}/")
        self.assertEqual(parse_qs(url.query), {"view": [f"/{FOLDER}/a b.html"]})
        with self.assertRaises(ValueError):
            build_xopat_artifact_url(HOST, "../a.html")

    def test_legacy_html_and_bucket_json_migrate_to_the_same_session(self):
        legacy_mask = f"mflow/84/{RUN}/artifacts/val/masks/old.tif"
        session = {
            "data": ["data/slide.mrxs", legacy_mask],
            "background": [{"dataReference": 0}],
            "visualizations": [
                {
                    "name": "Slide",
                    "shaders": {
                        "old": {
                            "type": "heatmap",
                            "dataReferences": [1],
                            "visible": False,
                            "color": "#fff",
                            "opacity": 0.7,
                            "params": {
                                "threshold": {"type": "range_input", "default": 1}
                            },
                        }
                    },
                }
            ],
        }
        legacy = HOST + "/xopat/redirect.php#" + quote(json.dumps(session))
        old_preview = HOST + "/index.php?p=" + quote(FOLDER, safe="") + "&view=a.html"
        nested = escape(f'<a href="{escape(old_preview)}">Open report</a>', quote=True)
        original = (
            f'<h1>Keep me</h1><a href="{legacy}">Slide</a><iframe data-srcdoc="{nested}"></iframe>'
            f'<script type="application/json" id="bucket-data">{{"viewer_url": "{legacy}"}}</script>'
            f'<script>const text = "{legacy}";</script>'
        ).encode()
        revised, counts = rewrite_xopat_report_links(
            original, HOST, artifact_folder=FOLDER
        )
        self.assertEqual(
            counts,
            {"legacy_viewers": 2, "concept_viewers": 0, "legacy_artifact_previews": 1},
        )
        html = revised.decode()
        url = html.split('<a href="', 1)[1].split('"', 1)[0]
        self.assertEqual(urlsplit(url).path, "/v3/")
        new_session = decode(url)
        self.assertEqual(
            new_session["data"][1],
            {
                "dataID": f"{FOLDER}/masks/old.tif",
                "protocol": "wsi_service",
                "options": {"format": "png"},
            },
        )
        shader = new_session["visualizations"][0]["shaders"]["old"]
        self.assertEqual(
            shader["params"], {"threshold": 1, "color": "#fff", "opacity": 0.7}
        )
        self.assertFalse(shader["visible"])
        self.assertIn(f'"viewer_url": "{url}"', html)
        self.assertIn(f'<script>const text = "{legacy}";</script>', html)
        self.assertIn(
            build_xopat_artifact_url(HOST, f"{FOLDER}/a.html"), unescape(unescape(html))
        )
        self.assertEqual(
            rewrite_xopat_report_links(revised, HOST, artifact_folder=FOLDER)[0],
            revised,
        )

    def test_concept_migration_preserves_viewport_and_viewer_configuration(self):
        session = {
            "params": {"viewport": {"zoomLevel": 24}},
            "data": [
                {
                    "dataID": f"mflow/84/{RUN}/artifacts/masks/concept_03/slide.tiff",
                    "protocol": "wsi_service",
                    "options": {"format": "png"},
                }
            ],
        }
        html = f'<a href="{build_xopat_viewer_url(HOST, session)}">Open</a>'.encode()
        revised, counts = rewrite_xopat_report_links(html, HOST, artifact_folder=FOLDER)
        self.assertEqual(counts["concept_viewers"], 1)
        expected = session
        expected["data"][0]["dataID"] = f"{FOLDER}/masks/concept_03/slide.tiff"
        self.assertEqual(decode(revised.decode().split('"')[1]), expected)
        with self.assertRaisesRegex(ValueError, "different MLflow run"):
            rewrite_xopat_report_links(
                html, HOST, artifact_folder=FOLDER.replace(RUN, "2" * 32)
            )
