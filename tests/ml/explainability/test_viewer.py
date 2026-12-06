"""Tests for pathologist-facing xOpat links."""

import json
import unittest
from urllib.parse import unquote, urlsplit

from ml.explainability.viewer import ViewerLayer, build_xopat_review_url


class XopatLinkTest(unittest.TestCase):
    def test_link_matches_rationai_mlflow_mount_convention(self) -> None:
        link = build_xopat_review_url(
            xopat_ui_uri="https://xopat.example/base/",
            experiment_id="3",
            run_id="abc123",
            artifact_root="explanations",
            slide_id="record 17",
            slide_path="/mnt/data/cohort/case.svs",
            layers=[
                ViewerLayer(
                    name="Integrated gradients — raises Luminal A",
                    artifact_path=(
                        "masks/integrated_gradients/luminal_a_logit/"
                        "case_positive.ome.tif"
                    ),
                    color="#e63946",
                    visible=True,
                ),
                ViewerLayer(
                    name="Integrated gradients — lowers Luminal A",
                    artifact_path=(
                        "masks/integrated_gradients/luminal_a_logit/"
                        "case_negative.ome.tif"
                    ),
                    color="#277da1",
                ),
            ],
        )

        split = urlsplit(link)
        self.assertEqual(
            f"{split.scheme}://{split.netloc}{split.path}",
            "https://xopat.example/base/xopat/redirect.php",
        )
        settings = json.loads(unquote(split.fragment))
        self.assertEqual(settings["data"][0], "data/cohort/case.svs")
        self.assertEqual(
            settings["data"][1],
            "mflow/3/abc123/artifacts/explanations/masks/"
            "integrated_gradients/luminal_a_logit/case_positive.ome.tif",
        )
        shader = settings["visualizations"][0]["shaders"]["layer_shader_0"]
        self.assertEqual(shader["params"]["color"], "#e63946")
        self.assertTrue(shader["visible"])

    def test_rejects_unmounted_or_unsafe_paths(self) -> None:
        kwargs = {
            "xopat_ui_uri": "https://xopat.example/",
            "experiment_id": "3",
            "run_id": "abc123",
            "artifact_root": "explanations",
            "slide_id": "case",
            "layers": [
                ViewerLayer(
                    name="mask",
                    artifact_path="masks/case.tif",
                    color="#ffffff",
                )
            ],
        }
        with self.assertRaisesRegex(ValueError, "/mnt"):
            build_xopat_review_url(slide_path="/private/case.svs", **kwargs)
        with self.assertRaisesRegex(ValueError, "safe relative"):
            build_xopat_review_url(
                slide_path="/mnt/data/case.svs",
                **{**kwargs, "artifact_root": "../secret"},
            )


if __name__ == "__main__":
    unittest.main()
