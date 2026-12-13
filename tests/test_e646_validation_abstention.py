"""Offline checks for validation-only threshold selection and the E642 handoff."""

import base64
import gzip
import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml import run_e646_e636_validation_abstention as study
from scripts.ml.render_e646_e636_validation_abstention_job import (
    BASE,
    E642_RECEIPT,
    EVIDENCE,
    JOB_NAME,
    render,
)
from scripts.ml.render_magnification_mask_screen_jobs import CONFIG_NAME, PAYLOAD_ENV


class ValidationAbstentionTests(unittest.TestCase):
    def test_selects_validation_thresholds_before_accessing_test(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            scratch = root / "scratch"
            output = root / "study"
            val = SimpleNamespace(
                val_idx=np.arange(4),
                target=np.array([0.5, -0.5, -0.4, 0.4]),
                families=np.array(["a", "b", "c", "d"]),
            )
            val_scores = np.array([0.8, -0.6, 0.1, -0.1])
            test_target = np.array([0.4, -0.4, 0.4, -0.4])
            test_scores = np.array([0.9, 0.7, 0.5, -0.5])

            def get_test_scores(_config):
                receipt = json.loads((scratch / "thresholds.json").read_bytes())
                self.assertEqual(receipt["source_cohort"], "archived_val_304")
                self.assertEqual(receipt["margins"]["val_90%"], 0.6)
                return test_target, test_scores, np.array(["e", "f", "g", "h"])

            with (
                patch.object(study, "load_dev_cohort", return_value=val),
                patch.object(
                    study,
                    "replay_validation",
                    return_value=(val_scores, {"auroc": 0.0}),
                ),
                patch.object(study, "load_test_scores", side_effect=get_test_scores),
            ):
                result = study.run(
                    {
                        "expected_fit_slides": 1427,
                        "inference_manifest_sha256": "pinned",
                    },
                    output,
                    scratch,
                )
            val90 = result["cohorts"]["validation"]["operating_points"]["val_90%"]
            test90 = result["cohorts"]["test"]["operating_points"]["val_90%"]
            self.assertEqual((val90["answered"], val90["agreement_answered"]), (2, 1.0))
            self.assertEqual(
                (test90["answered"], test90["agreement_answered"]), (2, 0.5)
            )
            self.assertEqual(test90["strong_high_risk_wrong_answered"], 1)
            for name, sha in result["artifacts"].items():
                self.assertEqual(file_digest(output / name), sha)

    def test_manifest_pins_e642_and_contains_only_development_feature_uris(self):
        job = render()
        self.assertEqual(job, json.loads((EVIDENCE / f"{BASE}.job.json").read_bytes()))
        self.assertEqual(job["metadata"]["name"], JOB_NAME)
        self.assertEqual(job["metadata"]["namespace"], "rationai-jobs-ns")
        self.assertNotIn("activeDeadlineSeconds", job["spec"])
        pod = job["spec"]["template"]["spec"]
        container = pod["containers"][0]
        self.assertNotIn("activeDeadlineSeconds", pod)
        self.assertEqual(pod["volumes"][1]["emptyDir"], {})
        self.assertEqual(set(container["resources"]["requests"]), {"cpu", "memory"})
        env = {entry["name"]: entry["value"] for entry in container["env"]}
        files = json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))
        config = json.loads(files[CONFIG_NAME])
        self.assertEqual(config["inference_manifest_sha256"], file_digest(E642_RECEIPT))
        self.assertEqual(set(config["archive"]["uris"]), {"train", "val"})
        self.assertNotIn("test", config)
        self.assertEqual(
            job["metadata"]["annotations"][
                "mammaprint.rationai.org/input-config-sha256"
            ],
            digest(config),
        )
        subprocess.run(
            ["bash", "-n"], input=container["args"][0], text=True, check=True
        )
