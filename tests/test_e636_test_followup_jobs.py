"""Offline checks for the E636 test inference and abstention handoff."""

import base64
import gzip
import hashlib
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml.e595_ridge_core import WIDTH, dual_predictions
from scripts.ml.render_e636_test_followup_jobs import (
    BASENAMES,
    E636_REPLAY_NODE,
    ENTRIES,
    EVIDENCE,
    JOB_NAMES,
    render,
)
from scripts.ml.render_magnification_mask_screen_jobs import CONFIG_NAME, PAYLOAD_ENV
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    ALPHA_ONE,
    fit_prototype_model,
    weighted_panther_proto_block,
)
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    apply_ols_fcos_interaction,
)
from scripts.ml.run_e642_e636_test_inference import (
    ARM,
    OOF,
    TEST,
    apply_head,
    check_beta,
    design_gram,
)
from scripts.ml.run_e642_e636_test_inference import (
    main as run_inference_cli,
)
from scripts.ml.run_e643_e636_abstention import lock_operating_points, run
from scripts.ml.run_e649_e636_c16_prototype_naming import freeze_model
from scripts.ml.run_e650_e636_c16_test_inference import load_frozen_model


class E636FollowupTests(unittest.TestCase):
    def test_inference_failure_emits_safe_diagnostics(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            config.write_text("{}", encoding="utf-8")
            scratch = root / "scratch"
            scratch.mkdir()
            (scratch / "stage").write_text(
                "oof-fold-1-interaction-check", encoding="utf-8"
            )
            args = [
                "inference",
                "--config",
                str(config),
                "--scratch",
                str(scratch),
                "--output",
                str(root / "output"),
            ]
            stdout = io.StringIO()
            with (
                patch.object(sys, "argv", args),
                patch(
                    "scripts.ml.run_e642_e636_test_inference.run",
                    side_effect=ValueError("private-slide-path"),
                ),
                redirect_stdout(stdout),
                self.assertRaises(ValueError),
            ):
                run_inference_cli()
            self.assertEqual(
                json.loads(stdout.getvalue()),
                {
                    "experiment": "E642",
                    "stage": "oof-fold-1-interaction-check",
                    "error_type": "ValueError",
                },
            )

            def mismatched_beta(*_args):
                check_beta({"interaction": [0.0, 0.1, 0.5, 0.1]}, [0.0, 0.1, 0.4, 0.1])

            stdout = io.StringIO()
            with (
                patch.object(sys, "argv", args),
                patch(
                    "scripts.ml.run_e642_e636_test_inference.run",
                    side_effect=mismatched_beta,
                ),
                redirect_stdout(stdout),
                self.assertRaises(ValueError),
            ):
                run_inference_cli()
            self.assertAlmostEqual(json.loads(stdout.getvalue())["max_abs_delta"], 0.1)

    def test_rendered_jobs_and_handoff(self):
        configs = {}
        for stage in ("inference", "abstention"):
            name = BASENAMES[stage]
            job = render(stage)
            self.assertEqual(
                job, json.loads((EVIDENCE / f"{name}-r2.job.json").read_bytes())
            )
            self.assertEqual(job["metadata"]["name"], JOB_NAMES[stage])
            self.assertEqual(job["metadata"]["namespace"], "rationai-jobs-ns")
            annotations = job["metadata"]["annotations"]
            self.assertEqual(
                annotations["mammaprint.rationai.org/target-context"], "kubas-cluster"
            )
            pod = job["spec"]["template"]["spec"]
            if stage == "inference":
                terms = pod["affinity"]["nodeAffinity"][
                    "requiredDuringSchedulingIgnoredDuringExecution"
                ]["nodeSelectorTerms"]
                self.assertEqual(
                    terms[0]["matchFields"][0]["values"], [E636_REPLAY_NODE]
                )
            else:
                self.assertEqual(
                    annotations["mammaprint.rationai.org/depends-on"],
                    JOB_NAMES["inference"],
                )
            container = pod["containers"][0]
            self.assertNotIn("activeDeadlineSeconds", job["spec"])
            self.assertNotIn("activeDeadlineSeconds", pod)
            self.assertEqual(pod["volumes"][1]["emptyDir"], {})
            for resources in container["resources"].values():
                self.assertEqual(resources.keys(), {"cpu", "memory"})
            env = {row["name"]: row["value"] for row in container["env"]}
            archive = base64.b64decode(env[PAYLOAD_ENV], validate=True)
            self.assertLess(len(env[PAYLOAD_ENV]), 120 * 1024)
            self.assertEqual(
                hashlib.sha256(archive).hexdigest(),
                annotations["mammaprint.rationai.org/source-payload-sha256"],
            )
            files = json.loads(gzip.decompress(archive))
            self.assertIn(ENTRIES[stage].replace(".", "/") + ".py", files)
            config = json.loads(files[CONFIG_NAME])
            self.assertEqual(
                digest(config),
                annotations["mammaprint.rationai.org/input-config-sha256"],
            )
            configs[stage] = config
            subprocess.run(
                ["bash", "-n"], input=container["args"][0], text=True, check=True
            )

        self.assertEqual(
            configs["abstention"]["inference_config_sha256"],
            digest(configs["inference"]),
        )
        self.assertEqual(
            configs["abstention"]["inference_directory"],
            f"/fit-output/{BASENAMES['inference']}",
        )
        self.assertNotIn("test", configs["abstention"])
        self.assertEqual(len(configs["inference"]["fcos"]["train_shards"]), 32)

    def test_c16_inference_uses_the_frozen_review_model(self):
        job = render("c16-test")
        archived = EVIDENCE / "e650-e636-c16-test-inference.job.json"
        self.assertEqual(job, json.loads(archived.read_bytes()))
        pod = job["spec"]["template"]["spec"]
        container = pod["containers"][0]
        review_mounts = {
            entry["mountPath"]: entry
            for entry in container["volumeMounts"]
            if entry["mountPath"].startswith("/review-input/")
        }
        self.assertEqual(
            set(review_mounts),
            {"/review-input/aggregate.json", "/review-input/frozen-c16.private.npz"},
        )
        self.assertTrue(all(entry["readOnly"] for entry in review_mounts.values()))
        env = {row["name"]: row["value"] for row in container["env"]}
        files = json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))
        config = json.loads(files[CONFIG_NAME])
        self.assertTrue(config["test"]["archive_uri"].endswith("_test"))
        self.assertNotIn("witness", config)
        self.assertNotIn("archive", config)
        self.assertNotIn("activeDeadlineSeconds", job["spec"])
        self.assertEqual(pod["volumes"][1]["emptyDir"], {})
        subprocess.run(
            ["bash", "-n"], input=container["args"][0], text=True, check=True
        )

    def test_frozen_c16_model_keeps_prototype_probabilities_and_ridge_scores(self):
        rng = np.random.default_rng(42)
        tiles = rng.normal(size=(128, WIDTH)).astype(np.float32)
        bags = tiles.reshape(8, 16, WIDTH)
        model = fit_prototype_model(tiles, 16)

        def encode_bags(prototypes):
            return np.stack(
                [
                    weighted_panther_proto_block(
                        bag, prototypes.gmm.predict_proba(prototypes.pca.transform(bag))
                    )[0]
                    for bag in bags
                ]
            ).astype(np.float64)

        means = bags.mean(axis=1).astype(np.float64)
        blocks = encode_bags(model)
        target, density = rng.normal(size=8), rng.random(8)
        beta = np.array([0.04, 1.03, -0.08, -0.12])
        fit, val = np.arange(6), np.arange(6, 8)
        gram = design_gram(means, blocks)
        ridge = dual_predictions(gram, target, fit, val, ALPHA_ONE)[0][:, 0]
        expected = apply_ols_fcos_interaction(beta, ridge, density[val])
        artifact = freeze_model(
            model, means, blocks, target, gram, fit, val, density, beta, expected
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            np.savez_compressed(path, **artifact)
            restored, head = load_frozen_model(path)
        restored_blocks = encode_bags(restored)
        np.testing.assert_array_equal(restored_blocks, blocks)
        h1 = (
            means[val] @ head["mean_weights"]
            + restored_blocks[val] @ head["prototype_weights"]
        )
        actual = apply_ols_fcos_interaction(
            head["fcos_beta"], h1 + head["ridge_offset"], density[val]
        )
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)

    def test_cross_gram_matches_archived_scoring_formula(self):
        rng = np.random.default_rng(42)
        means, blocks = rng.normal(size=(8, 3)), rng.normal(size=(8, 6))
        targets, density = rng.normal(size=8), rng.random(8)
        beta = np.array([0.04, 1.03, -0.08, -0.12])
        gram = design_gram(means, blocks)
        fit, assess = np.arange(6), np.arange(6, 8)
        scores, dual, intercept, variance = dual_predictions(
            gram, targets, fit, assess, ALPHA_ONE
        )
        head = (dual[:, 0], intercept, variance, gram[:6, :6].mean(axis=0), beta)
        actual = apply_head(
            means[6:], blocks[6:], means[:6], blocks[:6], head, density[6:]
        )
        expected = apply_ols_fcos_interaction(beta, scores[:, 0], np.log1p(density[6:]))
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    def test_margin_selection_keeps_ties_and_handles_unattainable_target(self):
        targets = np.ones(8)
        scores = np.array([0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, -0.2])
        result = lock_operating_points(targets, scores)
        self.assertEqual(
            result, {"all": 0.0, "oof_85%": 0.2, "oof_90%": 0.3, "oof_95%": 0.3}
        )
        self.assertIsNone(lock_operating_points(-targets, scores)["oof_95%"])

    def test_abstention_locks_before_reading_test_labels_and_artifact(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inference = root / "inference"
            inference.mkdir()
            scratch = root / "scratch"
            output = root / "report"
            oof_scores = np.array([0.6, -0.6, 0.1, -0.1])
            target = np.array([0.5, -0.5, -0.4, 0.4])
            train_ids = np.array(["a", "b", "c", "d"])
            test_ids = np.array([f"test-{n:03}" for n in range(308)])
            np.savez(inference / OOF, scores=oof_scores, ids=train_ids)
            np.savez(
                inference / TEST,
                ids=test_ids,
                scores=np.resize(oof_scores, len(test_ids)),
                family_disjoint=np.r_[False, np.ones(307, dtype=bool)],
            )
            receipt = {
                "experiment": "E642",
                "arm": ARM,
                "config_sha256": "pinned",
                "test_labels_opened": False,
                "test_family_disjoint_slides": 307,
                "test_family_overlap_families": 1,
                "artifacts": {
                    name: file_digest(inference / name) for name in (OOF, TEST)
                },
            }
            (inference / "manifest.json").write_text(
                json.dumps(receipt), encoding="utf-8"
            )
            cohort = SimpleNamespace(
                ids=train_ids,
                target=target,
                train_idx=np.arange(len(train_ids)),
                families=train_ids,
            )

            def load_test_labels(_path, *, labels):
                self.assertEqual(labels, "test")
                self.assertTrue((scratch / "thresholds.json").is_file())
                return {
                    slide: SimpleNamespace(split="test", target=value, record_num=slide)
                    for slide, value in zip(
                        test_ids, np.resize(target, len(test_ids)), strict=True
                    )
                }

            config = {
                "inference_directory": str(inference),
                "inference_config_sha256": "pinned",
                "data_mapping": {},
            }
            with (
                patch(
                    "scripts.ml.run_e643_e636_abstention.load_dev_cohort",
                    return_value=cohort,
                ),
                patch("scripts.ml.run_e643_e636_abstention.check_file"),
                patch(
                    "scripts.ml.run_e643_e636_abstention.load_membership",
                    side_effect=load_test_labels,
                ),
                patch("scripts.ml.run_e643_e636_abstention.DRAWS", 20),
            ):
                result = run(config, output, scratch)
            self.assertEqual(result["primary_test_cohort"], "test_family_disjoint")
            self.assertEqual(result["cohorts"]["test"]["slides"], 308)
            self.assertEqual(result["thresholds"]["margins"]["oof_90%"], 0.6)
            self.assertEqual(
                result["cohorts"]["test"]["operating_points"]["oof_90%"]["answered"],
                154,
            )
            self.assertEqual(
                set(result["artifacts"]),
                {
                    "report.md",
                    "risk-coverage.csv",
                    "risk-coverage.png",
                    "thresholds.json",
                },
            )
            self.assertTrue((output / "aggregate.json").is_file())
