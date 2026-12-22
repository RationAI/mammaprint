"""The corrected test scoring: weights, bundle guard, paired comparison and Job."""

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import file_digest
from scripts.ml import render_e649_1_c16_prototype_naming_job as render649
from scripts.ml import render_e650_1_c16_test_inference_job as render
from scripts.ml import run_e650_1_c16_test_inference as worker
from scripts.ml.e595_ridge_core import arm_metrics
from scripts.ml.pool_magnification_masks import Archive
from scripts.ml.render_e636_test_followup_jobs import C16_REPLAY_TOLERANCES, E649_BASE
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    WIDTH,
    fit_prototype_model,
    weighted_panther_proto_block,
)
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import (
    apply_ols_fcos_interaction,
)
from scripts.ml.run_e648_e636_prototype_naming import C16_FROZEN_MODEL
from tests.test_e649_1_c16_prototype_naming import CARD, check_policy


SLIDES, TILES = 12, 8
BETA = np.array([0.04, 1.03, -0.08, -0.12])


class WorkerTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        rng = np.random.default_rng(42)
        self.ids = [f"s{i:02}" for i in range(SLIDES)]
        self.vectors = rng.normal(size=(SLIDES, TILES, WIDTH)).astype(np.float32)
        self.p50 = rng.random((SLIDES, TILES))
        self.target = np.linspace(-0.8, 0.9, SLIDES)
        self.density = rng.random(SLIDES)
        self.x = 224 * np.arange(TILES)

        with (self.root / "mapping.csv").open("w", newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow(("path", "split", "record_num", "mammaprint_index"))
            for i, slide in enumerate(self.ids):
                rows.writerow((f"{slide}.mrxs", "test", f"2020/{i}", self.target[i]))
        pq.write_table(
            pa.table(
                {
                    "slide_id": np.repeat(self.ids, TILES),
                    "x": np.tile(self.x, SLIDES),
                    "y": np.zeros(SLIDES * TILES, dtype=np.int64),
                    "epithelium_area_p50": self.p50.ravel(),
                }
            ),
            self.root / "scores.parquet",
        )
        self.model = fit_prototype_model(self.vectors.reshape(-1, WIDTH), 16)
        self.head = {
            "mean_weights": rng.normal(size=WIDTH) / 40,
            "prototype_weights": rng.normal(size=16 * (1 + WIDTH)) / 40,
            "ridge_offset": np.float64(0.1),
            "fcos_beta": BETA,
        }
        pca, gmm = self.model.pca, self.model.gmm
        frozen = self.root / C16_FROZEN_MODEL
        np.savez_compressed(
            frozen,
            pca_mean=pca.mean_,
            pca_components=pca.components_,
            pca_explained_variance=pca.explained_variance_,
            gmm_weights=gmm.weights_,
            gmm_means=gmm.means_,
            gmm_covariances=gmm.covariances_,
            gmm_precisions_cholesky=gmm.precisions_cholesky_,
            **self.head,
        )
        self.old_scores = self.expected(np.ones_like(self.p50))
        np.savez(self.root / "e650.npz", ids=np.array(self.ids), scores=self.old_scores)
        self.review = {
            "experiment": "E649-1",
            "arm": worker.e650.ARM,
            "test_inputs": [],
            "fit_slides": 1427,
            "review_slides": 304,
            "packet_id": "packet",
            "replay": {"absolute_tolerances": C16_REPLAY_TOLERANCES},
            "artifacts": {C16_FROZEN_MODEL: file_digest(frozen)},
            "epithelium_scores": {"column": "epithelium_area_p50"},
        }
        self.config = {
            "data_mapping": self.pin("mapping.csv"),
            "replay_tolerances": C16_REPLAY_TOLERANCES,
            "review_receipt": str(self.root / "receipt.json"),
            "frozen_model": str(frozen),
            "frozen_model_sha256": file_digest(frozen),
            "epithelium_scores": {
                "column": "epithelium_area_p50",
                "files": {"test": self.pin("scores.parquet")},
            },
            "baseline": {
                "auroc": arm_metrics(self.target, self.old_scores)["auroc"],
                "predictions": self.pin("e650.npz"),
            },
            "test": {
                "archive_uri": f"mlflow-artifacts:/3/{'0' * 32}/artifacts/h1_test",
                "kept_tiles": SLIDES * TILES,
                "parent_tiles": SLIDES * TILES,
                "fcos": {},
            },
        }

    def pin(self, name):
        path = self.root / name
        return {"path": str(path), "sha256": file_digest(path)}

    def expected(self, epithelium):
        scores = []
        for vectors, share in zip(self.vectors, epithelium, strict=True):
            weights = 0.5 + 0.5 * share
            resp = self.model.gmm.predict_proba(self.model.pca.transform(vectors))
            block, _ = weighted_panther_proto_block(vectors, resp, weights)
            mean = np.average(vectors, axis=0, weights=weights).astype(np.float32)
            scores.append(
                mean @ self.head["mean_weights"]
                + block @ self.head["prototype_weights"]
                + self.head["ridge_offset"]
            )
        return apply_ols_fcos_interaction(
            BETA, np.array(scores), np.log1p(self.density)
        )

    def archived(self, _archive, slide, _scratch, columns):
        table = pa.table(
            {
                "x": self.x,
                "y": np.zeros(TILES, dtype=np.int64),
                "embedding": pa.array(
                    list(self.vectors[self.ids.index(slide)]), pa.list_(pa.float32())
                ),
                "residual_overlap": np.ones(TILES),
                "epithelium_overlap": np.ones(TILES),
            }
        )
        return table.select(columns)

    def run_worker(self, run=worker.run):
        Path(self.config["review_receipt"]).write_text(json.dumps(self.review))
        files = {slide: {"name": slide, "bytes": 1} for slide in self.ids}
        archive = Archive(self.config["test"]["archive_uri"], None, files)
        with (
            patch.object(Archive, "open", return_value=archive),
            patch.object(Archive, "table", lambda *args: self.archived(*args)),
            patch.object(worker.e650, "TEST_SLIDES", SLIDES),
            patch.object(worker.e650, "load_test_density", return_value=self.density),
        ):
            return run(self.config, self.root / "output", self.root)

    def test_scores_the_corrected_weights_and_pairs_them_with_e650(self):
        result = self.run_worker()
        with np.load(self.root / "output" / worker.e650.TEST) as data:
            scores = data["scores"]
        # The restored PCA runs in float32 with another memory layout.
        np.testing.assert_allclose(scores, self.expected(self.p50), atol=1e-5)
        self.assertGreater(np.abs(scores - self.old_scores).max(), 1e-3)
        self.assertEqual(result["experiment"], "E650-1")
        self.assertEqual(result["source_experiment"], "E649-1")
        paired = result["paired_comparison"]
        self.assertAlmostEqual(
            paired["delta_auroc"],
            result["cohorts"]["test"]["metrics"]["auroc"]
            - self.config["baseline"]["auroc"],
        )
        self.assertEqual(paired["bootstrap_draws"], 2000)
        self.assertEqual(
            json.loads((self.root / "output/aggregate.json").read_bytes()), result
        )

    def test_the_archived_worker_accepts_no_corrected_bundle(self):
        with self.assertRaisesRegex(ValueError, "E649 review fit"):
            self.run_worker(worker.e650.run)

    def test_refuses_any_other_bundle_before_reading_test_inputs(self):
        corrected = copy.deepcopy(self.review)
        archived = corrected | {"experiment": "E649"}
        del archived["epithelium_scores"]
        for review in (
            archived,
            corrected
            | {"epithelium_scores": {"column": "epithelium_mean_probability"}},
            corrected | {"artifacts": {C16_FROZEN_MODEL: "0" * 64}},
        ):
            self.review = review
            with (
                patch.object(worker, "load_scores", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "pinned E649-1 fit"),
            ):
                self.run_worker()
        self.assertFalse((self.root / "output").exists())

    def test_refuses_predictions_that_do_not_replay_e650(self):
        self.config["baseline"]["auroc"] += 0.01
        with self.assertRaisesRegex(ValueError, "recorded E650 AUROC"):
            self.run_worker()
        self.assertFalse((self.root / "output").exists())


class JobTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.frozen = Path(scratch.name) / "e649-1.json"
        self.enterContext(patch.object(render, "E649_1", self.frozen))
        self.receipt = {
            "experiment": "E649-1",
            "epithelium_scores": render649.fit_scores(CARD)[0],
            "artifacts": {C16_FROZEN_MODEL: "d" * 64},
        }

    def test_renders_the_frozen_bundle_and_the_saved_e650_predictions(self):
        self.frozen.write_text(json.dumps(self.receipt))
        original = render.render_e650("c16-test")
        job = render.render(open_test_split=True, card=CARD)
        check_policy(self, job, original)
        old, new = render.archived_config(original), render.archived_config(job)
        self.assertEqual(
            {key for key in old if new[key] != old[key]}, {"replay_tolerances"}
        )
        self.assertEqual(new["replay_tolerances"], render649.REFIT_TOLERANCES)
        self.assertEqual(
            new.keys() - old.keys(),
            {"epithelium_scores", "frozen_model_sha256", "baseline"},
        )
        self.assertEqual(new["frozen_model_sha256"], "d" * 64)
        self.assertEqual(set(new["epithelium_scores"]["files"]), {"test"})
        self.assertEqual(new["baseline"]["auroc"], 0.88064434297311)

        container = render.container_of(job)
        mounts = {row["mountPath"]: row for row in container["volumeMounts"]}
        for path in (
            *(f"/review-input/{name}" for name in ("aggregate.json", C16_FROZEN_MODEL)),
            new["baseline"]["predictions"]["path"],
            new["epithelium_scores"]["files"]["test"]["path"],
        ):
            self.assertTrue(mounts[path]["readOnly"])
        for name in ("aggregate.json", C16_FROZEN_MODEL):
            self.assertEqual(
                mounts[f"/review-input/{name}"]["subPath"],
                f"{render.PROJECT}/{render649.BASE}/{name}",
            )
        command = container["args"][0]
        self.assertIn(f"-m {render.ENTRY} --config", command)
        self.assertIn(f"--output /fit-output/{render.BASE}", command)
        self.assertIn('printf "E650-1 failed at stage', command)
        self.assertNotIn(E649_BASE, json.dumps(job))
        self.assertEqual(
            job["metadata"]["annotations"][render.PREFIX + "depends-on"],
            render649.JOB_NAME,
        )

    def test_refuses_without_approval_or_a_matching_frozen_fit(self):
        with self.assertRaisesRegex(ValueError, "approval"):
            render.render(open_test_split=False, card=CARD)
        with self.assertRaisesRegex(FileNotFoundError, "Run E649-1"):
            render.render(open_test_split=True, card=CARD)
        self.frozen.write_text(json.dumps(self.receipt | {"experiment": "E649"}))
        with self.assertRaisesRegex(ValueError, "not an E649-1 result"):
            render.render(open_test_split=True, card=CARD)
        self.frozen.write_text(json.dumps(self.receipt))
        pending = copy.deepcopy(CARD)
        pending["artifacts"]["test"]["sha256"] = "<run_id>"
        with self.assertRaisesRegex(ValueError, "Publish"):
            render.render(open_test_split=True, card=pending)
        other = copy.deepcopy(CARD)
        other["artifacts"]["train"]["sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "other epithelium scores"):
            render.render(open_test_split=True, card=other)


if __name__ == "__main__":
    unittest.main()
