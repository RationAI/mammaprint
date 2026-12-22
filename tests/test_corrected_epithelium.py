"""The corrected-epithelium entry point and Job derivation."""

import base64
import gzip
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.slide_statistics import file_digest
from scripts.ml import render_corrected_epithelium_job as render
from scripts.ml import render_e565_h1_epithelial_weighting_job as r565
from scripts.ml import render_e636_h1_panther_multiscale_epi_fcos_job as r636
from scripts.ml import run_corrected_epithelium as rerun


SHA = {"train": "a" * 64, "val": "b" * 64}
CARD = {
    "artifact_root": "/mnt/projects/mammaprint/magnification-mask-screen/scores",
    "artifacts": {
        split: {"file": f"scores-{split}.private.parquet", "sha256": sha}
        for split, sha in SHA.items()
    },
}


def write_scores(path, slides, xy, values):
    pq.write_table(
        pa.table(
            {
                "slide_id": slides,
                "x": [x for x, _ in xy],
                "y": [y for _, y in xy],
                "epithelium_area_p50": values,
            }
        ),
        path,
    )
    return {"path": str(path), "sha256": file_digest(path)}


class ScoreReplacementTest(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        source = write_scores(
            self.root / "train.parquet",
            ["b", "a", "a", "b"],
            [(224, 0), (224, 0), (0, 224), (0, 0)],
            [0.4, 0.1, 0.2, 0.3],
        )
        self.spec = {"column": "epithelium_area_p50", "files": {"train": source}}

    def archived(self, xy):
        return pa.table(
            {
                "x": [x for x, _ in xy],
                "y": [y for _, y in xy],
                "epithelium_overlap": np.ones(len(xy)),
            }
        )

    def test_replaces_scores_by_coordinate_in_archived_order(self):
        bags = rerun.load_scores(self.spec)
        table = rerun.correct_table(self.archived([(224, 0), (0, 224)]), "a", bags)
        self.assertEqual(table["epithelium_overlap"].to_pylist(), [0.1, 0.2])
        self.assertEqual(table.schema.names, ["x", "y", "epithelium_overlap"])
        table = rerun.correct_table(self.archived([(0, 0), (224, 0)]), "b", bags)
        self.assertEqual(table["epithelium_overlap"].to_pylist(), [0.3, 0.4])

    def test_rejects_unmatched_tiles_slides_and_files(self):
        bags = rerun.load_scores(self.spec)
        for xy in ([(224, 0)], [(224, 0), (0, 0)]):
            with self.assertRaisesRegex(ValueError, "do not cover"):
                rerun.correct_table(self.archived(xy), "a", bags)
        with self.assertRaisesRegex(ValueError, "no corrected"):
            rerun.correct_table(self.archived([(0, 0)]), "c", bags)
        self.spec["files"]["val"] = self.spec["files"]["train"]
        with self.assertRaisesRegex(ValueError, "two splits"):
            rerun.load_scores(self.spec)
        self.spec["files"] = {"train": self.spec["files"]["train"] | {"sha256": "0"}}
        with self.assertRaisesRegex(ValueError, "Checksum"):
            rerun.load_scores(self.spec)

    def test_rejects_the_nonzero_score_and_values_outside_the_unit_range(self):
        with self.assertRaisesRegex(ValueError, "Expected one of"):
            rerun.load_scores(self.spec | {"column": "epithelium_area_nonzero"})
        source = write_scores(self.root / "bad.parquet", ["a"], [(0, 0)], [1.5])
        with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
            rerun.load_scores(self.spec | {"files": {"train": source}})

    def test_main_runs_the_named_worker_on_corrected_reads(self):
        archived = self.archived([(224, 0), (0, 224)])

        class FakeArchive:
            def table(self, slide_id, scratch, columns):
                return archived.select(columns)

        seen = {}
        worker = types.ModuleType("fake_worker")
        worker.EXPERIMENT = "E565"

        def worker_main():
            columns = ["x", "y", "epithelium_overlap"]
            seen["scores"] = FakeArchive().table("a", None, columns)[2].to_pylist()
            seen["plain"] = FakeArchive().table("zz", None, ["x"]).num_rows
            seen["experiment"], seen["argv"] = worker.EXPERIMENT, sys.argv[1:]

        worker.main = worker_main
        config = self.root / "config.json"
        config.write_text(
            json.dumps(
                {
                    "epithelium_scores": self.spec,
                    "rerun": {"experiment": "E565-1", "worker": "fake_worker"},
                }
            )
        )
        argv = ["rerun", "--config", str(config), "--scratch", "/s", "--threads", "4"]
        with (
            patch.object(rerun, "Archive", FakeArchive),
            patch.dict(sys.modules, fake_worker=worker),
            patch.object(sys, "argv", argv),
        ):
            rerun.main()
        self.assertEqual(seen["scores"], [0.1, 0.2])
        self.assertEqual(seen["plain"], 2)
        self.assertEqual((seen["experiment"], seen["argv"]), ("E565-1", argv[1:]))


class DerivedJobTest(unittest.TestCase):
    def derive(self, module, **options):
        original = module.render()
        name = "mammaprint-rerun-1"
        job = render.corrected_job(
            original, "E1-1", module.ENTRY, name, card=CARD, **options
        )
        return original, job

    @staticmethod
    def payload(job):
        container = job["spec"]["template"]["spec"]["containers"][0]
        env = {item["name"]: item["value"] for item in container["env"]}
        return json.loads(
            gzip.decompress(base64.b64decode(env[render.PAYLOAD_ENV]))
        ), container

    def test_changes_only_the_scores_entry_point_name_and_revised_config(self):
        for module in (r565, r636):
            original, job = self.derive(
                module, revise=lambda config: config | {"extra": 1}
            )
            before, old = self.payload(original)
            after, new = self.payload(job)
            old_config = json.loads(before.pop(render.CONFIG_NAME))
            config = json.loads(after.pop(render.CONFIG_NAME))
            entry = render.ENTRY.replace(".", "/") + ".py"
            self.assertEqual(after.pop(entry), (render.ROOT / entry).read_text())
            self.assertEqual(before, after)
            self.assertEqual(config.pop("extra"), 1)
            self.assertEqual(
                config.pop("rerun"), {"experiment": "E1-1", "worker": module.ENTRY}
            )
            scores = config.pop("epithelium_scores")
            self.assertEqual(config, old_config)
            self.assertEqual(scores["column"], "epithelium_area_p50")
            self.assertEqual(
                {split: row["sha256"] for split, row in scores["files"].items()}, SHA
            )
            self.assertEqual(new["resources"], old["resources"])
            self.assertEqual(new["image"], old["image"])
            self.assertEqual(new["volumeMounts"][2:], old["volumeMounts"])
            self.assertTrue(all(row["readOnly"] for row in new["volumeMounts"][:2]))
            self.assertIn(f"-m {render.ENTRY} --config", new["args"][0])
            self.assertNotIn(original["metadata"]["name"], new["args"][0])
            self.assertEqual(module.render(), original)

    def test_parent_result_requires_the_corrected_run(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "parent.json"
            with self.assertRaisesRegex(FileNotFoundError, "Run E565-1"):
                render.parent_result(path, "E565-1")
            path.write_text(json.dumps({"experiment": "E565"}))
            with self.assertRaisesRegex(ValueError, "not an E565-1"):
                render.parent_result(path, "E565-1")

    def test_refuses_unpublished_scores_and_unknown_workers(self):
        pending = CARD | {"artifact_root": "/mnt/projects/<run_id>"}
        with self.assertRaisesRegex(ValueError, "Publish"):
            render.score_inputs(("train",), pending)
        test = {"file": "scores-test.private.parquet", "sha256": "<run_id>"}
        held = CARD | {"artifacts": CARD["artifacts"] | {"test": test}}
        files, _ = render.score_inputs(("train", "val"), held)
        self.assertEqual(set(files), {"train", "val"})
        with self.assertRaisesRegex(ValueError, "Publish"):
            render.score_inputs(("train", "val", "test"), held)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            render.corrected_job(r565.render(), "E1-1", "scripts.other", "a", card=CARD)


if __name__ == "__main__":
    unittest.main()
