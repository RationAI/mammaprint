import base64
import gzip
import json
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.ml import l3_a40_pilot_configs as config
from scripts.ml import render_l3_a40_coordinate_shuffle_job as renderer
from scripts.ml.l3_a40_coordinate_shuffle import (
    CheckedL3SpatialScaleDataset,
    CoordinateControlDataset,
    permute_coordinates,
)


class CoordinateControlTests(unittest.TestCase):
    def test_pairs_targets_and_global_rng(self):
        bag = torch.tensor([[i, -i, 10 * i, 100 + i] for i in range(32)])
        reference = bag.clone()
        rng = torch.get_rng_state()
        control = permute_coordinates(bag, "train", "example", 2)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertTrue(torch.equal(bag, reference))
        self.assertTrue(torch.equal(control[:, :-2], bag[:, :-2]))
        self.assertCountEqual(control[:, -2:].tolist(), bag[:, -2:].tolist())
        self.assertTrue(
            torch.equal(control, permute_coordinates(bag, "train", "example", 2))
        )
        self.assertFalse(
            torch.equal(control, permute_coordinates(bag, "val", "example", 2))
        )
        self.assertFalse(torch.equal(control, bag))
        self.assertTrue(
            torch.equal(bag[:1], permute_coordinates(bag[:1], "train", "example", 2))
        )

    def test_loader_preserves_labels_and_control_bag(self):
        bag = torch.tensor([[i, -i, 10 * i, 100 + i] for i in range(32)])
        label, metadata = torch.tensor([0.3]), {"slide_id": "example"}
        loader = object.__new__(CoordinateControlDataset)
        loader.control_split = "val"
        loader.shuffle_fit_seed = 1
        loader._pilot_stems = ["example"]
        with patch.object(
            CheckedL3SpatialScaleDataset,
            "__getitem__",
            return_value=(bag, label, metadata),
        ):
            loader.shuffle_coordinates = False
            observed, observed_label, observed_metadata = loader[0]
            self.assertIs(observed, bag)
            self.assertIs(observed_label, label)
            self.assertIs(observed_metadata, metadata)
            loader.shuffle_coordinates = True
            observed, observed_label, observed_metadata = loader[0]
            self.assertTrue(torch.equal(observed[:, :-2], bag[:, :-2]))
            self.assertFalse(torch.equal(observed[:, -2:], bag[:, -2:]))
            self.assertIs(observed_label, label)
            self.assertIs(observed_metadata, metadata)

    def test_owned_payload_and_resolved_configs(self):
        manifest = renderer.render()
        spec = manifest["spec"]
        pod = spec["template"]["spec"]
        self.assertNotIn("activeDeadlineSeconds", spec)
        self.assertNotIn("activeDeadlineSeconds", pod)
        self.assertEqual(pod["volumes"][1]["emptyDir"], {})
        for unit in pod["initContainers"] + pod["containers"]:
            for bounds in unit["resources"].values():
                self.assertNotIn("ephemeral-storage", bounds)
        (payload,) = [
            e for e in pod["initContainers"][0]["env"] if e["name"] == "E530_PAYLOAD_0"
        ]
        raw = base64.b64decode(payload["value"], validate=True)
        members = json.loads(gzip.decompress(raw))
        self.assertIn(sha256(raw).hexdigest(), pod["initContainers"][0]["args"][0])
        namespace = {"__name__": "trusted_rendered_fixture"}
        exec(compile(members[renderer.RUNNER], renderer.RUNNER, "exec"), namespace)
        config_dir = renderer.ROOT / "configs"
        paths = Path("/stage"), Path("/admitted"), "f" * 64, Path("/out")
        commands = namespace["commands_for"](
            config_dir, paths, lambda argv: config.resolve(config_dir, argv[2:])
        )
        self.assertEqual(
            list(commands),
            [
                "seed-0-coords-true",
                "seed-0-coords-shuffled",
                "seed-1-coords-shuffled",
                "seed-1-coords-true",
                "seed-2-coords-true",
                "seed-2-coords-shuffled",
            ],
        )
        for name, argv in commands.items():
            settings = config.resolve(config_dir, argv[2:])
            self.assertEqual(settings["ml"]["aggregator"]["pe_scale"], 0.1)
            self.assertEqual(settings["trainer"]["max_epochs"], 30)
            self.assertEqual(
                settings["trainer"]["callbacks"]["early_stopping"]["patience"], 10
            )
            self.assertFalse(settings["test_after_fit"])
            self.assertNotIn("test", settings["datamodule"])
            for split in ("train", "val"):
                data = settings["datamodule"][split]
                self.assertEqual(data["shuffle_coordinates"], name.endswith("shuffled"))
                self.assertEqual(data["shuffle_fit_seed"], int(name[5]))
                self.assertEqual(data["_target_"], renderer.TARGET)
