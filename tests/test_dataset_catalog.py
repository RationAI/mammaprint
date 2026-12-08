from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from typing import ClassVar


_SPEC = importlib.util.spec_from_file_location(
    "dataset_catalog",
    Path(__file__).resolve().parents[1] / "scripts" / "ml" / "dataset_catalog.py",
)
catalog = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(catalog)

LEVELS = {2: {"level": 2, "mpp": 0.97, "tile_extent": 224, "stride": 112}}
RUN = "a" * 32
SPLIT_RUN = "b" * 32

SPLIT_CARD = f"""# @package dataset.levels.2
# CM5 Virchow2 embeddings. Selection used a cap of 3,000 tiles per slide.
defaults:
  - /data/levels/l2@_here_
  - _self_
name: l2_cancer_mask_5_embed
uris:
  all: "mlflow-artifacts:/3/{RUN}/artifacts/embeddings"
  train: "mlflow-artifacts:/3/{SPLIT_RUN}/artifacts/embeddings_train"
  val: "mlflow-artifacts:/3/{SPLIT_RUN}/artifacts/embeddings_val"
  test: "mlflow-artifacts:/3/{SPLIT_RUN}/artifacts/embeddings_test"
"""

PLACEHOLDER_CARD = f"""# @package dataset.levels.2
name: l2_tissue_embed
uris:
  all: "mlflow-artifacts:/3/{RUN}/artifacts/embeddings"
  train: "mlflow-artifacts:/3/<run_id>/artifacts/train"
"""


def record(rid, title, *, text="", verdict="improved"):
    return {
        "id": rid,
        "date": "2026-12-06",
        "title": title,
        "status": "completed",
        "description": text,
        "data": {"source": text, "split": "-"},
        "comparisons": [
            {
                "baseline": "x",
                "changes": [],
                "held_fixed": "-",
                "verdict": verdict,
                "result": text,
            }
        ],
        "links": [],
    }


class ParseCardTest(unittest.TestCase):
    def test_full_split_embedded_card(self) -> None:
        card = catalog.parse_card(
            "configs/data/embedded/cancer_mask_5/l2.yaml", SPLIT_CARD, LEVELS
        )
        self.assertEqual(card["id"], "embedded/cancer_mask_5/l2")
        self.assertEqual(card["level"], 2)
        self.assertEqual(card["mpp"], 0.97)
        self.assertEqual(card["encoder"], "Virchow2")
        self.assertEqual(card["mask"], "cancer_mask_5")
        self.assertEqual(card["tile_cap"], 3000)
        self.assertEqual(card["split_state"], "train/val/test")
        self.assertEqual(card["run_ids"], [RUN, SPLIT_RUN])
        self.assertEqual(card["issues"], [])

    def test_placeholder_split_is_an_issue_for_embedded_and_a_note_for_tiled(
        self,
    ) -> None:
        embedded = catalog.parse_card(
            "configs/data/embedded/tissue_only/l2.yaml", PLACEHOLDER_CARD, LEVELS
        )
        self.assertEqual(embedded["split_state"], "whole artifact only")
        self.assertTrue(any("placeholders" in i for i in embedded["issues"]))
        tiled = catalog.parse_card(
            "configs/data/tiled/tissue_only/l2.yaml", PLACEHOLDER_CARD, LEVELS
        )
        self.assertFalse(tiled["issues"])
        self.assertTrue(any("placeholders" in n for n in tiled["notes"]))

    def test_optimus_encoder_and_mask_from_family(self) -> None:
        card = catalog.parse_card(
            "configs/data/embedded/cancer_mask_5_h_optimus_1/l2.yaml",
            SPLIT_CARD,
            LEVELS,
        )
        self.assertEqual(card["encoder"], "H-optimus-1")
        self.assertEqual(card["mask"], "cancer_mask_5")

    def test_midnight_encoder_and_mask_from_family(self) -> None:
        for family, encoder in (
            ("cancer_mask_5_midnight_12k", "Midnight-12k"),
            ("cancer_mask_5_midnight_12k_spectra", "Midnight-12k-SPECTRA"),
        ):
            card = catalog.parse_card(
                f"configs/data/embedded/{family}/l1.yaml", SPLIT_CARD, LEVELS
            )
            self.assertEqual(card["encoder"], encoder)
            self.assertEqual(card["mask"], "cancer_mask_5")

    def test_unparseable_card_is_reported(self) -> None:
        card = catalog.parse_card(
            "configs/data/embedded/x/l2.yaml", "name: [unclosed", LEVELS
        )
        self.assertTrue(any("YAML does not parse" in i for i in card["issues"]))

    def test_dataset_card_filter(self) -> None:
        self.assertTrue(
            catalog.is_dataset_card("configs/data/embedded/cancer_mask_5/l2.yaml")
        )
        self.assertTrue(catalog.is_dataset_card("configs/data/features/mitosis.yaml"))
        self.assertFalse(catalog.is_dataset_card("configs/data/levels/l2.yaml"))
        self.assertFalse(catalog.is_dataset_card("configs/data/_template.yaml"))
        self.assertFalse(catalog.is_dataset_card("configs/data/sources/pyramid.yaml"))


class JoinRegisterTest(unittest.TestCase):
    def cards(self):
        base = catalog.parse_card(
            "configs/data/embedded/cancer_mask_5/l2.yaml", SPLIT_CARD, LEVELS
        )
        stain = catalog.parse_card(
            "configs/data/embedded/cancer_mask_5/l2_stain.yaml",
            SPLIT_CARD.replace(RUN, "c" * 32),
            LEVELS,
        )
        return catalog.join_register([base, stain], self.records)

    records: ClassVar[list[dict]] = [
        record("E1", "Ridge on the L2 CM5 card", text=f"uses run {SPLIT_RUN}"),
        record("E2", "Compare L2 CM5 cutoffs", text="L2 CM5 mean embeddings"),
        record("E3", "Stain augmentation on L2 CM5", text="L2 CM5 stain views"),
        record("E4", "Produce L3 CM9 tiles", text="L3 CM9"),
    ]

    def test_strong_link_by_run_id_and_evaluation(self) -> None:
        base, _ = self.cards()
        self.assertEqual([m["id"] for m in base["register"]], ["E1"])
        self.assertEqual(base["register"][0]["match"], "1 run ID")
        self.assertTrue(base["evaluated_in_register"])

    def test_weak_label_matches_respect_level_and_variant(self) -> None:
        base, stain = self.cards()
        self.assertEqual(
            [m["id"] for m in base["register_label_matches"]], ["E2", "E3"]
        )
        # The stain variant shares the split run with E1 but only E3 names the stain variant.
        self.assertEqual([m["id"] for m in stain["register_label_matches"]], ["E3"])

    def test_orphan_producers_exclude_linked_records(self) -> None:
        cards = self.cards()
        recs = [
            *self.records,
            record("P1", "Generate uncapped L2 embeddings", verdict="pending"),
        ]
        self.assertEqual(
            [r["id"] for r in catalog.orphan_producers(cards, recs)], ["P1"]
        )


LEGACY_CARD = """# @package _global_
dataset:
  name: mou_3_224
  level: 3
  uris:
    train: "mlflow-artifacts:/3/%s/artifacts/mou_3_224_train"
""" % ("d" * 32)


class LegacyAndConsolidateTest(unittest.TestCase):
    def test_legacy_card_is_parsed_and_flagged(self) -> None:
        card = catalog.parse_card(
            "configs/data/tiled/mou_3_224.yaml", LEGACY_CARD, LEVELS
        )
        self.assertEqual(card["schema"], "legacy")
        self.assertEqual(card["level"], 3)
        self.assertEqual(card["name"], "mou_3_224")
        self.assertEqual(card["splits"]["train"], "mlflow")
        self.assertTrue(any("Legacy card format" in i for i in card["issues"]))

    def test_example_run_ids_are_placeholders(self) -> None:
        self.assertEqual(
            catalog.split_status("mlflow-artifacts:/3/example/artifacts/x"),
            "placeholder",
        )

    def test_consolidate_writes_only_missing_current_cards(self) -> None:
        import tempfile

        def card(path, schema="current", present=("origin/x",), source="origin/x"):
            return {
                "path": path,
                "schema": schema,
                "present_in": list(present),
                "canonical_source": source,
                "content": f"name: {path}\n",
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs/data/embedded/a").mkdir(parents=True)
            (root / "configs/data/embedded/a/exists.yaml").write_text("keep\n")
            cards = [
                card("configs/data/embedded/a/new.yaml"),
                card("configs/data/embedded/a/exists.yaml"),
                card("configs/data/tiled/legacy.yaml", schema="legacy"),
                card("configs/data/embedded/a/here.yaml", present=("working tree",)),
                card(
                    "configs/data/embedded/a/wt.yaml",
                    source="uncommitted in worktree other",
                ),
            ]
            written, skipped = catalog.consolidate(cards, root=root)
            self.assertEqual(
                [p for p, _ in written], ["configs/data/embedded/a/new.yaml"]
            )
            self.assertEqual(
                (root / "configs/data/embedded/a/new.yaml").read_text(),
                "name: configs/data/embedded/a/new.yaml\n",
            )
            self.assertEqual(
                (root / "configs/data/embedded/a/exists.yaml").read_text(), "keep\n"
            )
            self.assertEqual(
                sorted(r for _, r in skipped),
                [
                    "file already exists",
                    "legacy format",
                    "only uncommitted in another worktree",
                ],
            )


if __name__ == "__main__":
    unittest.main()
