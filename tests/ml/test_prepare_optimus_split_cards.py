"""Synthetic split receipts exercise local subset drafts and the complete E90 pin."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.ml import prepare_optimus_split_cards as cards


ALL_ARMS = tuple(cards.ARM_TO_POOL)
FIRST_ARMS = tuple(arm for arm in ALL_ARMS if arm != "h1_tissue")


def store(path, payload):
    raw = json.dumps(payload, sort_keys=True).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class OptimusSplitCardTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.base = cards.read_pinned(
            cards.REVIEW / "card-snapshot.json", cards.ORIGINAL_SHA
        )
        self.lock = cards.read_pinned(
            cards.REVIEW / "split-publication-input-lock.json",
            cards.PUBLICATION_LOCK_SHA,
        )
        development = cards.read_pinned(
            cards.REVIEW / "development-inventory.json", cards.DEVELOPMENT_SHA
        )
        entries = {}
        for index, arm in enumerate(ALL_ARMS, 1):
            card = self.lock["cards"][arm]
            run = f"{index:032x}"
            uris = {"all": card["source_uri"]}
            splits = {}
            for split in cards.SPLITS:
                uri = f"mlflow-artifacts:/3/{run}/artifacts/{card['dataset_name']}_{split}"
                uris[split] = uri
                verified = {k: card["splits"][split][k] for k in cards.STATS}
                verified.update(
                    uri=uri,
                    source_bytes_sha256_index="1" * 64,
                    sample_destination_sha256="2" * 64,
                    sample_destination_bytes=10,
                )
                if split in cards.DEVELOPMENT:
                    original = development["cards"][arm]["splits"][split]
                    verified["development_allowlist"] = {
                        "count": original["exact_roster_matches"],
                        "bytes": original["compressed_listed_bytes"],
                        "largest_bag": original["largest_listed_file"],
                        "inventory_sha256": original["inventory_sha256"],
                    }
                splits[split] = verified
            path = self.root / f"{arm}.synthetic.json"
            checksum = store(
                path,
                {
                    "status": "ready",
                    "workflow": "l1-optimus-split-publication",
                    "card_commit": cards.ORIGINAL_COMMIT,
                    "card_path": card["path"],
                    "card_blob_sha1": card["blob_sha1"],
                    "name": card["dataset_name"],
                    "source_inventory_sha256": card["source_inventory_sha256"],
                    "input_lock_sha256": cards.PUBLICATION_LOCK_SHA,
                    "mapping_sha256": self.lock["mapping_sha256"],
                    "run_id": run,
                    "uris": uris,
                    "verified_splits": splits,
                },
            )
            entries[arm] = {"path": path.name, "sha256": checksum}
        self.index_all = self.root / "receipt-all.json"
        self.index_first = self.root / "receipt-first.json"
        store(self.index_all, entries)
        store(self.index_first, {arm: entries[arm] for arm in FIRST_ARMS})
        self.original = self.snapshot("original", self.base["commit"])

    def snapshot(self, name, commit, replacement=None):
        replacement = replacement or {}
        rows = []
        for card in self.base["cards"]:
            content = replacement.get(card["path"])
            if content is not None:
                card = card | {
                    "base64": base64.b64encode(content).decode(),
                    "blob_sha1": cards.blob_sha1(content),
                }
            rows.append(card)
        result = self.root / f"{name}.json"
        store(result, self.base | {"commit": commit, "cards": rows})
        return result

    def updated_files(self, draft):
        edits = json.loads((draft / "card-updates.json").read_bytes())["cards"]
        return {row["path"]: row["content"].encode() for row in edits}

    def apply_check(self, snapshot, draft, worktree_name):
        directory = self.root / worktree_name
        for row in json.loads(snapshot.read_bytes())["cards"]:
            path = directory / row["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(row["base64"], validate=True))
        subprocess.run(
            ["git", "apply", "--check", str(draft / "optimus-split-cards.patch")],
            cwd=directory,
            check=True,
            capture_output=True,
        )

    def pin(self, draft, snapshot, name):
        target = self.root / name
        checksum = hashlib.sha256(draft.read_bytes()).hexdigest()
        with contextlib.redirect_stdout(io.StringIO()):
            cards.pin_pool(draft, checksum, snapshot, target)
        return json.loads(target.read_bytes())

    def test_stage_three_and_resume_four_against_advanced_branch(self):
        old_default = self.root / "default"
        cards.patch_cards(self.original, self.index_all, old_default)
        expected = self.updated_files(old_default)
        self.assertEqual(len(expected), 4)

        partial = self.root / "partial"
        cards.patch_cards(self.original, self.index_first, partial, FIRST_ARMS)
        changes = self.updated_files(partial)
        self.assertEqual(
            set(changes), {self.lock["cards"][a]["path"] for a in FIRST_ARMS}
        )
        self.assertTrue(
            all(content == expected[path] for path, content in changes.items())
        )
        self.assertFalse((partial / "pending-pool-lock.json").exists())
        self.apply_check(self.original, partial, "original-worktree")

        advanced = self.snapshot("advanced", "b" * 40, changes)
        same_partial = self.root / "same-partial"
        cards.patch_cards(advanced, self.index_first, same_partial, FIRST_ARMS)
        self.assertEqual(self.updated_files(same_partial), {})
        self.assertEqual((same_partial / "optimus-split-cards.patch").read_bytes(), b"")
        self.assertFalse((same_partial / "pending-pool-lock.json").exists())

        final = self.root / "final"
        cards.patch_cards(advanced, self.index_all, final)
        tail = self.updated_files(final)
        self.assertEqual(set(tail), {self.lock["cards"]["h1_tissue"]["path"]})
        self.assertEqual(changes | tail, expected)
        self.apply_check(advanced, final, "advanced-worktree")
        draft = final / "pending-pool-lock.json"
        with self.assertRaisesRegex(ValueError, "does not contain the exact four"):
            self.pin(draft, advanced, "premature-pool.json")

        published = self.snapshot("published", "c" * 40, changes | tail)
        lock = self.pin(draft, published, "published-pool.json")
        self.assertEqual(lock["card_commit"], "c" * 40)
        self.assertTrue(
            all(
                set(scopes) == set(cards.DEVELOPMENT)
                for group in lock["groups"].values()
                for scopes in group.values()
            )
        )
        complete_recheck = self.root / "complete-recheck"
        cards.patch_cards(published, self.index_all, complete_recheck)
        self.assertEqual(self.updated_files(complete_recheck), {})
        self.assertEqual(
            self.pin(
                complete_recheck / "pending-pool-lock.json",
                published,
                "pool-recheck.json",
            ),
            lock,
        )

    def test_reject_other_changes_and_incomplete_pool_draft(self):
        with self.assertRaisesRegex(ValueError, "exactly four source"):
            cards.patch_cards(
                self.original, self.index_first, self.root / "default-short"
            )
        with self.assertRaisesRegex(ValueError, "exactly one source.*selected arm"):
            cards.patch_cards(
                self.original, self.index_all, self.root / "mis-scoped", FIRST_ARMS
            )

        result = self.root / "draft"
        cards.patch_cards(self.original, self.index_all, result)
        changes = self.updated_files(result)
        selected_path = self.lock["cards"][FIRST_ARMS[0]]["path"]
        altered = self.snapshot(
            "altered",
            "d" * 40,
            {selected_path: changes[selected_path] + b"# alternate comment\n"},
        )
        with self.assertRaisesRegex(ValueError, "exact receipt-derived bytes"):
            cards.patch_cards(
                altered, self.index_first, self.root / "reject-comment", FIRST_ARMS
            )
        unselected = self.lock["cards"]["h1_tissue"]["path"]
        other = self.snapshot(
            "unselected-altered", "e" * 40, {unselected: changes[unselected]}
        )
        with self.assertRaisesRegex(ValueError, "unselected card or control"):
            cards.patch_cards(
                other, self.index_first, self.root / "reject-other", FIRST_ARMS
            )

        partial_draft = json.loads((result / "pending-pool-lock.json").read_bytes())
        partial_draft["expected_card_blobs"].pop(unselected)
        malformed = self.root / "partial-pool.json"
        store(malformed, partial_draft)
        published = self.snapshot("complete", "c" * 40, changes)
        with self.assertRaisesRegex(
            ValueError, "exactly four updated Optimus card blobs"
        ):
            self.pin(malformed, published, "reject-partial-pool.json")
