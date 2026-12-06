"""Verify native Optimus split receipts and prepare card changes without publishing them."""

from __future__ import annotations

import argparse
import base64
import difflib
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from preprocessing.slide_statistics import write_json
from scripts.ml.pool_optimus_matched import GROUPS, SPEC_KEYS, load_plan


ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "outputs/mask-error-driven-loop-20261205/optimus-benchmark"
ORIGINAL_COMMIT = "c01a8d52a9b9c2f60cb439b61905e8b33c090796"
ORIGINAL_SHA = "8d615c80324b190f31fda7d39a2a376600dfdc229e5f1002083be99d22459dbb"
PUBLICATION_LOCK_SHA = (
    "869840d367c4b1cfd5ba6740ccc1d337e34d17e8d90f0a1493911fae7ccea996"
)
DEVELOPMENT_SHA = "6165d58c6689adc7b32873490328e143460450c6df828b78bf24d52623658f13"
STATS = ("count", "bytes", "largest_bag", "inventory_sha256")
DEVELOPMENT = ("train", "val")
SPLITS = (*DEVELOPMENT, "test")
ARM_TO_POOL = {
    f"h{n}_{group}": (group, f"h_optimus_{n}") for group in GROUPS for n in (0, 1)
}
HEX40 = re.compile(r"[a-f0-9]{40}")
HEX64 = re.compile(r"[a-f0-9]{64}")
PENDING = b"# Train, validation, and test artifacts are pending publication.\n"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_pinned(path: Path, sha: str):
    payload = path.read_bytes()
    require(
        hashlib.sha256(payload).hexdigest() == sha, f"Checksum mismatch for {path.name}"
    )
    return json.loads(payload)


def blob_sha1(payload: bytes) -> str:
    return hashlib.sha1(
        f"blob {len(payload)}\0".encode() + payload, usedforsecurity=False
    ).hexdigest()


def snapshot(doc):
    require(
        doc["repo"].lower() == "rationai/mammaprint"
        and doc["branch"] == "feat/tiling-values"
        and HEX40.fullmatch(doc["commit"]),
        "Expected a verified snapshot of origin/feat/tiling-values",
    )
    cards = {}
    for row in doc["cards"]:
        raw = base64.b64decode(row["base64"], validate=True)
        require(
            row["path"] not in cards and blob_sha1(raw) == row["blob_sha1"],
            "Card snapshot blob does not match Git's SHA-1",
        )
        cards[row["path"]] = (raw, row["blob_sha1"])
    return doc["commit"], cards


def split_intake(path, sha, card, development, lock):
    receipt = read_pinned(path, sha)
    expected = {
        "status": "ready",
        "workflow": "l1-optimus-split-publication",
        "card_commit": ORIGINAL_COMMIT,
        "card_path": card["path"],
        "card_blob_sha1": card["blob_sha1"],
        "name": card["dataset_name"],
        "source_inventory_sha256": card["source_inventory_sha256"],
        "input_lock_sha256": PUBLICATION_LOCK_SHA,
        "mapping_sha256": lock["mapping_sha256"],
    }
    require(
        all(receipt.get(key) == value for key, value in expected.items()),
        "Receipt identity does not match the reviewed source card, mapping and publication lock",
    )
    run = receipt["run_id"]
    require(
        re.fullmatch(r"[a-f0-9]{32}", run) and run != card["source_uri"].split("/")[2],
        "Expected a distinct native MLflow publication run",
    )
    uris = {
        "all": card["source_uri"],
        **{
            split: f"mlflow-artifacts:/3/{run}/artifacts/{card['dataset_name']}_{split}"
            for split in SPLITS
        },
    }
    require(
        receipt["uris"] == uris and set(receipt["verified_splits"]) == set(SPLITS),
        "Split URI does not match the verified native MLflow run and dataset name",
    )
    pool = {}
    for split, result in receipt["verified_splits"].items():
        frozen = card["splits"][split]
        require(
            result.get("uri") == uris[split]
            and all(result.get(key) == frozen[key] for key in STATS),
            f"Published {split} inventory differs from the original split partition",
        )
        require(
            all(
                HEX64.fullmatch(result.get(key, ""))
                for key in ("source_bytes_sha256_index", "sample_destination_sha256")
            )
            and type(result.get("sample_destination_bytes")) is int
            and 0 < result["sample_destination_bytes"] <= result["largest_bag"],
            f"Published {split} lacks source checksum and destination readback evidence",
        )
        if split in DEVELOPMENT:
            ref = development["splits"][split]
            wanted = dict(
                zip(
                    STATS,
                    (
                        ref["exact_roster_matches"],
                        ref["compressed_listed_bytes"],
                        ref["largest_listed_file"],
                        ref["inventory_sha256"],
                    ),
                    strict=True,
                )
            )
            require(
                result.get("development_allowlist") == wanted,
                f"Published {split} benchmark allowlist differs from the original development inventory",
            )
            pool[split] = {key: ref[key] for key in SPEC_KEYS - {"uri"}} | {
                "uri": uris[split]
            }
    return run, uris, pool


def patch_cards(current_snapshot: Path, receipt_index: Path, output: Path, arms=None):
    original_commit, original = snapshot(
        read_pinned(REVIEW / "card-snapshot.json", ORIGINAL_SHA)
    )
    current_commit, current = snapshot(json.loads(current_snapshot.read_bytes()))
    lock = read_pinned(
        REVIEW / "split-publication-input-lock.json", PUBLICATION_LOCK_SHA
    )
    development = read_pinned(REVIEW / "development-inventory.json", DEVELOPMENT_SHA)
    require(
        original_commit
        == lock["card_commit"]
        == development["card_commit"]
        == ORIGINAL_COMMIT,
        "Original snapshot, publication lock and inventory disagree",
    )
    all_arms = set(ARM_TO_POOL)
    selected = all_arms if arms is None else set(arms)
    require(
        set(lock["cards"]) == all_arms and len(original) == 6,
        "Expected the four locked Optimus cards and two original controls",
    )
    require(
        selected
        and selected <= all_arms
        and (arms is None or len(selected) == len(arms)),
        "Select a nonempty set of distinct reviewed Optimus arms",
    )
    complete = selected == all_arms
    selected_paths = {lock["cards"][arm]["path"] for arm in selected}
    require(
        all(
            path in current and (path in selected_paths or current[path] == blob)
            for path, blob in original.items()
        ),
        "A reviewed card is missing or an unselected card or control differs from its original bytes",
    )
    entries = json.loads(receipt_index.read_bytes())
    require(
        set(entries) == selected,
        "Supply exactly four source publication receipts"
        if arms is None
        else "Supply exactly one source publication receipt for each selected arm",
    )
    updates, diff, runs = [], [], set()
    expected_blobs = {path: sha for path, (_, sha) in original.items()}
    groups = {
        group: {
            "virchow2": {
                split: {
                    key: development["cards"][f"virchow2_{group}"]["splits"][split][key]
                    for key in SPEC_KEYS
                }
                for split in DEVELOPMENT
            }
        }
        for group in GROUPS
    }
    for arm, (group, encoder) in ARM_TO_POOL.items():
        if arm not in selected:
            continue
        card = lock["cards"][arm]
        path = card["path"]
        raw, old_sha = original[path]
        receipt = entries[arm]
        run, uris, pool = split_intake(
            receipt_index.parent / receipt["path"],
            receipt["sha256"],
            card,
            development["cards"][arm],
            lock,
        )
        require(
            run not in runs, "Each dataset card requires its own split publication run"
        )
        runs.add(run)
        body = yaml.safe_load(raw)
        require(
            old_sha == card["blob_sha1"]
            and body["name"] == card["dataset_name"]
            and body["stride"] == 224
            and body["uris"] == {"all": uris["all"]}
            and raw.endswith(b"\n")
            and raw.count(PENDING) == 1
            and raw.splitlines()[-1] == f'  all: "{uris["all"]}"'.encode(),
            "Source card format or provenance changed",
        )
        split_lines = "".join(
            f'  {split}: "{uris[split]}"\n' for split in SPLITS
        ).encode()
        updated = raw.replace(PENDING, b"", 1) + split_lines
        require(
            yaml.safe_load(updated) == body | {"uris": uris},
            "YAML parse changed unexpectedly",
        )
        expected_blobs[path] = blob_sha1(updated)
        groups[group][encoder] = pool
        if current[path] == (updated, expected_blobs[path]):
            continue
        require(
            current[path] == (raw, old_sha),
            f"Current card for {arm} differs from both its original and exact receipt-derived bytes",
        )
        updates.append(
            {
                "path": path,
                "old_blob_sha1": old_sha,
                "new_blob_sha1": expected_blobs[path],
                "content": updated.decode(),
                "receipt_sha256": receipt["sha256"],
            }
        )
        diff.extend(
            difflib.unified_diff(
                raw.decode().splitlines(keepends=True),
                updated.decode().splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
            )
        )
    require(
        output.parent.is_dir() and not output.exists(),
        "Use a new patch output directory under an existing parent",
    )
    with TemporaryDirectory(prefix=".optimus-cards-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        (stage / "optimus-split-cards.patch").write_text(
            "".join(diff), encoding="utf-8"
        )
        write_json(
            stage / "card-updates.json",
            {
                "branch": "feat/tiling-values",
                "verified_parent": current_commit,
                "cards": updates,
            },
        )
        if complete:
            draft = {
                "verified_parent": current_commit,
                "expected_card_blobs": expected_blobs,
                "roster_sha256": lock["reference_roster_sha256"],
                "groups": groups,
            }
            if not updates:
                draft["already_published_commit"] = current_commit
            write_json(stage / "pending-pool-lock.json", draft)
        os.rename(stage, output)


def pin_pool(draft_path: Path, draft_sha: str, current_snapshot: Path, output: Path):
    draft = read_pinned(draft_path, draft_sha)
    _, original = snapshot(read_pinned(REVIEW / "card-snapshot.json", ORIGINAL_SHA))
    publication = read_pinned(
        REVIEW / "split-publication-input-lock.json", PUBLICATION_LOCK_SHA
    )
    updated = {card["path"] for card in publication["cards"].values()}
    expected = draft["expected_card_blobs"]
    require(
        len(original) == 6
        and len(updated) == 4
        and set(expected) == set(original)
        and all(
            HEX40.fullmatch(expected[path])
            and ((expected[path] != original_sha) == (path in updated))
            for path, (_, original_sha) in original.items()
        ),
        "Pool pin requires exactly four updated Optimus card blobs and both original control blobs",
    )
    commit, remote = snapshot(json.loads(current_snapshot.read_bytes()))
    parent = draft["verified_parent"]
    already_published = draft.get("already_published_commit")
    require(
        (already_published is None or already_published == parent)
        and (commit != parent or commit == already_published)
        and all(
            path in remote and remote[path][1] == sha for path, sha in expected.items()
        ),
        "The current branch does not contain the exact four updated cards and two controls",
    )
    lock = {
        "card_commit": commit,
        "roster_sha256": draft["roster_sha256"],
        "groups": draft["groups"],
    }
    payload = (json.dumps(lock, indent=2, sort_keys=True) + "\n").encode()
    checksum = hashlib.sha256(payload).hexdigest()
    with TemporaryDirectory(prefix="optimus-pool-lock-") as temp:
        candidate = Path(temp) / "lock.json"
        candidate.write_bytes(payload)
        for group in GROUPS:
            require(
                all(
                    set(s) == set(DEVELOPMENT)
                    for s in load_plan(candidate, checksum, group)["sources"].values()
                ),
                "Expected explicit development partitions in the pool lock",
            )
    with output.open("xb") as stream:
        stream.write(payload)
    print(checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    patch = modes.add_parser("patch")
    patch.add_argument("--receipt-index", type=Path, required=True)
    patch.add_argument("--arms", nargs="+", choices=tuple(ARM_TO_POOL))
    pool = modes.add_parser("pin-pool")
    pool.add_argument("--draft", type=Path, required=True)
    pool.add_argument("--draft-sha256", required=True)
    for mode in (patch, pool):
        mode.add_argument("--current-snapshot", type=Path, required=True)
        mode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "patch":
        patch_cards(args.current_snapshot, args.receipt_index, args.output, args.arms)
    else:
        pin_pool(args.draft, args.draft_sha256, args.current_snapshot, args.output)


if __name__ == "__main__":
    main()
