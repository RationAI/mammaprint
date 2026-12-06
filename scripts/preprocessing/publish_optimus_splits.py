"""Publish the locked L1 Optimus split artifacts by copying the original Parquets."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

from mlflow import MlflowClient

from preprocessing.slide_statistics import (
    _staged_file,
    digest,
    file_digest,
    write_json,
)
from scripts.ml.magnification_mask_policies import load_reference_roster


SPLITS = ("train", "val", "test")
WORKFLOW = "l1-optimus-split-publication"
CARD_COMMIT = "c01a8d52a9b9c2f60cb439b61905e8b33c090796"
EXPERIMENT = "3"


def load_mapping(path, expected_hash):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError("Pinned split mapping checksum changed")
    assignment = {}
    for row in csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline="")):
        stem = Path(row["path"]).stem
        if not stem or stem in assignment or row["split"] not in SPLITS:
            raise ValueError(
                "Invalid or duplicated slide assignment in the frozen mapping"
            )
        assignment[stem] = row["split"]
    return assignment


def list_bags(client, run_id, directory):
    rows = {}
    for file in client.list_artifacts(run_id, directory):
        path = Path(file.path)
        if (
            file.is_dir
            or path.suffix != ".parquet"
            or path.parent.as_posix() != directory
            or path.stem in rows
            or not isinstance(file.file_size, int)
            or file.file_size <= 0
        ):
            raise ValueError("Unexpected artifact in the locked embedding directory")
        rows[path.stem] = {"name": path.name, "bytes": file.file_size}
    return rows


def stats(rows):
    sizes = [row["bytes"] for row in rows.values()]
    return {
        "count": len(rows),
        "bytes": sum(sizes),
        "largest_bag": max(sizes, default=0),
        "inventory_sha256": digest(rows),
    }


def partition_source(client, source_id, card, mapping):
    if client.get_run(source_id).info.status != "FINISHED":
        raise ValueError("Expected a finished source embedding run")
    source = list_bags(client, source_id, "embeddings")
    observed = stats(source)
    expected = {
        "count": card["source_members"],
        "bytes": card["source_bytes"],
        "largest_bag": card["source_largest_bag"],
        "inventory_sha256": card["source_inventory_sha256"],
    }
    if observed != expected or source.keys() - mapping.keys():
        raise ValueError("Source does not match the reviewed manifest and mapping")
    partitions = {split: {} for split in SPLITS}
    for stem, row in source.items():
        partitions[mapping[stem]][stem] = row
    for split, rows in partitions.items():
        if any(
            card["splits"][split][key] != value for key, value in stats(rows).items()
        ):
            raise ValueError(
                f"Source {split} assignment does not match the reviewed split map"
            )
    return partitions


def atomic_json(path, data):
    temp = path.with_suffix(f"{path.suffix}.new")
    write_json(temp, data)
    temp.replace(path)


def publication_run(client, state, tags):
    marker = state / "identity.json"
    if marker.is_file():
        old = json.loads(marker.read_bytes())
        if old.get("tags") != tags:
            raise ValueError("Existing publication state has a different identity")
        run = client.get_run(old["run_id"])
        if any(run.data.tags.get(key) != value for key, value in tags.items()):
            raise ValueError("Remote publication run identity differs from local state")
    else:
        run = client.create_run(
            EXPERIMENT, tags=tags, run_name=tags["dataset_name"] + "-split-publication"
        )
        atomic_json(marker, {"run_id": run.info.run_id, "tags": tags})
    expected_uri = f"mlflow-artifacts:/{EXPERIMENT}/{run.info.run_id}/artifacts"
    if (
        run.info.experiment_id != EXPERIMENT
        or run.info.artifact_uri.rstrip("/") != expected_uri
    ):
        raise ValueError(
            "Publication run resolved outside the reviewed MLflow artifact route"
        )
    return run.info.run_id, expected_uri


def load_progress(path):
    rows = {}
    if path.exists():
        with path.open() as stream:
            for line in stream:
                stem, sha = json.loads(line)
                if stem in rows or not re.fullmatch(r"[0-9a-f]{64}", sha):
                    raise ValueError("Invalid or duplicate publication progress record")
                rows[stem] = sha
    return rows


def publish_files(client, run_id, root_uri, card, partitions, scratch, progress):
    data = load_progress(progress)
    prior_members = set().union(*(set(rows) for rows in partitions.values()))
    if data.keys() - prior_members:
        raise ValueError(
            "Publication progress contains keys outside the locked archive"
        )
    split_receipts = {}
    with progress.open("a", encoding="utf-8") as journal:
        for split, expected in partitions.items():
            part = f"{card['dataset_name']}_{split}"
            known = list_bags(client, run_id, part)
            if known.keys() - expected.keys() or any(
                expected[k] != v for k, v in known.items()
            ):
                raise ValueError(
                    f"Existing destination contains unexpected {split} artifact metadata"
                )
            for i, (stem, item) in enumerate(sorted(expected.items()), start=1):
                if stem in data:
                    if known.get(stem) != item:
                        raise ValueError(
                            "A previously verified object is absent from the destination"
                        )
                    continue
                with _staged_file(
                    card["source_uri"], None, item["name"], item["bytes"], scratch
                ) as source:
                    if source.name != item["name"]:
                        raise ValueError(
                            "Staged artifact filename differs from the frozen source"
                        )
                    sha = file_digest(source)
                    client.log_artifact(run_id, str(source), artifact_path=part)
                journal.write(json.dumps([stem, sha]) + "\n")
                journal.flush()
                os.fsync(journal.fileno())
                data[stem] = sha
                if i % 100 == 0:
                    print(
                        f"Verified and uploaded {i}/{len(expected)} {split} objects",
                        flush=True,
                    )
            published = list_bags(client, run_id, part)
            if published != expected:
                raise ValueError(f"Destination inventory differs for {split}")
            destination = f"{root_uri}/{part}"
            sample = min(published, key=lambda stem: (published[stem]["bytes"], stem))
            info = published[sample]
            with _staged_file(
                destination, None, info["name"], info["bytes"], scratch
            ) as check:
                if file_digest(check) != data[sample]:
                    raise ValueError(f"Destination SHA-256 readback failed for {split}")
            split_receipts[split] = {
                **stats(published),
                "uri": destination,
                "source_bytes_sha256_index": digest(
                    {stem: data[stem] for stem in published}
                ),
                "sample_destination_sha256": data[sample],
                "sample_destination_bytes": info["bytes"],
            }
    return split_receipts


def run(args):
    started = perf_counter()
    if file_digest(args.lock) != args.lock_sha256:
        raise ValueError("Reviewed publication lock checksum differs")
    lock = json.loads(args.lock.read_bytes())
    if lock["card_commit"] != CARD_COMMIT:
        raise ValueError("Reviewed dataset card revision differs")
    card = lock["cards"][args.arm]
    match = re.fullmatch(
        r"mlflow-artifacts:/3/([0-9a-f]{32})/artifacts/embeddings", card["source_uri"]
    )
    if match is None or card["unmapped_members"] != 0:
        raise ValueError("Locked source URI or mapping coverage is invalid")
    mapping = load_mapping(args.mapping, lock["mapping_sha256"])
    if dict(Counter(mapping.values())) != lock["mapping_split_counts"]:
        raise ValueError("Frozen mapping does not contain the reviewed split counts")
    roster = load_reference_roster(
        {
            "reference_roster": {
                "path": str(args.roster),
                "sha256": lock["reference_roster_sha256"],
            }
        }
    )
    if not roster or any(
        mapping.get(stem) != row["split"] for stem, row in roster.items()
    ):
        raise ValueError(
            "Frozen development roster disagrees with the publication mapping"
        )
    client = MlflowClient()
    partitions = partition_source(client, match.group(1), card, mapping)
    args.output.mkdir(mode=0o700, exist_ok=True)
    with (args.output / "publication.lock").open("a") as exclusive:
        fcntl.flock(exclusive.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        tags = {
            "workflow": WORKFLOW,
            "dataset_name": card["dataset_name"],
            "source_run_id": match.group(1),
            "split_mapping_sha256": lock["mapping_sha256"],
            "split_input_lock_sha256": args.lock_sha256,
            "card_git_commit": CARD_COMMIT,
        }
        run_id, root_uri = publication_run(client, args.output, tags)
        published = publish_files(
            client,
            run_id,
            root_uri,
            card,
            partitions,
            args.scratch,
            args.output / "progress.jsonl",
        )
        for split in ("train", "val"):
            subset = {
                stem: row for stem, row in partitions[split].items() if stem in roster
            }
            if len(subset) != sum(r["split"] == split for r in roster.values()):
                raise ValueError(
                    "Published split failed the required benchmark coverage"
                )
            published[split]["development_allowlist"] = stats(subset)
        receipt = {
            "status": "ready",
            "workflow": WORKFLOW,
            "card_commit": CARD_COMMIT,
            "card_path": card["path"],
            "card_blob_sha1": card["blob_sha1"],
            "name": card["dataset_name"],
            "source_inventory_sha256": card["source_inventory_sha256"],
            "input_lock_sha256": args.lock_sha256,
            "mapping_sha256": lock["mapping_sha256"],
            "run_id": run_id,
            "uris": {
                "all": card["source_uri"],
                **{part: row["uri"] for part, row in published.items()},
            },
            "verified_splits": published,
            "seconds": perf_counter() - started,
        }
        remote_receipt = args.output / "optimus_split_data_card.json"
        atomic_json(remote_receipt, receipt)
        client.log_artifact(run_id, str(remote_receipt), artifact_path="metadata")
        client.set_terminated(run_id, status="FINISHED")
        atomic_json(args.output / "split-publication-receipt.json", receipt)
        print(
            json.dumps({"status": "ready", "run_id": run_id, "uris": receipt["uris"]}),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=("h0_cm5", "h1_cm5", "h0_tissue", "h1_tissue"), required=True
    )
    for name in ("lock", "mapping", "roster", "scratch", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
