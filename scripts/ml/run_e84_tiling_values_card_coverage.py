"""Check mounted L2 augmentation card readiness without reading embedding vectors."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from preprocessing.embedding_selection import EMBED_DIM, TILE_SCHEMA, selection_digest
from preprocessing.slide_statistics import digest, file_digest, load_membership
from scripts.ml.magnification_mask_policies import load_reference_roster


COMMIT = "43bdc925de8111d4557d3c779ceddc221e278df8"
BRANCH = "feat/tiling-values"
AUG_ROOT = "l2-augmentation-v1"
VIEW_NAMES = ("rotation", "stain", "stain-rotation")
PROJECT_PREFIX = PurePosixPath("/mnt/projects/mammaprint")
VIEW_KEYS = ("kind", "recipe", "seed", "split")
COORDINATES = ["x", "y"]
EMBEDDING = pa.list_(pa.float32(), EMBED_DIM)
SHA256 = re.compile("[0-9a-f]{64}")
SOURCE_ERROR = (OSError, ValueError, KeyError, TypeError, pa.ArrowException)


class InputMismatchError(ValueError):
    """Report one portable reason without disclosing slide IDs."""


@dataclass(frozen=True)
class View:
    root: Path
    run_sha256: str
    registration: dict
    summary: dict


def need(condition, reason):
    if not condition:
        raise InputMismatchError(reason)


def read_json(path):
    payload = json.loads(path.read_bytes())
    need(isinstance(payload, dict), "invalid_json_shape")
    return payload


def load_cards(file, expected_sha):
    need(file_digest(file) == expected_sha, "card_inventory_hash_mismatch")
    metadata = read_json(file)
    need(
        (metadata.get("repository"), metadata.get("branch"), metadata.get("commit"))
        == ("RationAI/MammaPrint", BRANCH, COMMIT),
        "card_inventory_revision_mismatch",
    )
    by_path = {card["path"]: card for card in metadata["cards"]}
    expected = {
        view: f"configs/data/embedded/cancer_mask_5/l2_{view.replace('-', '_')}.yaml"
        for view in VIEW_NAMES
    }
    out = {}
    for view, path in expected.items():
        card = by_path[path]
        contents = card["yaml"].encode()
        # Git uses SHA-1 for the object identifier in this source repository.
        token = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()
        need(token == card["git_blob_sha1"] and card["added"], "card_blob_mismatch")
        data = yaml.safe_load(contents)
        metadata = data["augmentation"]
        source = f"{PROJECT_PREFIX}/{AUG_ROOT}/outputs/{view}/production/embeddings"
        need(
            data["uris"]["train_augmented"] == source
            and metadata["kind"] == view
            and metadata["split"] == "train"
            and metadata["seed"] == 42
            and metadata["recipe"] == "he-od-residual-0.90-1.10-cardinal-v1",
            "card_augmentation_scope_mismatch",
        )
        out[view] = {
            "card": path,
            "blob_sha1": token,
            "train": data["uris"]["train"],
            "val": data["uris"]["val"],
            "published_augmented_uri": source,
            "metadata": metadata,
        }
    need(
        len({(v["train"], v["val"]) for v in out.values()}) == 1
        and len({v["metadata"]["manifest_digest"] for v in out.values()}) == 1
        and len({v["metadata"]["encoder_revision"] for v in out.values()}) == 1,
        "views_do_not_share_clean_splits_and_provenance",
    )
    return out


def load_roster(config):
    roster = load_reference_roster(config)
    mapping = Path(config["mapping_path"])
    need(file_digest(mapping) == config["mapping_sha256"], "mapping_hash_mismatch")
    membership = load_membership(mapping, labels=None)
    train = {stem for stem, row in roster.items() if row["split"] == "train"}
    need(
        Counter(row["split"] for row in roster.values()) == config["expected_slides"]
        and all(
            stem in membership
            and (membership[stem].split, membership[stem].record_num)
            == (row["split"], row["record_num"])
            for stem, row in roster.items()
        ),
        "development_roster_mismatch",
    )
    return train


def load_selection(root, train, card, config):
    path = root / "selection-train" / "manifest.json"
    manifest = read_json(path)
    body = {key: value for key, value in manifest.items() if key != "digest"}
    canonical = json.dumps(body, sort_keys=True, allow_nan=False).encode()
    lock = card["metadata"]["manifest_digest"]
    need(
        manifest["digest"] == lock == hashlib.sha256(canonical).hexdigest()
        and (manifest["workflow"], manifest["level"], manifest["split"])
        == ("l2-augmentation-v1", 2, "train")
        and manifest["shards"] == 1
        and manifest["subset"] is False
        and manifest["clean_uri"] == card["train"]
        and SHA256.fullmatch(manifest["mapping_sha256"]),
        "augmentation_selection_provenance_mismatch",
    )
    rows = {row["slide_id"]: row for row in manifest["slides"]}
    need(
        len(rows) == len(manifest["slides"])
        and set(rows) == train
        and all(
            Path(stem).name == stem
            and stem not in ("", ".", "..")
            and row["split"] == "train"
            and row["shard"] == 0
            and row["tile_extent_x"] == row["tile_extent_y"] == 224
            and type(row["tile_count"]) is int
            and row["tile_count"] > 0
            and SHA256.fullmatch(row["selection_digest"])
            for stem, row in rows.items()
        )
        and sum(row["tile_count"] for row in rows.values()) == config["expected_tiles"],
        "augmentation_selection_roster_or_tiles_mismatch",
    )
    return path, rows, manifest["mapping_sha256"]


def view_inventory(root, card, roster):
    relative = PurePosixPath(card["published_augmented_uri"]).relative_to(
        PROJECT_PREFIX
    )
    production = (root / relative.relative_to(AUG_ROOT)).parent
    need(
        production.resolve().is_relative_to(root.resolve()), "view_path_outside_project"
    )
    run_path = production / "run.json"
    run = read_json(run_path)
    published = card["metadata"]
    need(
        run["tile_view"] == {key: published[key] for key in VIEW_KEYS}
        and run["manifest_digest"] == published["manifest_digest"]
        and run["encoder_revision"] == published["encoder_revision"]
        and run["precision"] == "fp32"
        and "pilot_slides" not in run,
        "production_run_metadata_mismatch",
    )
    files = {
        path.stem: path.stat().st_size
        for path in (production / "embeddings").glob("*.parquet")
        if path.is_file()
    }
    receipts = {
        path.stem for path in (production / "complete").glob("*.json") if path.is_file()
    }
    summary = {
        "parquet_slides": len(files),
        "receipts": len(receipts),
        "missing_files": len(roster - files.keys()),
        "extra_files": len(files.keys() - roster),
        "missing_receipts": len(roster - receipts),
        "extra_receipts": len(receipts - roster),
        "known_parquet_bytes": sum(files.values()),
        "largest_parquet_bytes": max(files.values(), default=0),
        "size_inventory_sha256": digest(files),
    }
    return View(
        production,
        file_digest(run_path),
        {
            key: run.get(key)
            for key in (
                "runtime_id",
                "normalization",
                "precision",
                "torch",
                "cuda",
                "cudnn",
                "device",
            )
        },
        summary,
    )


def frozen_coordinates(path, slide):
    with pq.ParquetFile(path) as source:
        need(
            source.metadata.num_rows == slide["tile_count"]
            and source.schema_arrow.equals(TILE_SCHEMA),
            "frozen_coordinate_footer_mismatch",
        )
        table = source.read(columns=TILE_SCHEMA.names, use_threads=False)
    need(
        selection_digest(table) == slide["selection_digest"],
        "frozen_coordinate_digest_mismatch",
    )
    return table.select(COORDINATES)


def check_bag(view, stem, slide, coordinates):
    receipt = read_json(view.root / "complete" / f"{stem}.json")
    need(
        receipt["tiles"] == slide["tile_count"]
        and receipt["selection_digest"] == slide["selection_digest"]
        and isinstance(receipt["sha256"], str)
        and SHA256.fullmatch(receipt["sha256"]),
        "completion_receipt_mismatch",
    )
    path = view.root / "embeddings" / f"{stem}.parquet"
    with pq.ParquetFile(path) as source:
        need(
            source.metadata.num_rows == slide["tile_count"],
            "embedding_footer_row_count_mismatch",
        )
        schema = source.schema_arrow
        need(
            {*COORDINATES, "embedding"} <= set(schema.names)
            and all(pa.types.is_integer(schema.field(key).type) for key in COORDINATES)
            and schema.field("embedding").type == EMBEDDING,
            "embedding_footer_schema_mismatch",
        )
        candidate = source.read(columns=COORDINATES, use_threads=False)
    need(candidate.cast(coordinates.schema).equals(coordinates), "ordered_xy_mismatch")
    return receipt["sha256"]


def attempt(probe):
    try:
        return probe(), None
    except InputMismatchError as exc:
        return None, str(exc)
    except SOURCE_ERROR as exc:
        return None, type(exc).__name__


def checks(selection, slides, views):
    def one(stem):
        slide = slides[stem]
        tile_path = selection.parent / "tiles" / f"{stem}.parquet"
        xy, error = attempt(lambda: frozen_coordinates(tile_path, slide))
        if error is not None:
            return stem, error, {}
        return (
            stem,
            None,
            {
                name: attempt(lambda view=view: check_bag(view, stem, slide, xy))
                for name, view in views.items()
            },
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(one, sorted(slides)))


def audit(config_path):
    started = perf_counter()
    config = read_json(config_path)
    cards = load_cards(
        config_path.parent / config["card_inventory"], config["card_inventory_sha256"]
    )
    train = load_roster(config)
    root = Path(config["input_root"]) / AUG_ROOT
    selection, slides, creation_mapping = load_selection(
        root, train, cards[VIEW_NAMES[0]], config
    )
    scopes, view_errors = {}, {}
    for name, card in cards.items():
        view, error = attempt(lambda card=card: view_inventory(root, card, train))
        if error is None:
            scopes[name] = view
        else:
            view_errors[name] = error
    rows = checks(selection, slides, scopes)
    bad_selection = [
        {"slide_alias": stem, "reason": error} for stem, error, _ in rows if error
    ]
    details = {}
    views = {}
    count_keys = ("missing_files", "extra_files", "missing_receipts", "extra_receipts")
    for name, card in cards.items():
        view = scopes.get(name)
        if view is None:
            views[name] = {
                **card,
                "ready": False,
                "view_metadata_failure": view_errors[name],
            }
            continue
        bad_bags = [
            {"slide_alias": stem, "reason": by_view[name][1]}
            for stem, _, by_view in rows
            if name in by_view and by_view[name][1]
        ]
        ok = {
            stem: by_view[name][0]
            for stem, _, by_view in rows
            if name in by_view and by_view[name][1] is None
        }
        ready = len(ok) == len(train) and not any(
            view.summary[key] for key in count_keys
        )
        details[name] = bad_bags
        views[name] = {
            **card,
            **view.summary,
            "ready": ready,
            "verified_bags": len(ok),
            "failed_bags": len(bad_bags),
            "verified_tile_rows": sum(slides[stem]["tile_count"] for stem in ok),
            "recorded_embedding_sha256_index_sha256": digest(ok),
            "production_run_json_sha256": view.run_sha256,
            "production_runtime": view.registration,
        }
    receipt = {
        "stage": "e84_local_augmentation_card_coverage",
        "status": "ready" if all(v["ready"] for v in views.values()) else "incomplete",
        "card_git_commit": COMMIT,
        "card_inventory_sha256": config["card_inventory_sha256"],
        "mapping_sha256": config["mapping_sha256"],
        "reference_roster_sha256": config["reference_roster"]["sha256"],
        "expected_slides": config["expected_slides"],
        "training_selection_manifest_sha256": file_digest(selection),
        "training_selection_manifest_digest": cards[VIEW_NAMES[0]]["metadata"][
            "manifest_digest"
        ],
        "training_manifest_tile_rows": config["expected_tiles"],
        "selection_creation_mapping_sha256": creation_mapping,
        "selection_mapping_hash_matches_current": creation_mapping
        == config["mapping_sha256"],
        "verified_frozen_coordinate_slides": len(train) - len(bad_selection),
        "views": views,
        "embedding_payload_decoded": False,
        "current_full_embedding_file_hashes_recomputed": False,
        "historical_clean_augmented_encoder_parity_verified": False,
        "matched_clean_train_val_listings": "separate E84 remote inventory receipt",
        "script_sha256": file_digest(Path(__file__)),
        "wall_seconds": perf_counter() - started,
    }
    return receipt, {"frozen_selection": bad_selection, "views": details}


def write_report(output, receipt, failures):
    if output.exists():
        raise FileExistsError("E84 output directory already exists")
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        stage = Path(temp) / "report"
        stage.mkdir(mode=0o700)
        for path, data in (
            (stage / "local-augmentation-coverage.json", receipt),
            (stage / "local-augmentation-failures.private.json", failures),
        ):
            path.write_text(
                json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
            )
            path.chmod(0o600)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    output = Path(read_json(args.config)["output_root"])
    result, error = attempt(lambda: audit(args.config))
    if error is None:
        receipt, failures = result
    else:
        receipt = {
            "stage": "e84_local_augmentation_card_coverage",
            "status": "incomplete",
            "input_failure": error,
        }
        failures = {}
    write_report(output, receipt, failures)
    print(
        json.dumps(
            {
                "stage": receipt["stage"],
                "status": receipt["status"],
                "output": str(output),
            }
        )
    )
    return 0 if receipt["status"] == "ready" else 1


if __name__ == "__main__":
    sys.exit(main())
