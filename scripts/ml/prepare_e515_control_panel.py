"""Seal the E515 registration panel using only original training metadata."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.ml import assemble_e492_train_inputs as binding
from scripts.ml.e147_cluster_feature_contract import canonical_sha, sealed
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family


PANEL_RULE = "E515-native-controls-v1"
FCOS_SELECTION_DIGEST = (
    "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
)


def original_training_rows(roster_path, fcos_path, lock):
    roster = load_reference_roster(
        {
            "reference_roster": {
                "path": str(roster_path),
                "sha256": lock["original_roster_sha256"],
            }
        }
    )
    train = {slide: row for slide, row in roster.items() if row["split"] == "train"}
    metadata = json.loads(
        sealed(fcos_path, lock["detector_selection_manifest_sha256"]).read_bytes()
    )
    if (metadata["level"], metadata["cap"], metadata["seed"], metadata["digest"]) != (
        1,
        3000,
        42,
        FCOS_SELECTION_DIGEST,
    ):
        raise ValueError("Unexpected frozen FCOS selection provenance")
    sources = {}
    for row in metadata["slides"]:
        if row["split"] != "train" or row["tile_count"] == 0:
            continue
        slide, count = row["slide_id"], row["tile_count"]
        path = Path(row["path"])
        suffix = path.suffix.casefold()
        if (
            slide not in train
            or slide in sources
            or path.stem != slide
            or path.parent != binding.FORMAT_ROOTS.get(suffix)
            or row["level"] != 1
            or row["status"] != "selected"
            or type(count) is not int
            or not 1 <= count <= 3000
        ):
            raise ValueError("Original FCOS training metadata disagrees with E492")
        sources[slide] = path
    ids = sorted(train)
    if set(sources) != set(ids) or len(ids) != lock["training_rows"]:
        raise ValueError("Expected complete original E492 training path coverage")
    records = [train[slide]["record_num"] for slide in ids]
    families = [canonical_family(record) for record in records]
    formats = [sources[slide].suffix.casefold()[1:] for slide in ids]
    if (
        canonical_sha(ids) != lock["canonical_training_order_sha256"]
        or canonical_sha(records) != lock["canonical_raw_records_sha256"]
        or canonical_sha(families) != lock["canonical_family_order_sha256"]
        or len(set(families)) != lock["normalized_family_count"]
        or binding.array_digest(np.array(formats, dtype="<U4"))
        != lock["format_array_sha256"]
        or binding.array_digest(
            np.array([train[slide]["fold"] for slide in ids], dtype="<i8")
        )
        != lock["canonical_folds_sha256"]
        or binding.array_digest(
            np.array(
                [int(family.partition("/")[0]) for family in families], dtype="<i8"
            )
        )
        != lock["accession_year_array_sha256"]
    ):
        raise ValueError(
            "Training metadata does not reproduce the locked E492 witnesses"
        )
    return [
        {
            "training_ordinal": i,
            "id": slide,
            "family": families[i],
            "format": formats[i],
            "wsi_source": str(sources[slide]),
        }
        for i, slide in enumerate(ids)
    ]


def choose_panel(rows):
    ranked = sorted(
        rows,
        key=lambda row: (
            binding.digest_bytes(f"{PANEL_RULE}\0{row['id']}".encode()),
            row["training_ordinal"],
        ),
    )
    selected, families = [], set()
    for file_format in ("mrxs", "tiff"):
        start = len(selected)
        for row in ranked:
            if row["format"] != file_format or row["family"] in families:
                continue
            selected.append(row)
            families.add(row["family"])
            if len(selected) == start + 3:
                break
        if len(selected) != start + 3:
            raise ValueError(
                "Expected three distinct training families per source format"
            )
    return selected


def panel_document(rows, lock):
    return {
        "experiment": "E515",
        "scope": "original_training_without_outcomes",
        "rule": PANEL_RULE,
        "source_lock_sha256": binding.LOCK_SHA,
        "roster_sha256": lock["original_roster_sha256"],
        "fcos_selection_sha256": lock["detector_selection_manifest_sha256"],
        "controls": choose_panel(rows),
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("e492-source-lock", "e492-roster", "fcos-selection", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    try:
        lock = binding.load_lock(args.e492_source_lock)
        rows = original_training_rows(args.e492_roster, args.fcos_selection, lock)
        panel = panel_document(rows, lock)
        parent = args.output.parent.stat()
        if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
            raise ValueError(
                "The registration panel requires an owner-only output directory"
            )
        encoded = (
            json.dumps(panel, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        ).encode()
        with args.output.open("xb") as stream:
            stream.write(encoded)
    except (ValueError, KeyError, TypeError, OSError):
        parser.exit(
            2, "E515 control panel failed its protected source or output checks\n"
        )
    print(
        json.dumps(
            {
                "controls": len(panel["controls"]),
                "panel_sha256": binding.digest_bytes(encoded),
            }
        )
    )


if __name__ == "__main__":
    main()
