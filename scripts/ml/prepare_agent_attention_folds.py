"""Compile private family-held MIL folds from the original E492 training roster."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import stat
import struct
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.ml.record_families import canonical_family


FOLDS = (1, 2, 3, 4, 5)
EXPECTED_ROWS = 1428
EXPECTED_FAMILIES = 1413
# Witnesses from outputs/experiment-overview/evidence/e492-training-source-lock-20261206.json.
E492 = {
    "roster": "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54",
    "mapping": "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286",
    "slide_order": "6555e91d56805c1e6280ec274058a110503302991cb6f18300b7330557ae6309",
    "family_order": "ff6b5fffc097cba92cffb0dcdd284592b5943746686b5d12efc6b308b9d0a11f",
    "fold_array": "8f371569809edb8c9bbccc09296c8c2d77ccc21c10884c2abb12c20e852d7de1",
}


class ContractError(ValueError):
    """An input or split failure that can be printed without case details."""


@dataclass(frozen=True)
class Slide:
    slide_id: str
    family: str
    fold: int
    index: float


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_digest(values: object) -> str:
    return digest(
        json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
    )


def sealed_csv(path: Path, source: str) -> csv.DictReader:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ContractError(f"The E492 {source} must be a regular file.")
    payload = path.read_bytes()
    if digest(payload) != E492[source]:
        raise ContractError(f"The E492 {source} digest differs.")
    return csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))


def training_roster(roster: Path, mapping: Path) -> tuple[list[Slide], set[str]]:
    locked = {}
    for row in sealed_csv(roster, "roster"):
        if row["split"] != "train":
            continue
        slide = row["slide_id"].strip()
        record = row["record_num"].strip()
        fold = int(row["fold"])
        if (
            not slide
            or slide in {".", ".."}
            or Path(slide).name != slide
            or "\0" in slide
            or slide in locked
            or not record
            or fold not in FOLDS
        ):
            raise ContractError("The E492 training roster contains invalid rows.")
        locked[slide] = (record, fold)

    indices = {}
    non_training_stems = set()
    for row in sealed_csv(mapping, "mapping"):
        slide = Path(row["path"]).stem
        if row["split"] != "train":
            # Compare names only, without interpreting a held-out target.
            non_training_stems.add(slide)
            continue
        if slide not in locked:
            continue
        if slide in indices or row["record_num"].strip() != locked[slide][0]:
            raise ContractError(
                "The original training records do not match the roster."
            )
        indices[slide] = float(row["mammaprint_index"])
    if set(indices) != set(locked) or not all(
        math.isfinite(v) for v in indices.values()
    ):
        raise ContractError("The original training targets are incomplete or invalid.")

    slides = [
        Slide(s, canonical_family(locked[s][0]), locked[s][1], indices[s])
        for s in sorted(locked)
    ]
    families = [row.family for row in slides]
    original_folds = [row.fold for row in slides]
    if (
        len(slides) != EXPECTED_ROWS
        or len(set(families)) != EXPECTED_FAMILIES
        or set(original_folds) != set(FOLDS)
        or canonical_digest([row.slide_id for row in slides]) != E492["slide_order"]
        or canonical_digest(families) != E492["family_order"]
        or digest(struct.pack(f"<{len(slides)}q", *original_folds))
        != E492["fold_array"]
    ):
        raise ContractError("The normalized E492 training order or folds differ.")
    return slides, non_training_stems


def staged_bags(
    embeddings: Path, slides: list[Slide], non_training_stems: set[str]
) -> tuple[dict[str, Path], int]:
    if not embeddings.is_dir():
        raise ContractError("The staged training embedding directory is missing.")
    files = {path.stem: path for path in embeddings.resolve().glob("*.parquet")}
    expected = {slide.slide_id for slide in slides}
    if expected - files.keys():
        raise ContractError("The staged train archive is missing E492 roster bags.")
    if files.keys() & non_training_stems:
        raise ContractError(
            "The staged train archive contains a mapped non-training bag."
        )
    selected = {name: files[name] for name in expected}
    for path in selected.values():
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ContractError("A staged roster bag is not a regular file.")
        with pq.ParquetFile(path) as parquet:
            if (
                not parquet.metadata.num_rows
                or "embedding" not in parquet.schema_arrow.names
            ):
                raise ContractError("A staged roster bag is empty or lacks embeddings.")
    return selected, len(files) - len(selected)


def partition(slides: list[Slide], fold: int) -> tuple[dict[str, list[Slide]], int]:
    held = [row for row in slides if row.fold == fold]
    held_families = {row.family for row in held}
    eligible = [row for row in slides if row.family not in held_families]
    inner = FOLDS[fold % len(FOLDS)]
    val_families = {row.family for row in eligible if row.fold == inner}
    fit = [row for row in eligible if row.family not in val_families]
    val = [row for row in eligible if row.family in val_families]
    parts = {"train": fit, "val": val, "held": held}
    family_sets = [{row.family for row in rows} for rows in parts.values()]
    if any(
        len({row.index >= 0 for row in rows}) != 2 for rows in parts.values()
    ) or sum(map(len, family_sets)) != len(set.union(*family_sets)):
        raise ContractError("A fold is missing a target sign or shares a family.")
    return parts, len(slides) - len(held) - len(eligible)


def write_rows(path: Path, fields: tuple[str, ...], rows) -> None:
    path.touch(mode=0o600, exist_ok=False)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def compile_folds(roster: Path, mapping: Path, embeddings: Path, output: Path) -> dict:
    if os.path.lexists(output):
        raise ContractError("Use a new private output path for the fold compiler.")
    slides, non_training_stems = training_roster(roster, mapping)
    bags, extra_bags = staged_bags(embeddings, slides, non_training_stems)
    report = {
        "version": 1,
        "scope": "original_training_only",
        "roster_rows": len(slides),
        "normalized_families": len({row.family for row in slides}),
        "staged_roster_bags": len(bags),
        "staged_non_roster_bags_ignored": extra_bags,
        "e492_digests": E492,
        "folds": [],
    }
    with TemporaryDirectory(prefix=".agent-folds-", dir=output.parent) as temp:
        folder = Path(temp)
        stage = folder / "result"
        stage.mkdir(mode=0o700)
        write_rows(
            stage / "roster.private.csv",
            ("slide_id", "family", "fold", "mammaprint_index"),
            ((row.slide_id, row.family, row.fold, row.index) for row in slides),
        )
        for fold in FOLDS:
            parts, purged = partition(slides, fold)
            fold_dir = stage / f"fold-{fold}"
            fold_dir.mkdir(mode=0o700)
            rows = []
            for name, members in parts.items():
                split_dir = fold_dir / name
                split_dir.mkdir(mode=0o700)
                for row in members:
                    source = bags[row.slide_id]
                    (split_dir / source.name).symlink_to(source)
                    # The loader needs the slide stem, never the original native-slide path.
                    rows.append(
                        (source.name, "test" if name == "held" else name, row.index)
                    )
            write_rows(
                fold_dir / "mapping.csv", ("path", "split", "mammaprint_index"), rows
            )
            report["folds"].append(
                {
                    "fold": fold,
                    "checkpoint_fold": FOLDS[fold % len(FOLDS)],
                    "outer_family_purged_rows": purged,
                    "rows": {name: len(members) for name, members in parts.items()},
                    "families": {
                        name: len({row.family for row in members})
                        for name, members in parts.items()
                    },
                }
            )
        (stage / "contract.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "mapping", "embeddings", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compile_folds(args.roster, args.mapping, args.embeddings, args.output)
    except ContractError as error:
        parser.exit(2, f"{error}\n")
    except (OSError, ValueError, TypeError, KeyError, csv.Error, pa.ArrowException):
        parser.exit(
            2, "Could not read the pinned fold inputs or build the private split.\n"
        )
    print(f"agent_attention_fold_contract={json.dumps(report, sort_keys=True)}")


if __name__ == "__main__":
    main()
