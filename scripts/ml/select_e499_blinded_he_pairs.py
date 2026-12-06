"""Select up to two owner-held E499 strong-negative review pairs, without opening images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import stat
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.ml.record_families import canonical_family


EVIDENCE = (
    Path(__file__).resolve().parents[2]
    / "outputs/mask-error-driven-loop-20261205/e499-l1-encoder-disagreement-strata.json"
)
EVIDENCE_SHA = "e46d9fd041f863d01addec94f4740932553f5a4761fae7409d76270562850772"
SEED = 20261206
STRONG_NEGATIVE = Decimal("-0.30")
INDEX_CALIPER = Decimal("0.10")
H1 = "only_h1_correct"
V2 = "only_virchow2_correct"
ROLES = (H1, V2)
MAX_PAIRS = 2
MAX_OWNER_BYTES = 16_384
FIELDS = (
    "slide_id",
    "record_num",
    "scope",
    "group",
    "method",
    "fold",
    "file_format",
    "recorded_index",
    "h_optimus_1",
    "virchow2",
    "cm5_tiles",
    "pre_view_eligible",
)


@dataclass(frozen=True)
class Case:
    slide: str
    record: str
    family: str
    fold: int
    year: int
    file_format: str
    index: Decimal
    cm5_tiles: int
    role: str
    pre_view_eligible: bool


@dataclass(frozen=True)
class Pair:
    h1: Case
    v2: Case
    index_gap: Decimal
    tile_gap: int
    tie: str

    @property
    def families(self):
        return {self.h1.family, self.v2.family}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def number(text):
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise ValueError("An index or held score is invalid") from None
    if not value.is_finite():
        raise ValueError("An index or held score is nonfinite")
    return value


def parse_cases(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise ValueError("The owner projection does not use the fixed E499 CSV schema")
    cases, seen = [], set()
    for row in reader:
        if None in row or not all(row.values()):
            raise ValueError("The owner projection has a missing or extra field")
        slide, record = row["slide_id"], row["record_num"]
        family = canonical_family(record)
        index, h1, v2 = (
            number(row[k]) for k in ("recorded_index", "h_optimus_1", "virchow2")
        )
        if (
            not slide.isprintable()
            or slide != slide.strip()
            or record != record.strip()
            or slide in seen
            or not re.fullmatch(r"[0-9]{4}/[0-9]+", family)
            or (row["scope"], row["group"], row["method"])
            != ("train_oof", "cm5", "fixed")
            or row["fold"] not in {"1", "2", "3", "4", "5"}
            or row["file_format"] not in {"mrxs", "tiff"}
            or not re.fullmatch(r"[1-9][0-9]{0,3}", row["cm5_tiles"])
            or int(row["cm5_tiles"]) > 3000
            or row["pre_view_eligible"] not in {"true", "false"}
            or index > STRONG_NEGATIVE
            or (h1 < 0) == (v2 < 0)
        ):
            raise ValueError(
                "An owner row violates the fixed opposing strong-negative scope"
            )
        seen.add(slide)
        cases.append(
            Case(
                slide,
                record,
                family,
                int(row["fold"]),
                int(family.split("/", 1)[0]),
                row["file_format"],
                index,
                int(row["cm5_tiles"]),
                H1 if h1 < 0 else V2,
                row["pre_view_eligible"] == "true",
            )
        )
    return cases


def eligible_pairs(cases):
    first = [c for c in cases if c.pre_view_eligible and c.role == H1]
    second = [c for c in cases if c.pre_view_eligible and c.role == V2]
    edges = []
    for h1 in first:
        for v2 in second:
            gap = abs(h1.index - v2.index)
            if (
                h1.family != v2.family
                and h1.file_format == v2.file_format
                and gap <= INDEX_CALIPER
            ):
                tie = sha(encode([SEED, h1.slide, v2.slide]))
                edges.append(Pair(h1, v2, gap, abs(h1.cm5_tiles - v2.cm5_tiles), tie))
    return edges


def matching_rank(pairs):
    return (
        sum(p.h1.fold != p.v2.fold for p in pairs),
        sum(p.h1.year != p.v2.year for p in pairs),
        sum(p.index_gap for p in pairs),
        sum(p.tile_gap for p in pairs),
        tuple(sorted(p.tie for p in pairs)),
        tuple(sorted((p.h1.slide, p.v2.slide) for p in pairs)),
    )


def select_pairs(edges):
    """Exhaust the two-edge combinations before calculating match preference."""
    disjoint = [
        (a, b) for a, b in combinations(edges, 2) if a.families.isdisjoint(b.families)
    ]
    if disjoint:
        return tuple(
            sorted(min(disjoint, key=matching_rank), key=lambda p: matching_rank((p,)))
        )
    return (min(edges, key=lambda p: matching_rank((p,))),) if edges else ()


def reference():
    raw = EVIDENCE.read_bytes()
    if sha(raw) != EVIDENCE_SHA:
        raise ValueError("The verified E499 denominator evidence changed")
    source = json.loads(raw)
    return source["error_strata"]["strong_negative_index"], source["source_sha256"]


def report(cases, strong, prediction_sha, input_sha):
    counts = Counter(c.role for c in cases)
    if counts != {role: strong[role] for role in ROLES}:
        raise ValueError(
            "Supply the complete verified six-plus-seven opposing role projection"
        )
    pre_view = Counter(c.role for c in cases if c.pre_view_eligible)
    edges = eligible_pairs(cases)
    chosen = select_pairs(edges)
    aggregate = {
        "experiment": "E499",
        "status": "matched_review_roster_selected"
        if chosen
        else "no_eligible_disjoint_review_pair",
        "scope": "strong_negative_original_training_oof",
        "E499_aggregate_sha256": EVIDENCE_SHA,
        "reference_strong_negative_slides": strong["slides"],
        "reference_strong_negative_families": strong["families"],
        "opposing_role_rows": dict(counts),
        "pre_view_eligible_rows": {role: pre_view[role] for role in ROLES},
        "eligible_cross_role_edges": len(edges),
        "selected_pairs": len(chosen),
        "selected_distinct_families": len(chosen) * 2,
        "selected_pairs_same_fold": sum(p.h1.fold == p.v2.fold for p in chosen),
        "selected_pairs_same_accession_year": sum(
            p.h1.year == p.v2.year for p in chosen
        ),
        "absolute_index_caliper": str(INDEX_CALIPER),
        "pair_cap": MAX_PAIRS,
        "viewed_fields": 0,
    }

    def owner_case(case):
        return {
            "slide_id": case.slide,
            "record_num": case.record,
            "normalized_family": case.family,
            "fold": case.fold,
            "accession_year": case.year,
            "file_format": case.file_format,
            "recorded_index": str(case.index),
            "cm5_tiles": case.cm5_tiles,
            "pre_view_eligible": case.pre_view_eligible,
        }

    owner = {
        "experiment": "E499",
        "source_projection_sha256": input_sha,
        "reference_E90_predictions_sha256": prediction_sha,
        "aggregate_sha256": sha(encode(aggregate)),
        "selection_seed": SEED,
        "pairs": [
            {
                "pair": i,
                H1: owner_case(p.h1),
                V2: owner_case(p.v2),
                "index_magnitude_gap": str(p.index_gap),
                "cm5_tile_count_gap": p.tile_gap,
            }
            for i, p in enumerate(chosen, start=1)
        ],
    }
    return aggregate, owner


def read_owner(path, expected):
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as stream:
        info = os.fstat(stream.fileno())
        if not (
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_size <= MAX_OWNER_BYTES
        ):
            raise ValueError("Supply one bounded owner-only regular projection file")
        raw = stream.read(MAX_OWNER_BYTES + 1)
    if len(raw) > MAX_OWNER_BYTES or sha(raw) != expected:
        raise ValueError(
            "The owner projection differs from its verified digest or byte cap"
        )
    return raw


def write_owner(path, content):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    with os.fdopen(os.open(path, flags, 0o600), "wb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(encode(content))


def run(owner_path, expected, output):
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Supply a new output directory under an existing parent")
    source, prediction_sha = reference()
    cases = parse_cases(read_owner(owner_path, expected))
    aggregate, owner = report(cases, source, prediction_sha, expected)
    with TemporaryDirectory(prefix=".e499-matching-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write_owner(stage / "aggregate.json", aggregate)
        write_owner(stage / "pairs.private.json", owner)
        if output.exists() or output.is_symlink():
            raise FileExistsError("Output appeared during owner-only staging")
        stage.rename(output)
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner-rows", type=Path, required=True)
    parser.add_argument("--owner-rows-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        aggregate = run(args.owner_rows, args.owner_rows_sha256, args.output)
    except (OSError, ValueError):
        parser.exit(
            1, "E499 selection stopped at a source, scope, custody or output gate.\n"
        )
    print(encode(aggregate).decode(), end="")


if __name__ == "__main__":
    main()
