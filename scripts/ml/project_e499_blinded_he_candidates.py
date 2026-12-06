"""Project a sealed E90 prediction stream to E499 pre-view metadata candidates."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.ml import select_e499_blinded_he_pairs as pairing
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family


PREDICTION_BYTES = 1_718_580
ROSTER_SHA = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
FCOS_SHA = "5c38b300b83646240d56c2de61ddc2d8971624566c65e6961af3fc505f955f5b"
FCOS_SELECTION_DIGEST = (
    "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
)
FCOS_TRAIN_TILES = 4_156_719
ENCODERS = ("h_optimus_1", "virchow2")
PREDICTION_FIELDS = (
    "group",
    "encoder",
    "method",
    "slide_id",
    "scope",
    "record_num",
    "index",
    "score",
)
FORMATS = {".mrxs": "mrxs", ".tiff": "tiff"}
GEOMETRY_CHECKS = (
    "verify the same native source, axis pitches, origin, orientation, full extent and exact registration to L1",
    "verify named, in-bounds original 224-pixel cores with complete and disjoint 448-pixel L1-equivalent contexts",
    "join exact original coordinates to registered tissue or quality masks and verify comparable local tissue support",
    "replay original fold scores and same-coordinate paired E90 tile bags, including each per-slide count and pooled mean",
    "seal native crop and neutral view hashes, then independently blind and randomize the two reader packets",
)


def load_reference():
    data = pairing.EVIDENCE.read_bytes()
    if pairing.sha(data) != pairing.EVIDENCE_SHA:
        raise ValueError("The archived E499 result changed")
    reference = json.loads(data)
    if reference["format_metadata_sha256"] != FCOS_SHA:
        raise ValueError("The archived format metadata source changed")
    return reference


def read_fcos(path, train_ids):
    with path.open("rb") as stream:
        raw = stream.read(3_000_001)
    if len(raw) > 3_000_000 or pairing.sha(raw) != FCOS_SHA:
        raise ValueError("The frozen FCOS selection metadata changed")
    source = json.loads(raw)
    if (source["level"], source["cap"], source["seed"], source["digest"]) != (
        1,
        3000,
        42,
        FCOS_SELECTION_DIGEST,
    ):
        raise ValueError("Unexpected frozen L1 CM5 selection provenance")
    metadata = {}
    for row in source["slides"]:
        if row["split"] != "train" or row["tile_count"] == 0:
            continue
        slide, count = row["slide_id"], row["tile_count"]
        file_format = FORMATS.get(Path(row["path"]).suffix.lower())
        if (
            slide in metadata
            or slide not in train_ids
            or row["level"] != 1
            or row["status"] != "selected"
            or type(count) is not int
            or not 1 <= count <= 3000
            or file_format is None
        ):
            raise ValueError(
                "An original FCOS metadata row does not match the frozen L1 cohort"
            )
        metadata[slide] = (file_format, count)
    if (
        set(metadata) != train_ids
        or sum(n for _, n in metadata.values()) != FCOS_TRAIN_TILES
    ):
        raise ValueError("Frozen FCOS nonempty training coverage differs from E90")
    return metadata


def predictions(raw, roster):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    if tuple(reader.fieldnames or ()) != PREDICTION_FIELDS:
        raise ValueError("The E90 prediction file schema changed")
    collected = {encoder: {} for encoder in ENCODERS}
    for row in reader:
        if (row["scope"], row["group"], row["method"]) != (
            "train_oof",
            "cm5",
            "fixed",
        ) or row["encoder"] not in collected:
            continue
        slide, record = row["slide_id"], row["record_num"]
        found = collected[row["encoder"]]
        if (
            slide in found
            or slide not in roster
            or record != roster[slide]["record_num"]
        ):
            raise ValueError(
                "An E90 training prediction row violates the original roster"
            )
        found[slide] = (
            row["index"],
            pairing.number(row["index"]),
            row["score"],
            pairing.number(row["score"]),
        )
    if any(set(found) != set(roster) for found in collected.values()):
        raise ValueError("The two fixed encoders must cover the exact training roster")
    return collected


def project(raw, roster, metadata, reference):
    if set(metadata) != set(roster):
        raise ValueError("Original fold and metadata row sets disagree")
    paired_scores = predictions(raw, roster)
    all_roles, strong_roles = Counter(), Counter()
    all_families, strong_families = set(), set()
    cases = []
    for slide, label in sorted(roster.items()):
        h1, virchow = (paired_scores[encoder][slide] for encoder in ENCODERS)
        if h1[1] != virchow[1]:
            raise ValueError("E90 fixed arm targets disagree")
        h_ok, v_ok = ((score[3] >= 0) == (h1[1] >= 0) for score in (h1, virchow))
        role = {
            (True, True): "both_correct",
            (False, False): "both_wrong",
            (True, False): pairing.H1,
            (False, True): pairing.V2,
        }[h_ok, v_ok]
        family = canonical_family(label["record_num"])
        all_roles[role] += 1
        all_families.add(family)
        if h1[1] > pairing.STRONG_NEGATIVE:
            continue
        strong_roles[role] += 1
        strong_families.add(family)
        if role not in pairing.ROLES:
            continue
        file_format, fcos_tiles = metadata[slide]
        cases.append(
            {
                "slide_id": slide,
                "record_num": label["record_num"],
                "normalized_family": family,
                "fold": label["fold"],
                "scope": "train_oof",
                "group": "cm5",
                "method": "fixed",
                "file_format": file_format,
                "recorded_index": h1[0],
                "h_optimus_1": h1[2],
                "virchow2": virchow[2],
                "fcos_manifest_tile_count": fcos_tiles,
                "original_E90_bag_count_verified": False,
                "role": role,
                "registration_eligible": None,
                "field_support_eligible": None,
                "pre_view_eligible": None,
            }
        )

    for scope, roles, families in (
        ("all", all_roles, all_families),
        ("strong_negative_index", strong_roles, strong_families),
    ):
        prior = reference["error_strata"][scope]
        if (
            sum(roles.values()) != prior["slides"]
            or len(families) != prior["families"]
            or any(
                roles[name] != prior[name]
                for name in ("both_correct", "both_wrong", *pairing.ROLES)
            )
        ):
            raise ValueError(
                "The joined role denominators differ from the verified E499 table"
            )
    return cases


def feasibility(cases):
    first = [row for row in cases if row["role"] == pairing.H1]
    second = [row for row in cases if row["role"] == pairing.V2]
    compatible = []
    for h1 in first:
        for v2 in second:
            if (
                h1["file_format"] == v2["file_format"]
                and h1["normalized_family"] != v2["normalized_family"]
                and abs(
                    pairing.number(h1["recorded_index"])
                    - pairing.number(v2["recorded_index"])
                )
                <= pairing.INDEX_CALIPER
            ):
                compatible.append((h1, v2))
    family_sets = [
        frozenset(c["normalized_family"] for c in edge) for edge in compatible
    ]
    disjoint = [a | b for a, b in combinations(family_sets, 2) if a.isdisjoint(b)]
    return {
        "number_of_same_format_caliper_edges": len(compatible),
        "number_of_family_disjoint_two_pair_matchings": len(disjoint),
        "number_of_distinct_four_family_sets": len(set(disjoint)),
        "maximum_metadata_pair_count_capped_at_two": 2
        if disjoint
        else int(bool(compatible)),
        "metadata_edge_support_by_role": {
            role: len(
                {
                    c["slide_id"]
                    for edge in compatible
                    for c in edge
                    if c["role"] == role
                }
            )
            for role in pairing.ROLES
        },
    }


def run(raw, fcos_path, roster_path, output):
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Supply a new output directory under an existing parent")
    reference = load_reference()
    if len(raw) != PREDICTION_BYTES or pairing.sha(raw) != reference["source_sha256"]:
        raise ValueError("Expected the exact previously verified E90 prediction stream")
    full_roster = load_reference_roster(
        {"reference_roster": {"path": str(roster_path), "sha256": ROSTER_SHA}}
    )
    roster = {
        slide: row for slide, row in full_roster.items() if row["split"] == "train"
    }
    fcos = read_fcos(fcos_path, set(roster))
    cases = project(raw, roster, fcos, reference)
    report = {
        "experiment": "E499",
        "status": "metadata_feasibility_only",
        "scope": "strong_negative_fixed_original_training_oof",
        "verified_training_slides": len(roster),
        "verified_strong_negative_reference_slides": reference["error_strata"][
            "strong_negative_index"
        ]["slides"],
        "opposing_role_candidates": dict(Counter(c["role"] for c in cases)),
        "absolute_index_caliper": str(pairing.INDEX_CALIPER),
        **feasibility(cases),
        "registration_and_field_support_unknown_rows": len(cases),
        "registration_or_field_support_eligible_pairs_established": 0,
        "remaining_before_viewing": GEOMETRY_CHECKS,
        "pairs_selected_for_viewing": 0,
        "fields_viewed": 0,
    }
    owner = {
        "experiment": "E499",
        "status": "owner_candidates_registration_and_support_unresolved",
        "predictions_source_sha256": reference["source_sha256"],
        "fcos_source_sha256": FCOS_SHA,
        "roster_source_sha256": ROSTER_SHA,
        "aggregate_sha256": pairing.sha(pairing.encode(report)),
        "candidates": cases,
    }
    with TemporaryDirectory(prefix=".e499-pre-view-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        pairing.write_owner(stage / "aggregate.json", report)
        pairing.write_owner(stage / "candidates.private.json", owner)
        if output.exists() or output.is_symlink():
            raise FileExistsError("Output appeared during owner-only staging")
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fcos-selection", required=True, type=Path)
    parser.add_argument("--roster", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = run(
            sys.stdin.buffer.read(PREDICTION_BYTES + 1),
            args.fcos_selection,
            args.roster,
            args.output,
        )
    except (OSError, ValueError, KeyError, TypeError, csv.Error):
        parser.exit(
            1, "E499 source projection stopped at a scope, provenance or output gate.\n"
        )
    print(pairing.encode(report).decode(), end="")


if __name__ == "__main__":
    main()
