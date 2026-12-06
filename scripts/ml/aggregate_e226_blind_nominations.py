"""Count candidates from 24 independent blinded E33 field reviews."""

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
import re


CLASSES = (
    "compact_solid_group",
    "benign_gland_rim",
    "uncertain_or_in_situ_lumen",
    "small_dark_nuclei",
    "real_tissue_edge",
)
STATES = {"present", "absent", "unresolved", "unavailable"}
CONFIDENCE = {"high", "moderate", "low", "unresolved"}
NOMINATION_CONFIDENCE = {"high", "moderate"}
FIELD_COUNT = 24
MIN_FIELDS = 6
MIN_FAMILIES = 3
RADIUS_UM = Decimal(20)
GEOMETRY_TOLERANCE = Decimal("1e-10")
ALIAS_RE = re.compile(r"F[0-9a-f]{12}", re.IGNORECASE | re.ASCII)
DIGEST_RE = re.compile(r"[0-9a-f]{64}")
REVIEWER_RE = re.compile(r"[a-zA-Z0-9_./-]{2,100}", re.ASCII)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expect_keys(data, keys, context):
    require(isinstance(data, dict) and set(data) == set(keys), f"Invalid {context} keys")


def object_without_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, "Duplicate JSON key")
        obj[key] = value
    return obj


def parse_digest(value, context):
    require(isinstance(value, str) and DIGEST_RE.fullmatch(value), f"Invalid {context} SHA-256")
    return value


def sealed_json(path, expected_digest):
    require(path.is_file() and not path.is_symlink(), "Sealed file missing or symlinked")
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == parse_digest(expected_digest, "input"), "Sealed digest mismatch")
    return json.loads(payload, parse_float=Decimal, object_pairs_hook=object_without_duplicate_keys)


def relative_path(value):
    require(isinstance(value, str) and value, "Invalid relative file name")
    path = Path(value)
    require(
        path.as_posix() == value and not path.is_absolute()
        and all(part not in {".", ".."} for part in path.parts)
        and not any(mark in value for mark in ("\\", "\x00", ":")),
        "Malformed neutral relative file name",
    )
    return path


def decimal_number(value):
    require(isinstance(value, (int, Decimal)) and not isinstance(value, bool), "Expected a JSON number")
    number = Decimal(value)
    require(number.is_finite(), "Nonfinite geometry number")
    return number


def normalized_rectangle(rectangle):
    require(isinstance(rectangle, list) and len(rectangle) == 4, "Invalid rectangle length")
    x0, y0, x1, y1 = map(decimal_number, rectangle)
    require(0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, "Invalid normalized rectangle bounds")
    return x0, y0, x1, y1


def alias_key(value):
    require(isinstance(value, str) and ALIAS_RE.fullmatch(value), "Invalid anonymous field alias")
    return value


def validate_anchor(row):
    width, height = row["width_px"], row["height_px"]
    require(type(width) is int and type(height) is int and width > 0 and height > 0, "Invalid native view size")
    pitch = row["pixel_pitch_um_xy"]
    require(isinstance(pitch, list) and len(pitch) == 2, "Invalid native pitch")
    dx, dy = map(decimal_number, pitch)
    require(dx > 0 and dy > 0, "Native pitches must be positive")
    x0, y0, x1, y1 = normalized_rectangle(row["scored_xyxy_normalized"])
    anchor = normalized_rectangle(row["anchor_xyxy_normalized"])
    inset_x, inset_y = RADIUS_UM / (width * dx), RADIUS_UM / (height * dy)
    expected = x0 + inset_x, y0 + inset_y, x1 - inset_x, y1 - inset_y
    require(x0 < expected[0] < expected[2] < x1 and y0 < expected[1] < expected[3] < y1, "Empty eroded support")
    require(
        all(abs(value - target) <= GEOMETRY_TOLERANCE for value, target in zip(anchor, expected, strict=True)),
        "Anchor does not equal the original scored rectangle inset by 20 micrometres",
    )
    return anchor


def load_roster(path, digest):
    data = sealed_json(path, digest)
    expect_keys(data, ("schema_version", "coordinate_frame", "field_count", "verified_distinct_family_count", "fields"), "roster")
    require(data["schema_version"] == 1, "Unsupported roster schema")
    require(isinstance(data["coordinate_frame"], str) and data["coordinate_frame"].strip(), "Missing coordinate frame")
    require(data["field_count"] == data["verified_distinct_family_count"] == FIELD_COUNT, "Incorrect field or family proof count")
    require(isinstance(data["fields"], list) and len(data["fields"]) == FIELD_COUNT, "Incomplete anonymous roster")
    roster = {}
    geometry_files = set()
    for field in data["fields"]:
        expect_keys(
            field,
            ("alias", "directory", "view_file", "geometry_file", "width_px", "height_px", "pixel_pitch_um_xy",
             "scored_xyxy_normalized", "anchor_xyxy_normalized", "proof_sha256"),
            "anonymous field",
        )
        alias = alias_key(field["alias"])
        require(alias not in roster, "Repeated field alias in roster")
        directory = relative_path(field["directory"])
        relative_path(field["view_file"])  # Validate the name without opening H&E.
        proof_path = directory / relative_path(field["geometry_file"])
        require(proof_path not in geometry_files, "Repeated geometry proof path")
        geometry_files.add(proof_path)
        sealed_json(path.parent / proof_path, field["proof_sha256"])
        roster[alias] = validate_anchor(field)
    return roster


def load_receipts(path, digest, roster_digest, expected_aliases):
    data = sealed_json(path, digest)
    expect_keys(data, ("schema_version", "roster_sha256", "receipts"), "receipt lock")
    require(data["schema_version"] == 1 and data["roster_sha256"] == roster_digest, "Receipt lock does not bind this roster")
    require(isinstance(data["receipts"], list) and len(data["receipts"]) == len(expected_aliases), "Incomplete receipt lock")
    receipts = {}
    reviewers = set()
    for receipt in data["receipts"]:
        expect_keys(receipt, ("alias", "reader_slot", "sha256"), "receipt")
        alias = alias_key(receipt["alias"])
        reviewer = receipt["reader_slot"]
        require(isinstance(reviewer, str) and REVIEWER_RE.fullmatch(reviewer), "Invalid anonymous reader assignment")
        require(reviewer not in reviewers and alias not in receipts, "Repeated reader assignment or alias")
        receipts[alias] = parse_digest(receipt["sha256"], "review")
        reviewers.add(reviewer)
    require(set(receipts) == set(expected_aliases), "Unexpected aliases in receipt lock")
    return receipts


def validate_class(data):
    expect_keys(data, ("state", "confidence", "observation", "alternatives", "boxes"), "class review")
    state, confidence = data["state"], data["confidence"]
    require(isinstance(state, str) and state in STATES, "Unrecognized class state")
    require(isinstance(confidence, str) and confidence in CONFIDENCE, "Unrecognized confidence")
    require(isinstance(data["observation"], str) and data["observation"].strip(), "Missing reviewed feature")
    require(isinstance(data["alternatives"], str), "Unresolved alternatives must be text")
    require(isinstance(data["boxes"], list), "Boxes must be a list")
    boxes = tuple(map(normalized_rectangle, data["boxes"]))
    require(len(boxes) == len(set(boxes)), "Repeated class rectangle")
    if state == "present":
        require(bool(boxes) and confidence != "unresolved", "Presence requires geometry and a confidence grade")
    if state in {"absent", "unavailable"}:
        require(not boxes, "Absent and unavailable states require an empty box list")
    if state == "unavailable":
        require(confidence == "unresolved", "Unavailable support cannot have a positive confidence grade")
    return state, confidence, boxes


def load_review(directory, alias, digest):
    data = sealed_json(directory / f"{alias}.json", digest)
    expect_keys(data, ("schema_version", "alias", "classes"), "review")
    require(data["schema_version"] == 1 and data["alias"] == alias, "Review alias or schema does not match receipt")
    expect_keys(data["classes"], CLASSES, "reviewed class set")
    return {name: validate_class(data["classes"][name]) for name in CLASSES}


def contained(box, anchor):
    x0, y0, x1, y1 = box
    a0, b0, a1, b1 = anchor
    return a0 <= x0 and b0 <= y0 and x1 <= a1 and y1 <= b1


def aggregate(roster, reviews):
    result = {}
    for name in CLASSES:
        states = Counter()
        present_confidence = Counter()
        sufficient_confidence = 0
        sufficient_support = 0
        candidates = 0
        for alias, anchor in roster.items():
            state, confidence, boxes = reviews[alias][name]
            states[state] += 1
            if state == "present":
                high_enough = confidence in NOMINATION_CONFIDENCE
                in_support = any(contained(box, anchor) for box in boxes)
                present_confidence[confidence] += 1
                sufficient_confidence += int(high_enough)
                sufficient_support += int(in_support)
                candidates += int(high_enough and in_support)
        deficit_fields = max(0, MIN_FIELDS - candidates)
        deficit_families = max(0, MIN_FAMILIES - candidates)
        result[name] = {
            "field_state_counts": {state: states[state] for state in sorted(STATES)},
            "present_confidence_counts": {level: present_confidence[level] for level in sorted(CONFIDENCE)},
            "present_with_moderate_or_high_confidence": sufficient_confidence,
            "present_with_a_whole_box_inside_anchor_support": sufficient_support,
            "present_but_no_whole_box_inside_anchor_support": states["present"] - sufficient_support,
            "candidate_fields": candidates,
            "candidate_distinct_accession_families": candidates,
            "candidate_field_deficit_vs_six": deficit_fields,
            "candidate_family_deficit_vs_three": deficit_families,
            "candidate_shortlist_meets_both_minima": deficit_fields == 0 and deficit_families == 0,
            "certified_specialist_reference_fields_by_this_audit": 0,
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", required=True, type=Path)
    parser.add_argument("--roster-sha256", required=True)
    parser.add_argument("--reviews-dir", required=True, type=Path)
    parser.add_argument("--receipts", required=True, type=Path)
    parser.add_argument("--receipts-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        roster = load_roster(args.roster, args.roster_sha256)
        receipts = load_receipts(args.receipts, args.receipts_sha256, args.roster_sha256, roster)
        all_json_files = {file.name for file in args.reviews_dir.glob("*.json")}
        require(all_json_files == {f"{alias}.json" for alias in receipts}, "Missing or unexpected review file")
        reviews = {alias: load_review(args.reviews_dir, alias, checksum) for alias, checksum in receipts.items()}
        result = {
            "experiment": "E226",
            "source": "24 sealed, independent blinded AI field nominations in the E33 reserve",
            "nomination_fields": len(roster),
            "verified_distinct_accession_families": len(roster),
            "anchor_inset_um_each_axis": int(RADIUS_UM),
            "target_candidate_fields_per_class": MIN_FIELDS,
            "target_distinct_families_per_class": MIN_FAMILIES,
            "candidate_classes": aggregate(roster, reviews),
            "specialist_reference_status": "AI nominations only. E218 morphology gate remains unevaluated.",
        }
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    except (ValueError, KeyError, TypeError, OSError, InvalidOperation, ArithmeticError) as error:
        parser.exit(2, f"E226 aggregation rejected: {error}\n")


if __name__ == "__main__":
    main()
