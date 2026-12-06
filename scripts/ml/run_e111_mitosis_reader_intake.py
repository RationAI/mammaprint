"""Seal two E110 reader returns, prepare blind adjudication, and score reviewed pairs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import SystemRandom
from shutil import copyfile
from tempfile import TemporaryDirectory

from shapely import box, union_all
from shapely.geometry import Point as GeoPoint
from shapely.geometry import Polygon, mapping, shape

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.audit_e107_mitosis_points import Point, match_one_to_one


KEY_SHA = "674a4c21aebc4694a60c91e3989b5fbca7fc702bf0791849944c178a0a093175"
PLAN_SHA = "847476f12c04e86f508bbced73e49c24ad584ff479d28567ebdcc17a3f2dfd22"
FRAME = "native_pixel_edges_first_center_0.5"
SIDE = 1344
PACKETS = ("reader-a", "reader-b")
KINDS = ("definite_mitosis", "possible_mitosis", "mimic")
REVIEW_STATUS = ("complete", "partial", "ungradable")
DECISIONS = ("definite_mitosis", "not_mitosis", "uncertain")
FIELDS = (
    "field_id",
    "image_file",
    "width_px",
    "height_px",
    "mpp_x",
    "mpp_y",
    "nominal_full_area_mm2",
)
MARKS = ("field_id", "x_native_px", "y_native_px", "category", "mimic_type", "notes")
STATUS = ("field_id", "review_status", "viable_appearing_tissue_pct", "qc_notes")
REGIONS = ("field_id", "region_kind", "polygon_xy_json", "reason")
READER_FILES = (
    "fields.csv",
    "marks.csv",
    "review_status.csv",
    "ungradable_regions.csv",
)
ADJUDICATOR_FILES = ("decisions.csv", "field_review.csv")
DISPOSITION = ("adjudication_id", "decision", "x_native_px", "y_native_px", "notes")
FIELD_REVIEW = ("field_id", "review_status", "qc_notes")
EVENTS = (
    "field_id",
    "adjudication_id",
    "a_x_px",
    "a_y_px",
    "a_category",
    "a_mimic_type",
    "b_x_px",
    "b_y_px",
    "b_category",
    "b_mimic_type",
    "pair_distance_um",
    "automatic_disposition",
    "review_required",
)
SHA = re.compile(r"[0-9a-f]{64}")
FULL = box(0, 0, SIDE, SIDE)


def private_directory(path):
    if not path.is_dir() or path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError(
            "An owner-only directory is required for private returns and routing"
        )


def checked_json(path, expected):
    if (
        not isinstance(expected, str)
        or not SHA.fullmatch(expected)
        or file_digest(path) != expected
    ):
        raise ValueError("A sealed input did not match its SHA-256")
    return json.loads(path.read_bytes())


def csv_rows(path, columns):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(columns):
            raise ValueError(f"Unexpected template headers in {path.name}")
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed row {line} in {path.name}")
            yield line, {key: value.strip() for key, value in row.items()}


def write_rows(path, header, rows):
    with path.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def exact_rows(path, columns, key, required):
    rows = {}
    for _, row in csv_rows(path, columns):
        name = row[key]
        if name in rows:
            raise ValueError(f"Duplicate returned identifier in {path.name}")
        rows[name] = row
    if set(rows) != set(required):
        raise ValueError(f"Missing or wrong packet identifiers in {path.name}")
    return rows


def finite(raw):
    if isinstance(raw, bool) or not math.isfinite(value := float(raw)):
        raise ValueError("Expected finite numeric geometry")
    return value


def position(x, y):
    xy = finite(x), finite(y)
    if any(v < 0 or v >= SIDE for v in xy):
        raise ValueError("Point is outside the native half-open pixel-edge square")
    return xy


def exclusion_polygon(value):
    raw = json.loads(value)
    if (
        not isinstance(raw, list)
        or len(raw) < 3
        or any(not isinstance(p, list) or len(p) != 2 for p in raw)
    ):
        raise ValueError(
            "An exclusion polygon needs at least three native edge vertices"
        )
    vertices = [(finite(p[0]), finite(p[1])) for p in raw]
    poly = Polygon(vertices)
    if not poly.is_valid or poly.area <= 0 or not FULL.covers(poly):
        raise ValueError(
            "An exclusion polygon is invalid, degenerate, or beyond the native square"
        )
    return poly


def read_marks(folder, aliases):
    by_field = {name: [] for name in aliases}
    seen = set()
    for line, r in csv_rows(folder / "marks.csv", MARKS):
        alias, category = r["field_id"], r["category"]
        x, y = position(r["x_native_px"], r["y_native_px"])
        if alias not in by_field or category not in KINDS or (alias, x, y) in seen:
            raise ValueError("A mark has a wrong alias, class or duplicate center")
        seen.add((alias, x, y))
        by_field[alias].append(
            {
                "x": x,
                "y": y,
                "category": category,
                "mimic_type": r["mimic_type"],
                "notes": r["notes"],
                "sheet_line": line,
            }
        )
    for marks in by_field.values():
        marks.sort(key=lambda r: (r["x"], r["y"], r["sheet_line"]))
    return by_field


def read_reader(folder, aliases):
    statuses = exact_rows(folder / "review_status.csv", STATUS, "field_id", aliases)
    marks = read_marks(folder, aliases)
    exclusions = {name: [] for name in aliases}
    for _, r in csv_rows(folder / "ungradable_regions.csv", REGIONS):
        if (
            r["field_id"] not in exclusions
            or r["region_kind"] != "polygon"
            or not r["reason"]
        ):
            raise ValueError(
                "An exclusion requires its exact packet alias, polygon kind and a reason"
            )
        exclusions[r["field_id"]].append(
            (exclusion_polygon(r["polygon_xy_json"]), r["reason"])
        )
    ready = {}
    for alias, r in statuses.items():
        review, v = r["review_status"], r["viable_appearing_tissue_pct"]
        if review not in REVIEW_STATUS:
            raise ValueError(
                "All twelve reader fields require explicit complete, partial or ungradable status"
            )
        viability = finite(v) if v else None
        if viability is not None and not 0 <= viability <= 100:
            raise ValueError(
                "Viable-appearing tissue percentage must be between zero and 100"
            )
        polygons = exclusions[alias]
        mask = FULL if review == "ungradable" else union_all([g for g, _ in polygons])
        if (review == "partial" and not polygons) or (
            review != "ungradable" and mask.area >= FULL.area
        ):
            raise ValueError(
                "Partial review needs explicit excluded geometry and positive remaining support"
            )
        ready[alias] = {
            "status": review,
            "viable_appearing_tissue_pct": viability,
            "qc_notes": r["qc_notes"],
            "excluded_parts": [
                {"polygon": mapping(g), "reason": why} for g, why in polygons
            ],
            "exclude": mask,
            "marks": marks[alias],
        }
    return ready


def receipt_file(folder, payload):
    file = folder / "seal.json"
    with file.open("x") as handle:
        json.dump(payload, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    print(file_digest(file))


def seal_reader(args):
    private_directory(args.return_dir)
    if not args.attest_independent or not args.reader_code.strip():
        raise ValueError(
            "A nonempty reader code and explicit independent review attestation are required"
        )
    prefix = args.packet_id[-1].upper()
    aliases = [f"{prefix}{index:02d}" for index in range(1, 13)]
    exact_rows(args.return_dir / "fields.csv", FIELDS, "field_id", aliases)
    read_reader(args.return_dir, aliases)
    receipt_file(
        args.return_dir,
        {
            "experiment": "E111",
            "schema_version": 1,
            "kind": "reader_return",
            "packet_id": args.packet_id,
            "reader_code": args.reader_code.strip(),
            "coordinate_frame": FRAME,
            "independent_review_attested": True,
            "files_sha256": {
                name: file_digest(args.return_dir / name) for name in READER_FILES
            },
        },
    )


def original_router(path, expected):
    if expected != KEY_SHA or path.stat().st_mode & 0o077:
        raise ValueError("An owner-only, exact E110 router is required")
    key = checked_json(path, expected)
    if key["input_request_plan_sha256"] != PLAN_SHA or set(key["packets"]) != set(
        PACKETS
    ):
        raise ValueError("Unrecognized frozen E110 routing scope")
    rows = key["protected_source_map"]
    if sorted(r["native_source_ordinal"] for r in rows) != list(range(1, 13)):
        raise ValueError(
            "The E110 router does not enumerate the original twelve native sources"
        )
    return key, {row["native_source_ordinal"]: row for row in rows}


def checked_return(path, checksum, kind, expected_files):
    private_directory(path.parent)
    seal = checked_json(path, checksum)
    if (
        seal["experiment"] != "E111"
        or seal["schema_version"] != 1
        or seal["kind"] != kind
        or seal["coordinate_frame"] != FRAME
        or set(seal["files_sha256"]) != set(expected_files)
    ):
        raise ValueError("Sealed return is for a different workflow or template")
    for name in expected_files:
        if file_digest(path.parent / name) != seal["files_sha256"][name]:
            raise ValueError("A returned template changed after the seal")
    return seal


def load_packet(packet, receipt, checksum, key, source):
    return_id = checked_return(receipt, checksum, "reader_return", READER_FILES)
    if (
        return_id["packet_id"] != packet
        or return_id["independent_review_attested"] is not True
        or not return_id["reader_code"].strip()
    ):
        raise ValueError(
            "A separately attested return from the expected reader packet is required"
        )
    original = key["packets"][packet]
    if (
        return_id["files_sha256"]["fields.csv"]
        != original["files_sha256"]["fields.csv"]
    ):
        raise ValueError(
            "The returned immutable field roster is for a different packet"
        )
    aliases = {r["field_id"]: r["native_source_ordinal"] for r in original["roster"]}
    if sorted(aliases) != [
        f"{packet[-1].upper()}{index:02d}" for index in range(1, 13)
    ] or set(aliases.values()) != set(source):
        raise ValueError("The E110 packet routes do not span every original field once")
    data = read_reader(receipt.parent, aliases)
    fields = exact_rows(receipt.parent / "fields.csv", FIELDS, "field_id", aliases)
    for alias, row in fields.items():
        if (
            (int(row["width_px"]), int(row["height_px"])) != (SIDE, SIDE)
            or [finite(row["mpp_x"]), finite(row["mpp_y"])]
            != [round(value, 7) for value in source[aliases[alias]]["native_mpp_xy"]]
            or row["image_file"] != f"images/{alias}.png"
        ):
            raise ValueError("Reader fields changed their native coordinate geometry")
    return return_id["reader_code"].strip(), {
        ordinal: (alias, data[alias]) for alias, ordinal in aliases.items()
    }


def concordant_center(a, b, excluded):
    center = [(x + y) / 2 for x, y in zip(a, b, strict=True)]
    return list(a) if excluded.covers(GeoPoint(*center)) else center


def tracks(field_alias, marks_a, marks_b, mpp, excluded):
    def numeric(marks):
        return [Point(m["x"], m["y"], m["sheet_line"], m["category"]) for m in marks]

    pairs = match_one_to_one(numeric(marks_a), numeric(marks_b), mpp)
    matched_a, matched_b = {a for a, _, _ in pairs}, {b for _, b, _ in pairs}
    groups = [(marks_a[a], marks_b[b], d) for a, b, d in pairs]
    groups.extend((m, None, None) for i, m in enumerate(marks_a) if i not in matched_a)
    groups.extend((None, m, None) for i, m in enumerate(marks_b) if i not in matched_b)
    result = []
    for number, (a, b, distance) in enumerate(groups, 1):
        eligible = a is not None and b is not None
        agreed = eligible and a["category"] == b["category"]
        automatic = None
        if agreed and a["category"] in ("definite_mitosis", "mimic"):
            automatic = (
                "definite_mitosis"
                if a["category"] == "definite_mitosis"
                else "not_mitosis"
            )
        center = None
        if automatic == "definite_mitosis":
            center = concordant_center((a["x"], a["y"]), (b["x"], b["y"]), excluded)
        result.append(
            {
                "adjudication_id": f"{field_alias}-P{number:03d}",
                "reader_a": a,
                "reader_b": b,
                "distance_um": distance,
                "default_decision": automatic,
                "default_center": center,
                "adjudication_required": automatic is None,
            }
        )
    return result


def field_intake(alias, ordinal, mpp, pair_a, pair_b):
    reader_a, reader_b = pair_a[1], pair_b[1]
    excluded = union_all([reader_a["exclude"], reader_b["exclude"]])
    conversion = math.prod(mpp) / 1e6
    effective_area = (FULL.area - excluded.area) * conversion
    private = {}
    eligible = []
    for label, (original_alias, reader) in zip(
        ("reader_a", "reader_b"), (pair_a, pair_b), strict=True
    ):
        points = []
        kept = []
        for mark in reader["marks"]:
            pt = GeoPoint(mark["x"], mark["y"])
            status = "shared_support"
            if reader["exclude"].covers(pt):
                status = "outside_own_support"
            elif excluded.covers(pt):
                status = "outside_other_reader_support"
            points.append(mark | {"support": status})
            if status == "shared_support":
                kept.append(mark)
        eligible.append(kept)
        private[label] = {
            k: v for k, v in reader.items() if k not in {"exclude", "marks"}
        }
        private[label] |= {
            "original_alias": original_alias,
            "physically_gradable_mm2": (FULL.area - reader["exclude"].area)
            * conversion,
            "counts_as_recorded": dict(Counter(m["category"] for m in points)),
            "counts_in_shared_area": dict(Counter(m["category"] for m in kept)),
            "marks": points,
        }
    return {
        "field_id": alias,
        "source_ordinal": ordinal,
        "mpp_xy": mpp,
        "shared_qualified_area_mm2": effective_area,
        "nominal_area_mm2": FULL.area * conversion,
        "full_joint_support": excluded.is_empty,
        "excluded_union": mapping(excluded),
        "reader_returns": private,
        "events": tracks(alias, *eligible, mpp, excluded),
    }


def blind_export(folder, fields, original_root, key):
    folder.mkdir(mode=0o700)
    images = folder / "images"
    images.mkdir(mode=0o700)
    original = key["packets"]["reader-a"]["files_sha256"]
    packet = original_root / "reader-a"
    viewer = packet / "index.html"
    if file_digest(viewer) != original["index.html"]:
        raise ValueError("Original offline viewer changed")
    html = viewer.read_text()
    for number in range(1, 13):
        html = html.replace(f"A{number:02d}", f"J{number:02d}")
    (folder / "index.html").write_text(html)
    event_rows, fields_rows, decisions = [], [], []
    geometry = []
    for row in fields:
        name = row["field_id"]
        previous = row["reader_returns"]["reader_a"]["original_alias"]
        src = packet / "images" / f"{previous}.png"
        if file_digest(src) != original[f"images/{previous}.png"]:
            raise ValueError("A frozen underlying native reader PNG changed")
        copyfile(src, images / f"{name}.png")
        fields_rows.append(
            (
                name,
                f"images/{name}.png",
                SIDE,
                SIDE,
                *row["mpp_xy"],
                row["nominal_area_mm2"],
            )
        )
        geometry.append(
            {
                k: row[k]
                for k in (
                    "field_id",
                    "mpp_xy",
                    "shared_qualified_area_mm2",
                    "excluded_union",
                )
            }
        )
        for event in row["events"]:
            mark_info = []
            for role in ("reader_a", "reader_b"):
                mark = event[role] or {}
                mark_info.extend(
                    mark.get(k, "") for k in ("x", "y", "category", "mimic_type")
                )
            event_rows.append(
                (
                    name,
                    event["adjudication_id"],
                    *mark_info,
                    event["distance_um"],
                    event["default_decision"],
                    event["adjudication_required"],
                )
            )
            if event["adjudication_required"]:
                decisions.append((event["adjudication_id"], "", "", "", ""))
    write_rows(folder / "fields.csv", FIELDS, fields_rows)
    write_rows(folder / "events.csv", EVENTS, event_rows)
    write_rows(folder / "decisions.csv", DISPOSITION, decisions)
    write_rows(
        folder / "field_review.csv",
        FIELD_REVIEW,
        [(r["field_id"], "", "") for r in fields],
    )
    write_json(
        folder / "geometry.json", {"coordinate_frame": FRAME, "fields": geometry}
    )
    packet_manifest = folder / "manifest.json"
    write_json(
        packet_manifest,
        {
            "experiment": "E111",
            "kind": "blind_adjudication",
            "schema_version": 1,
            "coordinate_frame": FRAME,
            "fields": [r["field_id"] for r in fields],
            "allowed_events": [
                e["adjudication_id"] for r in fields for e in r["events"]
            ],
            "required_events": [r[0] for r in decisions],
            "immutable_files_sha256": {
                str(p.relative_to(folder)): file_digest(p)
                for p in (
                    folder / "index.html",
                    folder / "fields.csv",
                    folder / "geometry.json",
                    folder / "events.csv",
                    *sorted(images.glob("*.png")),
                )
            },
        },
    )
    return file_digest(packet_manifest)


def intake(args):
    private_directory(args.output.parent)
    key, source = original_router(args.key, args.key_sha256)
    name_a, a = load_packet(
        "reader-a", args.reader_a_return, args.reader_a_sha256, key, source
    )
    name_b, b = load_packet(
        "reader-b", args.reader_b_return, args.reader_b_sha256, key, source
    )
    if name_a.casefold() == name_b.casefold():
        raise ValueError("Two distinct independent reader codes are required")
    order = list(source)
    SystemRandom().shuffle(order)
    fields = [
        field_intake(
            f"J{index:02d}",
            source_id,
            source[source_id]["native_mpp_xy"],
            a[source_id],
            b[source_id],
        )
        for index, source_id in enumerate(order, 1)
    ]
    with TemporaryDirectory(prefix=".e111-intake-", dir=args.output.parent) as temp:
        root = Path(temp) / "intake"
        root.mkdir(mode=0o700)
        blind = blind_export(root / "adjudication-blind", fields, args.packets, key)
        file = root / "intake.private.json"
        write_json(
            file,
            {
                "experiment": "E111",
                "schema_version": 1,
                "kind": "intake_private",
                "coordinate_frame": FRAME,
                "key_sha256": KEY_SHA,
                "reader_return_sha256s": [args.reader_a_sha256, args.reader_b_sha256],
                "reader_codes": [name_a, name_b],
                "blind_manifest_sha256": blind,
                "fields": fields,
            },
        )
        root.rename(args.output)
    print(
        json.dumps(
            {
                "intake_private_sha256": file_digest(args.output / file.name),
                "blind_manifest_sha256": blind,
            }
        )
    )


def read_dispositions(folder, blind):
    status = exact_rows(
        folder / "field_review.csv", FIELD_REVIEW, "field_id", blind["fields"]
    )
    if any(r["review_status"] != "reviewed" for r in status.values()):
        raise ValueError("Every adjudication field requires explicit reviewed status")
    accepted = set(blind["allowed_events"])
    results = {}
    for _, row in csv_rows(folder / "decisions.csv", DISPOSITION):
        name, decision = row["adjudication_id"], row["decision"]
        if name not in accepted or name in results or decision not in DECISIONS:
            raise ValueError("Wrong, duplicate or incomplete adjudication decision")
        xy = None
        if decision == "definite_mitosis":
            xy = position(row["x_native_px"], row["y_native_px"])
        elif row["x_native_px"] or row["y_native_px"]:
            raise ValueError("Only a definite disposition has a final centroid")
        results[name] = {"decision": decision, "center": xy, "notes": row["notes"]}
    if not set(blind["required_events"]) <= set(results):
        raise ValueError("One or more required adjudication decisions is missing")
    return status, results


def load_blind_manifest(path, checksum):
    blind = checked_json(path, checksum)
    fields = [f"J{index:02d}" for index in range(1, 13)]
    expected = {
        "index.html",
        "fields.csv",
        "geometry.json",
        "events.csv",
        *(f"images/{f}.png" for f in fields),
    }
    if (
        blind["experiment"] != "E111"
        or blind["schema_version"] != 1
        or blind["kind"] != "blind_adjudication"
        or blind["coordinate_frame"] != FRAME
        or blind["fields"] != fields
        or set(blind["immutable_files_sha256"]) != expected
    ):
        raise ValueError(
            "An exact geometry-locked blinded adjudication manifest is required"
        )
    for name in sorted(expected):
        if file_digest(path.parent / name) != blind["immutable_files_sha256"][name]:
            raise ValueError("One of the immutable blinded adjudication files changed")
    return blind


def blind_resolution_fields(folder, blind):
    geometry = checked_json(
        folder / "geometry.json", blind["immutable_files_sha256"]["geometry.json"]
    )
    fields = {row["field_id"]: row | {"events": []} for row in geometry["fields"]}
    if (
        geometry["coordinate_frame"] != FRAME
        or list(fields) != blind["fields"]
        or len(fields) != len(geometry["fields"])
    ):
        raise ValueError("Blinded reviewed geometry does not match the field roster")
    excluded = {name: shape(row["excluded_union"]) for name, row in fields.items()}
    required = set(blind["required_events"])
    allowed = set(blind["allowed_events"])
    seen = set()
    for _, row in csv_rows(folder / "events.csv", EVENTS):
        name, field = row["adjudication_id"], row["field_id"]
        decision = row["automatic_disposition"] or None
        needs_review = name in required
        if (
            name not in allowed
            or name in seen
            or field not in fields
            or row["review_required"] != str(needs_review)
            or (
                decision is not None
                if needs_review
                else decision not in ("definite_mitosis", "not_mitosis")
            )
        ):
            raise ValueError("Blinded candidate events do not match the field manifest")
        seen.add(name)
        center = None
        if decision == "definite_mitosis":
            center = concordant_center(
                position(row["a_x_px"], row["a_y_px"]),
                position(row["b_x_px"], row["b_y_px"]),
                excluded[field],
            )
        fields[field]["events"].append(
            {
                "adjudication_id": name,
                "adjudication_required": needs_review,
                "default_decision": decision,
                "default_center": center,
            }
        )
    if seen != allowed:
        raise ValueError("Blinded candidate events are incomplete")
    return fields


def seal_adjudication(args):
    private_directory(args.return_dir)
    blind = load_blind_manifest(args.blind_manifest, args.blind_manifest_sha256)
    if not args.attest_reviewed or not args.adjudicator_code.strip():
        raise ValueError(
            "A review attestation and valid blinded adjudication manifest are required"
        )
    status, decisions = read_dispositions(args.return_dir, blind)
    for field, row in blind_resolution_fields(
        args.blind_manifest.parent, blind
    ).items():
        resolve_field(row, decisions, status[field])
    receipt_file(
        args.return_dir,
        {
            "experiment": "E111",
            "schema_version": 1,
            "kind": "adjudication_return",
            "coordinate_frame": FRAME,
            "adjudicator_code": args.adjudicator_code.strip(),
            "blind_review_attested": True,
            "blind_manifest_sha256": args.blind_manifest_sha256,
            "files_sha256": {
                name: file_digest(args.return_dir / name) for name in ADJUDICATOR_FILES
            },
        },
    )


def resolve_field(row, decisions, status):
    area = row["shared_qualified_area_mm2"]
    excluded = shape(row["excluded_union"])
    out = []
    centers = set()
    for e in row["events"]:
        name = e["adjudication_id"]
        item = decisions.get(name)
        if item is None:
            if e["adjudication_required"]:
                raise ValueError("Required candidate was not adjudicated")
            item = {
                "decision": e["default_decision"],
                "center": e["default_center"],
                "notes": "",
            }
        if item["decision"] == "definite_mitosis":
            xy = tuple(item["center"])
            if not area or excluded.covers(GeoPoint(*xy)) or xy in centers:
                raise ValueError(
                    "Adjudicated definite center is outside shared support or duplicated"
                )
            centers.add(xy)
        out.append(
            {"adjudication_id": name, "human_disposition": name in decisions, **item}
        )
    definite = len(centers) if area > 0 else None
    uncertain = (
        sum(item["decision"] == "uncertain" for item in out) if area > 0 else None
    )
    return row | {
        "field_review_qc_notes": status["qc_notes"],
        "resolved_events": out,
        "confirmed_mitoses": definite,
        "explicitly_uncertain": uncertain,
        "confirmed_mitoses_per_mm2": definite / area if area else None,
        "confirmed_plus_uncertain_per_mm2": (definite + uncertain) / area
        if area
        else None,
    }


def paired_results(fields, original):
    pairs = defaultdict(dict)
    for row in fields:
        key = original[row["source_ordinal"]]
        slot, direction = key["protected_pair_slot"], key["protected_direction"]
        if direction not in ("high", "low") or direction in pairs[slot]:
            raise ValueError("Original high/low pair routing is invalid")
        pairs[slot][direction] = row
    if len(pairs) != 6 or any(set(p) != {"high", "low"} for p in pairs.values()):
        raise ValueError("Original sealed pair routing did not return six pairs")
    compared = []
    for key, arms in sorted(pairs.items()):
        high, low = arms["high"], arms["low"]
        areas = [f["shared_qualified_area_mm2"] for f in (high, low)]
        available = all(areas)
        primary = available and high["full_joint_support"] and low["full_joint_support"]
        if primary and not math.isclose(*areas, rel_tol=0, abs_tol=1e-12):
            raise ValueError("A whole-area pair changed its physical denominator")
        difference, band = None, None
        if available:
            hd, ld = [f["confirmed_mitoses_per_mm2"] for f in (high, low)]
            difference = hd - ld
            band = [
                hd - low["confirmed_plus_uncertain_per_mm2"],
                high["confirmed_plus_uncertain_per_mm2"] - ld,
            ]
        compared.append(
            {
                "private_pair_slot": key,
                "high_blind_field": high["field_id"],
                "low_blind_field": low["field_id"],
                "high_and_low_shared_area_mm2": areas,
                "pair_interpretable": bool(available),
                "primary_whole_area_pair": bool(primary),
                "high_and_low_confirmed_count": [
                    high["confirmed_mitoses"],
                    low["confirmed_mitoses"],
                ],
                "high_and_low_uncertain_count": [
                    high["explicitly_uncertain"],
                    low["explicitly_uncertain"],
                ],
                "whole_area_high_minus_low_confirmed_count": high["confirmed_mitoses"]
                - low["confirmed_mitoses"]
                if primary
                else None,
                "high_minus_low_confirmed_mitoses_per_mm2": difference,
                "high_minus_low_density_uncertainty_bounds": band,
            }
        )
    primary = [r for r in compared if r["primary_whole_area_pair"]]
    usable = [r for r in compared if r["pair_interpretable"]]
    deltas = [r["high_minus_low_confirmed_mitoses_per_mm2"] for r in primary]
    summary = {
        "pairs_planned": len(compared),
        "whole_area_pairs_analyzable": len(primary),
        "any_area_pairs_analyzable": len(usable),
        "available_fields": sum(f["shared_qualified_area_mm2"] > 0 for f in fields),
        "shared_qualified_area_mm2_all_fields": sum(
            f["shared_qualified_area_mm2"] for f in fields
        ),
        "interpretable_mm2_in_usable_pairs": sum(
            sum(r["high_and_low_shared_area_mm2"]) for r in usable
        ),
        "interpretable_mm2_in_whole_area_pairs": sum(
            sum(r["high_and_low_shared_area_mm2"]) for r in primary
        ),
        "whole_area_mean_high_minus_low_mitoses_per_mm2": sum(deltas) / len(deltas)
        if deltas
        else None,
        "whole_area_high_density_wins_ties_losses": [
            sum(v > 0 for v in deltas),
            sum(v == 0 for v in deltas),
            sum(v < 0 for v in deltas),
        ],
    }
    return compared, summary


def finalize(args):
    private_directory(args.intake.parent)
    private_directory(args.output.parent)
    intake = checked_json(args.intake, args.intake_sha256)
    if (
        intake["kind"] != "intake_private"
        or intake["key_sha256"] != KEY_SHA
        or intake["experiment"] != "E111"
    ):
        raise ValueError("Invalid E111 intake routing")
    blind = load_blind_manifest(
        args.intake.parent / "adjudication-blind/manifest.json",
        intake["blind_manifest_sha256"],
    )
    review = checked_return(
        args.adjudication_return,
        args.adjudication_sha256,
        "adjudication_return",
        ADJUDICATOR_FILES,
    )
    if (
        review["blind_manifest_sha256"] != intake["blind_manifest_sha256"]
        or review["blind_review_attested"] is not True
        or not review["adjudicator_code"].strip()
    ):
        raise ValueError(
            "A separately sealed, reviewed return for this exact adjudication packet is required"
        )
    status, decisions = read_dispositions(args.adjudication_return.parent, blind)
    fields = [
        resolve_field(row, decisions, status[row["field_id"]])
        for row in intake["fields"]
    ]
    _, original = original_router(args.key, args.key_sha256)
    pairs, summary = paired_results(fields, original)
    with args.output.open("x") as f:
        json.dump(
            {
                "experiment": "E111",
                "analysis_scope": "descriptive_frozen_high_low_pairs_after_blind_review",
                "intake_private_sha256": args.intake_sha256,
                "adjudication_return_sha256": args.adjudication_sha256,
                "summary": summary,
                "private_pair_results": pairs,
                "private_fields": fields,
            },
            f,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")
    print(file_digest(args.output))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    one = modes.add_parser("seal-reader")
    one.add_argument("--packet-id", choices=PACKETS, required=True)
    one.add_argument("--reader-code", required=True)
    one.add_argument("--attest-independent", action="store_true")
    one.add_argument("--return-dir", type=Path, required=True)
    two = modes.add_parser("intake")
    for name in ("key", "packets", "reader-a-return", "reader-b-return", "output"):
        two.add_argument(f"--{name}", type=Path, required=True)
    for name in ("key", "reader-a", "reader-b"):
        two.add_argument(f"--{name}-sha256", required=True)
    three = modes.add_parser("seal-adjudication")
    three.add_argument("--return-dir", type=Path, required=True)
    three.add_argument("--blind-manifest", type=Path, required=True)
    three.add_argument("--blind-manifest-sha256", required=True)
    three.add_argument("--adjudicator-code", required=True)
    three.add_argument("--attest-reviewed", action="store_true")
    four = modes.add_parser("finalize")
    for name in ("intake", "key", "adjudication-return", "output"):
        four.add_argument(f"--{name}", type=Path, required=True)
    for name in ("intake", "key", "adjudication"):
        four.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    if hasattr(args, "output") and args.output.exists():
        parser.error("Require a fresh destination")
    {
        "seal-reader": seal_reader,
        "intake": intake,
        "seal-adjudication": seal_adjudication,
        "finalize": finalize,
    }[args.action](args)


if __name__ == "__main__":
    main()
