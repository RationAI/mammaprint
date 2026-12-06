"""Join two blinded E97 response files and compare recorded native polygons."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from shapely import affinity, box, union_all
from shapely.geometry import Polygon


TISSUE = (
    "matrix_percent",
    "cellular_stroma_percent",
    "epithelial_nest_percent",
    "narrow_cord_percent",
)
KINDS = ("epithelial", "collagen")
COORDINATES = "native L1 crop pixel edges: integer x right, y down"


def shape(points, key):
    if (
        not isinstance(points, list)
        or len(points) < 3
        or any(
            not isinstance(p, list) or len(p) != 2 or any(type(x) is not int for x in p)
            for p in points
        )
    ):
        raise ValueError("An exported outline has malformed integer vertices")
    polygon = Polygon(points)
    if (
        not polygon.is_valid
        or polygon.area <= 0
        or not box(*key["roi_native_xyxy"]).covers(polygon)
    ):
        raise ValueError("An exported outline is invalid or leaves the review square")
    x, y = key["detail_origin_native_xy"]
    sx, sy = key["detail_mpp_xy"]
    return affinity.scale(
        affinity.translate(polygon, xoff=x, yoff=y), xfact=sx, yfact=sy, origin=(0, 0)
    )


def response(path, key):
    source = json.loads(path.read_bytes())
    packet = source["packet_id"]
    if (
        source["schema_version"] != 1
        or source["coordinate_frame"] != COORDINATES
        or packet not in key
    ):
        raise ValueError("The source is not an E97 response for the given packet key")
    if not source["reviewer_code"].strip():
        raise ValueError("A reviewer code is required")
    mapped = key[packet]
    rows = {r["field_alias"]: r for r in source["fields"]}
    if len(rows) != len(source["fields"]) or set(rows) != set(mapped):
        raise ValueError("Response does not contain every unique field from its packet")
    output = {}
    for alias, field in rows.items():
        meta = mapped[alias]
        if field["slide_alias"] != meta["slide"] or len(field["pairs"]) != 2:
            raise ValueError("Blind slide scope or supported pair count changed")
        if field["gradable"] not in (
            "",
            "gradable",
            "partially gradable",
            "ungradable",
        ) or field["geometry_status"] not in (
            "",
            "marked",
            "not seen confidently",
            "ungradable",
        ):
            raise ValueError("Unexpected field gradability or polygon status")
        ratings = {
            name: float(field[name]) if field[name] != "" else None for name in TISSUE
        }
        if any(
            value is not None and not 0 <= value <= 100 for value in ratings.values()
        ):
            raise ValueError("Tissue percentages must be between zero and 100")
        complete, partial = [], 0
        for pair in field["pairs"]:
            if not isinstance(pair, dict) or set(pair) - set(KINDS):
                raise ValueError("Unexpected pair anatomy labels")
            polygons = {name: shape(vertices, meta) for name, vertices in pair.items()}
            if set(polygons) == set(KINDS):
                complete.append(polygons)
            elif polygons:
                partial += 1
        eligible = field["gradable"] in ("gradable", "partially gradable")
        output[meta["source_field"]] = {
            "slot": meta["source_slot"],
            "eligible": eligible,
            "partial_pairs": partial,
            "status": field["geometry_status"],
            "contributors": len(complete),
            "ratings": ratings,
            "lumen_cleft": field["lumen_cleft"],
            "unions": {kind: union_all([p[kind] for p in complete]) for kind in KINDS},
        }
    return packet, source["reviewer_code"], output


def compare(left, right):
    if set(left) != set(right):
        raise ValueError("The two packets no longer align to the same frozen fields")
    rows = []
    for field in sorted(left):
        a, b = left[field], right[field]
        if a["slot"] != b["slot"]:
            raise ValueError("A shared field moved between source slides")
        usable = a["eligible"] and b["eligible"]
        metrics = {
            k: abs(a["ratings"][k] - b["ratings"][k])
            if usable and None not in (a["ratings"][k], b["ratings"][k])
            else None
            for k in TISSUE
        }
        geometry = {}
        for kind in KINDS:
            aa, bb = a["unions"][kind], b["unions"][kind]
            comparable = usable and all(
                r["status"] == "marked" and r["contributors"] and not r["partial_pairs"]
                for r in (a, b)
            )
            geometry[kind] = {
                "a_area_um2": aa.area if comparable else None,
                "b_area_um2": bb.area if comparable else None,
                "iou": aa.intersection(bb).area / aa.union(bb).area
                if comparable
                else None,
            }
        rows.append(
            {
                "private_source_field": field,
                "private_slide_slot": a["slot"],
                "gradable_for_both": usable,
                "absolute_rating_difference_points": metrics,
                "lumen_cleft_rating_exact_agreement": a["lumen_cleft"]
                == b["lumen_cleft"]
                if usable and a["lumen_cleft"] and b["lumen_cleft"]
                else None,
                "geometry_status": [a["status"], b["status"]],
                "partial_pairs": [a["partial_pairs"], b["partial_pairs"]],
                "geometry": geometry,
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("key", "reader-a", "reader-b", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    key = json.loads(args.key.read_bytes())
    if key["schema_version"] != 1 or len(key["packets"]) != 2:
        raise ValueError("Expected the two-reader E97 routing key")
    lp, ln, left = response(args.reader_a, key["packets"])
    rp, rn, right = response(args.reader_b, key["packets"])
    if lp == rp or ln.casefold() == rn.casefold():
        raise ValueError("Two independently assigned readers and packets are required")
    data = {
        "schema_version": 1,
        "reader_codes": [ln, rn],
        "fields": compare(left, right),
    }
    descriptor = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
