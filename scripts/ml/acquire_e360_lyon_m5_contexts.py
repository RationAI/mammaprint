"""Read only the exact frozen Lyon M5 context TIFF ranges and verify byte provenance."""

import argparse
import json
import os
import struct
from pathlib import Path

from scripts.ml.audit_e341_lyon_m2_native_structure import hash_file, require, write
from scripts.ml.audit_e358_lyon_m5_native_scout import (
    TIFF_STRUCTURE,
    fetch_ranges,
    get_json,
)


PLAN_SHA = "edd28d00255f8d4a465fb9fa4532b7bfaf7fd030799c9a8698bfc3e081b46c73"
STRUCTURE_SHA = "c885517cf77cbbf1adf37245cbda1a274fa7bd5ebeb7cbd382c61d931c69e2c7"
TOTAL_BYTES = 155326464
RANGE_COUNT = 11


def merge_exact(intervals):
    merged = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1]:
            low, high = merged[-1]
            merged[-1] = low, max(high, stop)
        else:
            merged.append((start, stop))
    return merged


def reconstruct_ranges(plan, structure, offsets_path, counts_path):
    tags = structure["ordered_structural_ranges"]
    for path, tag in zip((offsets_path, counts_path), tags[-2:], strict=True):
        require(
            hash_file(path) == tag["sha256"] and path.stat().st_size == tag["bytes"],
            "Unexpected exact E353 TIFF tag vector",
        )
    columns, rows = structure["tile_grid_count_xy"]
    side, tile_height = structure["tile_dims_xy"]
    count = columns * rows
    offsets = struct.unpack(f"<{count}I", offsets_path.read_bytes())
    lengths = struct.unpack(f"<{count}I", counts_path.read_bytes())
    require(
        len(set(lengths)) == 1 and lengths[0] == side * tile_height * 3,
        "Invalid individual E353 TIFF tile length",
    )
    intervals = []
    for crop in plan["contexts"].values():
        x0, y0, x1, y1 = crop["maximum_bounds_xyxy"]
        width, height = structure["native_dims_xy"]
        require(
            0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height,
            "Context is outside TIFF extent",
        )
        for tile_y in range(y0 // tile_height, (y1 - 1) // tile_height + 1):
            local_first = max(0, y0 - tile_y * tile_height)
            local_stop = min(tile_height, y1 - tile_y * tile_height)
            for tile_x in range(x0 // side, (x1 - 1) // side + 1):
                tile_start = offsets[tile_x + tile_y * columns]
                intervals.append(
                    (
                        tile_start + local_first * side * 3,
                        tile_start + local_stop * side * 3,
                    )
                )
    result = merge_exact(intervals)
    require(
        result == [(r["start"], r["end_inclusive"] + 1) for r in plan["ranges"]],
        "Independent IFD calculation does not reproduce exact ranges",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "acquire"))
    for name in ("plan", "offsets", "counts", "destination"):
        parser.add_argument(f"--{name}", type=Path, required=name != "destination")
    args = parser.parse_args()
    os.umask(0o077)
    plan = get_json(args.plan, PLAN_SHA)
    structure = get_json(TIFF_STRUCTURE, STRUCTURE_SHA)["native_tiff"]
    fields = {k: structure[k] for k in ("url", "compressed_bytes", "publisher_md5")}
    source = plan["source"]
    require(
        plan["experiment"] == "E360"
        and plan["native_reads_qualified"]
        and plan["optional_author_px_disk_qualified"]
        and source["native_url"] == fields["url"]
        and source["native_bytes"] == fields["compressed_bytes"]
        and source["archive_md5"] == fields["publisher_md5"]
        and len(plan["contexts"]) == 3
        and plan["native_range_count"] == RANGE_COUNT
        and plan["native_bytes"] == TOTAL_BYTES,
        "Exact E360 approved source, context or scope changed",
    )
    expected = reconstruct_ranges(plan, structure, args.offsets, args.counts)
    require(
        len(expected) == RANGE_COUNT
        and sum(stop - start for start, stop in expected) == TOTAL_BYTES
        and all(
            8 <= start < stop <= structure["first_ifd_offset"]
            for start, stop in expected
        )
        and all(Path(row["file"]).name == row["file"] for row in plan["ranges"]),
        "Independent exact E360 bound failed",
    )
    if args.stage == "verify":
        print(
            f"Reconciled {RANGE_COUNT} exact E353-derived byte ranges totaling {TOTAL_BYTES} bytes"
        )
        return
    require(args.destination is not None, "Missing private destination")
    args.destination.mkdir(mode=0o700)
    fetch_ranges(args.destination, plan["ranges"], fields)
    transport = json.loads((args.destination / "transport.json").read_bytes())
    write(
        args.destination / "context-transport.json",
        {
            "experiment": "E360",
            "geometry_sha256": PLAN_SHA,
            "source_size": fields["compressed_bytes"],
            "source_url": fields["url"],
            "source_publisher_md5": fields["publisher_md5"],
            "body_bytes": TOTAL_BYTES,
            "ranges": transport["ranges"],
        },
    )


if __name__ == "__main__":
    main()
