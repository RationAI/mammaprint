"""Audit literal constant RGB fill on fixed E186 boxes of two sealed atlas strips."""

import argparse
import json
import os
from collections import Counter
from hashlib import sha256
from itertools import groupby, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


LOCK_SHA = "f7d13e376aa072e749bb06c2d5b625b632002df2517573aa6c9b6b85cea93ec9"


def sealed_bytes(path, expected, *, protected=False):
    if (
        path.is_symlink()
        or not path.is_file()
        or (protected and path.stat().st_mode & 0o077)
    ):
        raise ValueError(f"Check the sealed source permissions for {path.name}")
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != expected:
        raise ValueError(f"Sealed source bytes changed for {path.name}")
    return contents


def line_summary(lines):
    flat = np.ascontiguousarray(lines).reshape(len(lines), -1)
    as_bytes = flat.view(np.dtype((np.void, flat.shape[1]))).ravel()
    matched = as_bytes[1:] == as_bytes[:-1]
    cuts = np.flatnonzero(~matched) + 1
    unique = len(np.unique(as_bytes))
    return {
        "lines": len(lines),
        "unique": unique,
        "repeated_after_first_exact_line": len(lines) - unique,
        "identical_adjacent_pairs": int(matched.sum()),
        "longest_consecutive_identical_run": int(
            np.diff(np.r_[0, cuts, len(lines)]).max()
        ),
    }


def independent_line_summary(lines):
    raw = [line.tobytes() for line in lines]
    unique = len(set(raw))
    return {
        "lines": len(raw),
        "unique": unique,
        "repeated_after_first_exact_line": len(raw) - unique,
        "identical_adjacent_pairs": sum(lhs == rhs for lhs, rhs in pairwise(raw)),
        "longest_consecutive_identical_run": max(
            sum(1 for _ in run) for _, run in groupby(raw)
        ),
    }


def verify_box(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Expected a non-empty original uint8 RGB rectangle")
    pixels = rgb.reshape(-1, 3)
    r, g, b = pixels.T.astype(np.uint32)
    packed = (r << 16) | (g << 8) | b
    key, n = np.unique(packed, return_counts=True)
    by_code = {
        (int(value >> 16), int((value >> 8) & 255), int(value & 255)): int(count)
        for value, count in zip(key, n, strict=True)
    }
    automatic_bounds = [pixels.min(axis=0).tolist(), pixels.max(axis=0).tolist()]
    independent = Counter(tuple(row) for row in pixels.tolist())
    channels = [set(channel) for channel in zip(*independent, strict=True)]
    python_bounds = [[fn(col) for col in channels] for fn in (min, max)]
    per_channel = [len(np.unique(column)) for column in pixels.T]
    if (
        by_code != independent
        or automatic_bounds != python_bounds
        or per_channel != list(map(len, channels))
        or sum(by_code.values()) != len(pixels)
        or (len(by_code) == 1) != (python_bounds[0] == python_bounds[1])
    ):
        raise ValueError("Independent pixel and channel arithmetic differs")
    rows = line_summary(rgb)
    cols = line_summary(rgb.swapaxes(0, 1))
    if rows != independent_line_summary(rgb) or cols != independent_line_summary(
        rgb.swapaxes(0, 1)
    ):
        raise ValueError("Independent scan-line arithmetic differs")
    top = sorted(by_code.items(), key=lambda item: (-item[1], item[0]))[:5]
    summary = {
        "size_xy": [rgb.shape[1], rgb.shape[0]],
        "pixels": len(pixels),
        "entire_box_one_triplet": len(by_code) == 1,
        "unique_rgb_triplets": len(by_code),
        "channel_min_rgb": automatic_bounds[0],
        "channel_max_rgb": automatic_bounds[1],
        "channel_distinct_counts_rgb": per_channel,
        "all_255_triplet_pixels": by_code.get((255, 255, 255), 0),
        "top_rgb_exact_counts": [[list(code), count] for code, count in top],
        "full_rows": rows,
        "full_columns": cols,
    }
    full = [[list(code), count] for code, count in sorted(by_code.items())]
    return summary, full


def synthetic_checks():
    constant = np.broadcast_to(np.array([254, 251, 249], dtype=np.uint8), (3, 5, 3))
    flat, _ = verify_box(constant)
    if (
        not flat["entire_box_one_triplet"]
        or flat["top_rgb_exact_counts"] != [[[254, 251, 249], 15]]
        or flat["full_rows"]["identical_adjacent_pairs"] != 2
        or flat["full_columns"]["identical_adjacent_pairs"] != 4
    ):
        raise ValueError("Constant fixture failed")
    row_a, row_b = [[0, 0, 0], [1, 2, 3], [0, 0, 0]], [[0, 0, 0], [1, 2, 4], [0, 0, 0]]
    patterned = np.array([row_a, row_a, row_b, row_a], dtype=np.uint8)
    pattern, full = verify_box(patterned)
    if (
        pattern["entire_box_one_triplet"]
        or full != [[[0, 0, 0], 8], [[1, 2, 3], 3], [[1, 2, 4], 1]]
        or pattern["full_rows"]["unique"] != 2
        or pattern["full_rows"]["identical_adjacent_pairs"] != 1
        or pattern["full_rows"]["longest_consecutive_identical_run"] != 2
        or pattern["full_columns"]["unique"] != 2
        or pattern["full_columns"]["identical_adjacent_pairs"] != 0
    ):
        raise ValueError("Nonconstant repeated-line fixture failed")
    single_drift = constant.copy()
    single_drift[0, 0, 2] += 1
    if verify_box(single_drift)[0]["unique_rgb_triplets"] != 2:
        raise ValueError("Single-channel, single-pixel change was missed")


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def run(args):
    import io

    lock = json.loads(sealed_bytes(args.lock, LOCK_SHA))
    routing = json.loads(
        sealed_bytes(args.routing, lock["routing_sha256"], protected=True)
    )
    if (
        routing["e183_registration_sha256"] != lock["e183_registration_sha256"]
        or routing["source_subifd"] != 3
    ):
        raise ValueError("Exact source registration differs")
    synthetic_checks()
    data, full = {}, {}
    for case, path in (("C", args.detail_c), ("B", args.detail_b)):
        rule = lock["roles"][case]
        route = routing["cases"][case]
        strip_x, strip_y, end_x, end_y = route["full_strip_subifd3_xyxy"]
        if rule["size_xy"] != [end_x - strip_x, end_y - strip_y]:
            raise ValueError("Detail strip size changed")
        if rule["boxes"] != {
            name: box["detail_xyxy"] for name, box in route["boxes"].items()
        }:
            raise ValueError("Reader rectangles differ from the frozen routing")
        for box in route["boxes"].values():
            x, y, x1, y1 = box["detail_xyxy"]
            if not (0 <= x < x1 <= end_x - strip_x and 0 <= y < y1 <= end_y - strip_y):
                raise ValueError("Reader rectangle leaves the native detail")
            if [x + strip_x, y + strip_y, x1 + strip_x, y1 + strip_y] != box[
                "source_subifd3_xyxy"
            ]:
                raise ValueError("Reader rectangle no longer maps natively to the TIFF")
        content = sealed_bytes(path, rule["detail_sha256"], protected=True)
        with Image.open(io.BytesIO(content)) as png:
            if (
                png.format != "PNG"
                or png.mode != "RGB"
                or list(png.size) != rule["size_xy"]
            ):
                raise ValueError("Expected the sealed original-size RGB detail PNG")
            rgb = np.asarray(png)
        data[case], full[case] = {}, {}
        for role, (x0, y0, x1, y1) in rule["boxes"].items():
            data[case][role], full[case][role] = verify_box(rgb[y0:y1, x0:x1])
    if (
        args.output.exists()
        or args.output.is_symlink()
        or not args.output.parent.is_dir()
        or args.output.parent.stat().st_mode & 0o077
    ):
        raise ValueError("Use a new owner-only result destination")
    with TemporaryDirectory(prefix=".e188-", dir=args.output.parent) as temp:
        dest = Path(temp) / "ready"
        dest.mkdir(mode=0o700)
        full_file = dest / "triplet-counts.private.json"
        write(full_file, full)
        write(
            dest / "aggregate.json",
            {
                "experiment": "E188",
                "lock_sha256": LOCK_SHA,
                "routing_sha256": lock["routing_sha256"],
                "scope": "Two exact native public atlas detail PNGs, eight previously locked boxes",
                "whole_quiet_boxes_literal_constant": sum(
                    fields["quiet_clear_side_candidate"]["entire_box_one_triplet"]
                    for fields in data.values()
                ),
                "exact_triplet_histogram_sha256": sha256(
                    full_file.read_bytes()
                ).hexdigest(),
                "independent_rgb_channel_and_line_statistics_passed": True,
                "synthetic_constant_repeated_pattern_and_single_change_passed": True,
                "native_delivery_only": True,
                "fields": data,
            },
        )
        dest.rename(args.output)
    print(sha256((args.output / "aggregate.json").read_bytes()).hexdigest())


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "routing", "detail-c", "detail-b", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
