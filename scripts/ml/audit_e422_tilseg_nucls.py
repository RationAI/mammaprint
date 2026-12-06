"""Replay the frozen NuCLS field geometry and check registered 3CC scores."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from urllib.parse import urlencode


CLASSES = ("tumor", "fibroblast", "lymphocyte")
CHANNELS = ("broad_epithelium", "other", "pooled_stroma")
EDGE = 50
RGB_CAP = 768 * 1024
METADATA_CAP = 16 * 1024
DSA = "https://demo.kitware.com/histomicstk/api/v1/item"
STEM = re.compile(
    r"ANCHFOV-(?P<anchor>\d+)_(?P<slide>TCGA-[^_]+)_left-(?P<x0>\d+)"
    r"_top-(?P<y0>\d+)_bottom-(?P<y1>\d+)_right-(?P<x1>\d+)"
)
PINS = {
    "consensus.csv": "07edc0db091a51f90e58fcc18332c347f5f62a9356320c9aba7377e666469ff6",
    "matched.private.json": "5be26e4c1f615fd1307aa7e210e543f0bf3af37198d9a727f6761bca8c9eac7e",
    "shortlist.private.json": "ef79dc15d5bf9c164e1b2bd4451319087d280f62a9bfa29a4696b8fc2229f663",
    "shortlist-repeat.private.json": "ef79dc15d5bf9c164e1b2bd4451319087d280f62a9bfa29a4696b8fc2229f663",
    "dsa-items.json": "c4f87664c3e0c6748b61f8e10459543953ac37fa2073b9dbbe8091c6e85e023a",
}
ANCHOR_GROUPS = ((2,), (19, 20), (31, 32), (35, 40))
E140_PITCH = (0.2521, 0.2456, 0.2468, None)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned(path):
    require(
        not path.is_symlink() and path.stat().st_mode & 0o077 == 0
        and sha(path) == PINS[path.name],
        f"Expected owner-only frozen {path.name}",
    )
    return path


def write(path, value, *, private=False):
    if private:
        require(path.parent.stat().st_mode & 0o077 == 0, "Owner-only scratch required")
    with path.open("x") as stream:
        if private:
            path.chmod(0o600)
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def rectangle(rows):
    return (
        min(box[0] for _, _, box in rows), min(box[1] for _, _, box in rows),
        max(box[2] for _, _, box in rows), max(box[3] for _, _, box in rows),
    )


def grid_cover(box):
    left, top, right, bottom = box
    return (
        left // EDGE * EDGE, top // EDGE * EDGE,
        (right + EDGE - 1) // EDGE * EDGE, (bottom + EDGE - 1) // EDGE * EDGE,
    )


def center2(box):
    x0, y0, x1, y1 = box
    return x0 + x1, y0 + y1


def grid_cell(doubled_center):
    return tuple(value // (2 * EDGE) for value in doubled_center)


def coverage(points):
    counts = Counter(point["label"] for point in points)
    cells = {
        label: {grid_cell(point["center2"]) for point in points if point["label"] == label}
        for label in CLASSES
    }
    return {
        "centers": {label: counts[label] for label in CLASSES},
        "unique_cells": {label: len(cells[label]) for label in CLASSES},
        "tumor_fibroblast_shared_cells": len(cells["tumor"] & cells["fibroblast"]),
        "tumor_lymphocyte_shared_cells": len(cells["tumor"] & cells["lymphocyte"]),
        "centers_within_one_native_pixel_of_grid_edge": {
            label: sum(
                min(min(value % (2 * EDGE), 2 * EDGE - value % (2 * EDGE))
                    for value in point["center2"]) <= 2
                for point in points if point["label"] == label
            )
            for label in CLASSES
        },
    }


def plan(source, catalogue):
    original = json.loads(pinned(source / "shortlist.private.json").read_text())
    pinned(source / "shortlist-repeat.private.json")
    require(len(original["primary"]) == 2, "E148 three-class abstention changed")
    roster = json.loads(pinned(source / "matched.private.json").read_text())
    exact = {entry["stem"]: entry for entry in roster}
    require(len(exact) == len(roster) == 53, "E148 exact field roster changed")
    archive = json.loads(pinned(catalogue).read_text())

    raw = defaultdict(list)
    with pinned(source / "consensus.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream, strict=True):
            require(row["evalset"] == "U-control", "Unexpected NuCLS source evaluation set")
            bounds = tuple(int(row[key]) for key in ("xmin", "ymin", "xmax", "ymax"))
            width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
            require(width > 0 and height > 0, "Invalid native anchor bounding box")
            if width < 125 and height < 125:
                slide = row["fovname"].split("_left-", 1)[0]
                raw[(slide, row["fovname"])].append(
                    (row["anchor_id"], row["EM_inferred_label_Ps"], bounds)
                )
    joins = {}
    for (slide, _), anchors in raw.items():
        bounds = rectangle(anchors)
        if min(bounds[2] - bounds[0], bounds[3] - bounds[1]) >= 100:
            key = slide, bounds
            require(key not in joins, "Multiple author fields share a source rectangle")
            joins[key] = anchors
    require(len(joins) == 53, "E148 release replay did not yield all 53 exact native fields")

    fields = []
    roles = tuple(tuple(field["anchor"] for field in case["fields"]) for case in original["secondary"])
    require(roles == ANCHOR_GROUPS, "Frozen four-case two-field plan changed")
    for case, prior_pitch in zip(original["secondary"], E140_PITCH, strict=True):
        for field in case["fields"]:
            stem = STEM.fullmatch(field["stem"])
            require(stem is not None, "Unexpected publisher stem")
            slide = stem["slide"]
            box = tuple(int(stem[key]) for key in ("x0", "y0", "x1", "y1"))
            expected = exact[field["stem"]]
            require(
                int(stem["anchor"]) == field["anchor"] and list(box) == field["native_xyxy"]
                and all(field[key] == expected[key] for key in ("rgb_object", "csv_object")),
                "Frozen shortlist disagrees with author PNG/CSV roster",
            )
            items = [
                item for item in archive
                if item["name"].split(".", 1)[0] == slide and item["name"].endswith(".svs")
            ]
            require(len(items) == 1, "Exact pinned catalogue must bind one SVS item")
            item = items[0]
            anchors = joins[(slide, box)]
            require(
                len(anchors) == len({row[0] for row in anchors}),
                "Nonunique anchor ID in reconstructed public field",
            )
            points = []
            for _, label, bounds in anchors:
                if label in CLASSES:
                    xx, yy = center2(bounds)
                    require(2 * box[0] <= xx < 2 * box[2] and 2 * box[1] <= yy < 2 * box[3],
                            "Center outside half-open author field")
                    points.append({"center2": [xx, yy], "label": label})
            outer = grid_cover(box)
            dims = (outer[2] - outer[0], outer[3] - outer[1])
            query = {
                **dict(zip(("left", "top", "right", "bottom"), outer, strict=True)),
                "units": "base_pixels", "encoding": "PNG",
            }
            fields.append({
                **field, "case": case["case_alias"], "source_svs": item["name"],
                "dsa_item": item["_id"], "dsa_tiles_metadata": f"{DSA}/{item['_id']}/tiles",
                "native_region_url": f"{DSA}/{item['_id']}/tiles/region?{urlencode(query)}",
                "native_region_xyxy": list(outer), "native_region_wh": list(dims),
                "native_region_cap": 4 * math.prod(dims) + 128 * 1024,
                "publisher_rgb_cap": RGB_CAP, "e140_pitch_um": prior_pitch, "points": points,
            })
    require(len({field["source_svs"] for field in fields}) == 4, "Four distinct source slides required")
    return fields


def report(fields):
    primary = defaultdict(Counter)
    lymphocytes = defaultdict(Counter)
    data = []
    for field in fields:
        counts = coverage(field["points"])
        centers = counts["centers"]
        if min(centers["tumor"], centers["fibroblast"]) > 0:
            primary[field["case"]].update({k: centers[k] for k in ("tumor", "fibroblast")})
        if min(centers["tumor"], centers["lymphocyte"]) > 0:
            lymphocytes[field["case"]].update({k: centers[k] for k in ("tumor", "lymphocyte")})
        data.append({
            "case": field["case"], "anchor": field["anchor"], **counts,
            "native_region_wh": field["native_region_wh"],
            "native_region_cap": field["native_region_cap"],
            "native_50px_cells": math.prod(field["native_region_wh"]) // EDGE**2,
            "e140_pitch_um": field["e140_pitch_um"],
        })
    require(
        [min(primary[case].values()) for case in sorted(primary)] == [4, 13, 3, 12]
        and [min(lymphocytes[case].values()) for case in sorted(lymphocytes)] == [4, 6, 9, 7],
        "Replayed anchor support differs from E148",
    )
    native_cap = sum(field["native_region_cap"] for field in fields)
    publisher_cap = len(fields) * RGB_CAP
    return {
        "status": "offline geometry verified",
        "three_class_primary": "E148 abstention retained",
        "tissue_identity_contrast": "descriptive tumor versus fibroblast within field",
        "source_hashes": PINS,
        "fields": data, "planned_native_50px_cells": sum(row["native_50px_cells"] for row in data),
        "within_field_paired_centers_by_case": dict(primary),
        "separate_lymphocyte_paired_centers_by_case": dict(lymphocytes),
        "acquisition_ceiling_bytes": {
            "dsa_calibration_json_only": 4 * METADATA_CAP,
            "seven_native_dsa_png": native_cap,
            "seven_author_registration_png": publisher_cap,
            "combined_image_bodies": native_cap + publisher_cap,
        },
        "all_native_calibrations_verified": False,
        "publisher_native_rgb_registration_completed": False,
        "training_patient_exclusion_verified": False,
        "model_scores_opened": False,
    }


def normalized_correlation(first, second):
    import numpy as np

    left = first.astype(np.float64).ravel()
    right = second.astype(np.float64).ravel()
    left -= left.mean()
    right -= right.mean()
    norm = np.linalg.norm(left) * np.linalg.norm(right)
    require(norm > 0, "Registration comparison requires nonconstant local tissue")
    return float((left * right).sum() / norm)


def register(field, native, publisher, pitch):
    """Compare the historical scale-only author transform to offset/orientation controls."""
    import numpy as np
    from PIL import Image

    require(native.mode == publisher.mode == "RGB", "Registration requires unmodified RGB")
    require(native.size == tuple(field["native_region_wh"]), "Unexpected native PNG dimensions")
    x0, y0, x1, y1 = field["native_xyxy"]
    left, top, _, _ = field["native_region_xyxy"]
    expect = ((x1 - x0) * pitch[0] / 0.20, (y1 - y0) * pitch[1] / 0.20)
    require(
        all(abs(got - want) <= 2 for got, want in zip(publisher.size, expect, strict=True)),
        "Author registered PNG dimensions differ from nominal 0.20 µm/px geometry",
    )
    width, height = publisher.size
    scale_x, scale_y = (x1 - x0) / width, (y1 - y0) / height
    author = np.asarray(publisher.convert("L"))[8:-8, 8:-8]

    def region(dx, dy):
        trans = (scale_x, 0, x0 - left + dx, 0, scale_y, y0 - top + dy)
        candidate = native.transform(
            publisher.size, Image.Transform.AFFINE, trans, Image.Resampling.BICUBIC
        ).convert("L")
        return np.asarray(candidate)[8:-8, 8:-8]

    nominal = region(0, 0)
    nominal_corr = normalized_correlation(author, nominal)
    shifted = {
        (dx, dy): normalized_correlation(author, region(dx, dy))
        for dx in range(-3, 4)
        for dy in range(-3, 4)
        if (dx, dy) != (0, 0)
    }
    flip_corr = max(
        normalized_correlation(author, value)
        for value in (nominal[:, ::-1], nominal[::-1, :], nominal[::-1, ::-1])
    )
    offset, shifted_corr = max(shifted.items(), key=lambda item: item[1])
    quadrants = [
        normalized_correlation(author[ys, xs], nominal[ys, xs])
        for ys in (slice(None, author.shape[0] // 2), slice(author.shape[0] // 2, None))
        for xs in (slice(None, author.shape[1] // 2), slice(author.shape[1] // 2, None))
    ]
    return {
        "verified_nominal_orientation_and_offset": (
            nominal_corr >= 0.98 and min(quadrants) >= 0.95
            and nominal_corr - shifted_corr >= 0.001 and nominal_corr - flip_corr >= 0.05
        ),
        "nominal_luminance_correlation": nominal_corr,
        "nominal_quadrant_correlations": quadrants,
        "strongest_nonzero_integer_native_offset_xy": list(offset),
        "strongest_offset_luminance_correlation": shifted_corr,
        "strongest_flipped_luminance_correlation": flip_corr,
        "publisher_wh": list(publisher.size),
        "native_wh": list(native.size),
    }


def field_scores(field, status, scores):
    """Attribute unchanged coarse scores to labeled center-containing cells."""
    import numpy as np
    from audit_e416_tilseg_native_components import SCORED

    left, top, _, _ = field["native_region_xyxy"]
    origin = left // EDGE, top // EDGE
    members = {label: [] for label in CLASSES}
    for point in field["points"]:
        gx, gy = grid_cell(point["center2"])
        ix, iy = gx - origin[0], gy - origin[1]
        require(0 <= ix < status.shape[0] and 0 <= iy < status.shape[1], "Center reached an incomplete tile")
        if status[ix, iy] == SCORED:
            members[point["label"]].append((ix, iy))
    raw_counts = coverage(field["points"])["centers"]
    labels = {}
    for label, cells in members.items():
        unique = sorted(set(cells))
        values = np.asarray([scores[cell] for cell in cells])
        distinct = np.asarray([scores[cell] for cell in unique])
        labels[label] = {
            "center_count_scored": len(cells),
            "center_count_blank": raw_counts[label] - len(cells),
            "unique_tiles_scored": len(unique),
            "center_weighted_mean": values.mean(axis=0).tolist() if len(cells) else None,
            "tile_weighted_mean": distinct.mean(axis=0).tolist() if len(unique) else None,
        }
    return {
        "case": field["case"], "anchor": field["anchor"], "class_order": list(CHANNELS),
        "by_labeled_center_class": labels,
        "tumor_fibroblast_scored_overlap_tiles": len(set(members["tumor"]) & set(members["fibroblast"])),
        "tumor_lymphocyte_scored_overlap_tiles": len(set(members["tumor"]) & set(members["lymphocyte"])),
    }


def contrasts(fields, comparator):
    import numpy as np

    per_case = defaultdict(list)
    per_field = []
    for field in fields:
        labels = field["by_labeled_center_class"]
        first, second = labels["tumor"], labels[comparator]
        if min(first["center_count_scored"], second["center_count_scored"]) == 0:
            continue
        shifts = {
            key: (np.array(first[key]) - second[key]).tolist()
            for key in ("center_weighted_mean", "tile_weighted_mean")
        }
        per_case[field["case"]].append(shifts)
        per_field.append({
            "case": field["case"], "anchor": field["anchor"], "tumor_minus_comparator": shifts,
        })
    case_means = {
        case: {key: np.mean([shift[key] for shift in shifts], axis=0).tolist() for key in shifts[0]}
        for case, shifts in sorted(per_case.items())
    }
    return {
        "class_order": list(CHANNELS),
        "within_field": per_field,
        "equal_field_means_by_case": case_means,
        "equal_case_means": {
            key: np.mean([shift[key] for shift in case_means.values()], axis=0).tolist()
            for key in ("center_weighted_mean", "tile_weighted_mean")
        } if case_means else None,
    }


def self_test():
    import numpy as np
    from PIL import Image
    from audit_e416_tilseg_native_components import SCORED, BLANK

    require(grid_cover((49, 51, 101, 100)) == (0, 50, 150, 100), "Grid cover fixture failed")
    require(grid_cell(center2((48, 47, 52, 52))) == (1, 0), "Exact integer/half-cell edge fixture failed")
    native = Image.fromarray(np.random.default_rng(422).integers(0, 255, (150, 150, 3), dtype=np.uint8))
    field = {
        "case": "fixture", "anchor": -1, "native_xyxy": [11, 12, 132, 133],
        "native_region_wh": [150, 150], "native_region_xyxy": [0, 0, 150, 150],
        "points": [{"label": label, "center2": point} for label, point in (
            ("tumor", [99, 99]), ("tumor", [98, 96]), ("tumor", [100, 100]),
            ("fibroblast", [102, 102]), ("fibroblast", [225, 225]),
            ("lymphocyte", [299, 2]),
        )],
    }
    nominal = native.crop((11, 12, 132, 133)).resize((151, 151), Image.Resampling.BICUBIC)
    shifted = native.crop((12, 12, 133, 133)).resize((151, 151), Image.Resampling.BICUBIC)
    require(register(field, native, nominal, (0.25, 0.25))["verified_nominal_orientation_and_offset"],
            "Synthetic exact image registration did not pass")
    require(not register(field, native, shifted, (0.25, 0.25))["verified_nominal_orientation_and_offset"],
            "A deliberately shifted PNG passed registration")
    require(not register(field, native, nominal.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
                         (0.25, 0.25))["verified_nominal_orientation_and_offset"],
            "A deliberately mirrored PNG passed registration")
    status = np.full((3, 3), SCORED, dtype=np.uint8)
    status[2, 0] = BLANK
    values = np.zeros((3, 3, 3), dtype=np.float32)
    values[0, 0] = (1, 0, 0)
    values[1, 1] = values[2, 2] = (0, 0, 1)
    scored = field_scores(field, status, values)
    require(
        scored["tumor_fibroblast_scored_overlap_tiles"] == 1
        and scored["by_labeled_center_class"]["lymphocyte"]["center_count_blank"] == 1,
        "Shared-cell and blank-center diagnostics failed",
    )
    paired = contrasts([scored], "fibroblast")["equal_case_means"]
    require(
        np.allclose(paired["center_weighted_mean"], [2 / 3, 0, -2 / 3])
        and np.allclose(paired["tile_weighted_mean"], [0.5, 0, -0.5]),
        "Within-field center- and tile-weighted contrast fixture failed",
    )


def exact_png(path, pin, size, *, allow_opaque_alpha):
    import numpy as np
    from PIL import Image

    require(
        not path.is_symlink() and path.stat().st_mode & 0o077 == 0
        and path.stat().st_size == pin["bytes"] and sha(path) == pin["sha256"],
        "Missing owner-only exact acquisition receipt or RGB fingerprint",
    )
    with Image.open(path) as image:
        require(image.format == "PNG" and size(image.size), "Invalid PNG format or dimensions")
        image.verify()
    with Image.open(path) as image:
        if image.mode == "RGBA" and allow_opaque_alpha:
            require(np.all(np.asarray(image.getchannel("A")) == 255), "Native region includes nonopaque padding")
            return image.convert("RGB")
        require(image.mode == "RGB", "Acquisition must retain the original three RGB channels")
        return image.copy()


def assert_shared_native_pixels(fields, images):
    import numpy as np
    from itertools import combinations

    for first, second in combinations(fields, 2):
        if first["case"] != second["case"]:
            continue
        a = first["native_region_xyxy"]
        b = second["native_region_xyxy"]
        box = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        crops = []
        for field in (first, second):
            x, y = field["native_region_xyxy"][:2]
            local = box[0] - x, box[1] - y, box[2] - x, box[3] - y
            crops.append(np.asarray(images[field["anchor"]].crop(local)))
        require(np.array_equal(*crops), "Overlapping exact DSA native crops disagree pixelwise")


def score(args):
    from audit_e416_tilseg_native_components import LOCK_SHA, load_model, tile_forward

    fields = plan(args.source, args.catalogue)
    receipts = args.inputs
    path = receipts / "image-receipt.private.json"
    require(
        not path.is_symlink() and path.stat().st_mode & 0o077 == 0
        and receipts.stat().st_mode & 0o077 == 0,
        "Owner-only acquired RGB receipt required",
    )
    inputs = json.loads(path.read_text())
    require(set(inputs) == {str(field["anchor"]) for field in fields},
            "Exact seven authorized image pairs required")
    images, registrations = {}, {}
    for field in fields:
        anchor = field["anchor"]
        pin = inputs[str(anchor)]
        raw_pitch = pin["native_pitch_xy_um"]
        require(
            len(raw_pitch) == 2 and all(0.24 <= p <= 0.265 for p in raw_pitch)
            and abs(raw_pitch[0] - raw_pitch[1]) <= 0.0001,
            "Calibrated native source pitch required",
        )
        expect = [
            (field["native_xyxy"][axis + 2] - field["native_xyxy"][axis]) * raw_pitch[axis] / 0.20
            for axis in (0, 1)
        ]
        require(pin["native"]["bytes"] <= field["native_region_cap"]
                and pin["publisher"]["bytes"] <= field["publisher_rgb_cap"],
                "RGB acquisition response exceeded locked cap")
        native = exact_png(
            receipts / f"native-{anchor}.png", pin["native"],
            lambda size: list(size) == field["native_region_wh"], allow_opaque_alpha=True,
        )
        publisher = exact_png(
            receipts / f"publisher-{anchor}.png", pin["publisher"],
            lambda size: all(abs(a - b) <= 2 for a, b in zip(size, expect, strict=True)),
            allow_opaque_alpha=False,
        )
        registrations[anchor] = register(field, native, publisher, raw_pitch)
        images[anchor] = native
    assert_shared_native_pixels(fields, images)
    registered = all(row["verified_nominal_orientation_and_offset"] for row in registrations.values())
    summary = {"three_class_primary": "E148 abstention retained",
               "registration": registrations, "model_scores_opened": False}
    if not registered:
        write(args.output, {**summary, "status": "inference abstained after RGB registration failure"})
        return
    require(sha(args.e416_lock) == LOCK_SHA, "E416 learned CPU protocol identity changed")
    lock = json.loads(args.e416_lock.read_text())
    model, versions = load_model(args, lock)
    scored = []
    for field in fields:
        status, scores = tile_forward(images[field["anchor"]], lambda batch: model(batch, training=False).numpy())
        scored.append(field_scores(field, status, scores))
    write(args.output, {
        **summary,
        "status": "center-conditioned coarse tissue identity audit complete",
        "model_scores_opened": True,
        "runtime": versions,
        "fields": scored,
        "primary_descriptive_tumor_minus_fibroblast": contrasts(scored, "fibroblast"),
        "separate_descriptive_tumor_minus_lymphocyte": contrasts(scored, "lymphocyte"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    plan_parser = modes.add_parser("plan")
    score_parser = modes.add_parser("score-registered-inputs")
    for mode in (plan_parser, score_parser):
        mode.add_argument("--source", type=Path, required=True, help="Owner-only E148 scratch")
        mode.add_argument("--catalogue", type=Path, required=True, help="Pinned BCSS DSA catalogue JSON")
        mode.add_argument("--output", type=Path, required=True)
    plan_parser.add_argument("--private-plan", type=Path, required=True)
    for name in (
        "inputs", "e416-lock", "e415-lock", "e415-probe", "e415-transport", "e412-receipt", "checkpoint",
    ):
        score_parser.add_argument("--" + name, type=Path, required=True)
    modes.add_parser("self-test")
    args = parser.parse_args()
    if args.mode == "self-test":
        self_test()
        print("E422 synthetic geometry, registration and contrast fixtures passed")
        return
    if args.mode == "score-registered-inputs":
        score(args)
        return
    fields = plan(args.source, args.catalogue)
    aggregate = report(fields)
    write(args.private_plan, fields, private=True)
    write(args.output, aggregate)


if __name__ == "__main__":
    main()
