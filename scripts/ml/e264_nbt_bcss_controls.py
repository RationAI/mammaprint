"""Freeze, score and join public BCSS region controls for the NBT checkpoint."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "outputs/mask-error-driven-loop-20261205"
PLAN_SHA = "f0ad98598979f78b16b0d634210e0157e546785a53bec5a85b51d30a692628c9"
E261_RECEIPT_SHA = "dee23bb0b8ac5d8ab4dbc3f7234f43de0e89d9c11cb9915be5e34b7473cd3781"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"{path.name} differs from its fixed input digest")
    return path


def load_json(path, expected):
    return json.loads(check(path, expected).read_text())


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def common_area(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def rectangles_overlap(a, b):
    x0, y0, x1, y1 = common_area(a, b)
    return x0 < x1 and y0 < y1


def native_slice(pixels, box, bounds):
    x0, y0, x1, y1 = box
    left, top, right, bottom = bounds
    if not (left <= x0 < x1 <= right and top <= y0 < y1 <= bottom):
        raise ValueError("A crop lies outside the registered source")
    return pixels[y0 - top : y1 - top, x0 - left : x1 - left]


def indexed_support(mask, box, bounds):
    crop = native_slice(mask, box, bounds)
    labels, counts = np.unique(crop, return_counts=True)
    return {
        str(int(label)): int(count) for label, count in zip(labels, counts, strict=True)
    }


def manifest(plan):
    return load_json(
        ROOT / "bcss-vessel-check/score-ready-manifest.json",
        plan["e72_manifest_sha256"],
    )["fields"]


def select(plan, cache):
    from PIL import Image

    geometry = load_json(
        ROOT / "bcss-vessel-check/geometry-preflight.json",
        plan["e72_geometry_sha256"],
    )["review_cases"]
    old = load_json(
        ROOT / "e261-nbt-classifier-public-geometry-lock.json",
        plan["e261_geometry_sha256"],
    )
    x_origin, y_origin = old["level_zero_capture_xyxy"][:2]
    old_boxes = [
        [x0 + x_origin, y0 + y_origin, x1 + x_origin, y1 + y_origin]
        for x0, y0, x1, y1 in old["native_footprints_xyxy"]
    ]
    coverage, selected, old_support = {}, [], []
    for field in manifest(plan):
        case = field["case"]
        geom = geometry[case]
        pitch = field["native_um_per_pixel"]
        coverage[case] = {"native_microns_per_pixel": pitch}
        if max(pitch) > plan["native_max_microns_per_pixel"]:
            coverage[case]["exclusion"] = "Source pitch is coarser than model pitch"
            continue
        bounds = geom["mask_native_bounds_xyxy"]
        capture = field["level_zero_capture_xyxy"]
        mask_path = cache / Path(field["source_mask_path"]).name
        with Image.open(check(mask_path, field["source_mask_sha256"])) as image:
            mask = np.asarray(image)
        if (
            mask.shape != (bounds[3] - bounds[1], bounds[2] - bounds[0])
            or mask.max() > 21
        ):
            raise ValueError("Indexed mask differs from the original label geometry")
        if case == old["case"]:
            old_support = [
                {
                    "native_xyxy": box,
                    "label_pixel_counts": indexed_support(mask, box, bounds),
                }
                for box in old_boxes
            ]
        width, height = (math.floor(plan["nominal_microns"] / value) for value in pitch)
        x0, y0, x1, y1 = common_area(bounds, capture)
        candidates = {"1": [], "2": []}
        grid_size = excluded = 0
        for y in range(y0, y1 - height + 1, height):
            for x in range(x0, x1 - width + 1, width):
                grid_size += 1
                box = [x, y, x + width, y + height]
                if case == old["case"] and any(
                    rectangles_overlap(box, old_box) for old_box in old_boxes
                ):
                    excluded += 1
                    continue
                labels = indexed_support(mask, box, bounds)
                for label in candidates:
                    fraction = labels.get(label, 0) / (width * height)
                    if fraction >= plan["minimum_class_fraction"]:
                        token = "|".join(["E264", case, *map(str, box)])
                        candidates[label].append(
                            {
                                "case": case,
                                "target_label": label,
                                "target_fraction": fraction,
                                "label_pixel_counts": labels,
                                "native_xyxy": box,
                                "rank": hashlib.sha256(token.encode()).hexdigest(),
                            }
                        )
        coverage[case].update(
            full_grid_footprints=grid_size,
            excluded_for_e261_overlap=excluded,
            qualifying_by_label={key: len(rows) for key, rows in candidates.items()},
            native_shape_hw=[height, width],
            actual_width_height_microns=[width * pitch[0], height * pitch[1]],
        )
        if all(candidates.values()):
            selected.extend(
                min(rows, key=lambda row: row["rank"]) for rows in candidates.values()
            )
        else:
            coverage[case]["exclusion"] = (
                "No balanced tumor and stroma pair met the purity gate"
            )
    if len(old_support) != 4:
        raise ValueError("Not all four E261 crop supports were audited")
    selected.sort(key=lambda row: row["rank"])
    for index, row in enumerate(selected):
        row["blind_key"] = f"patch_{index:02}"
    return {
        "plan_sha256": PLAN_SHA,
        "old_support": old_support,
        "coverage": coverage,
        "selected": selected,
    }


def prepare(plan, selection, cache, reference, output):
    from scripts.ml.prepare_e261_nbt_public_patches import (
        luminosity_standardize,
        normalize_one,
        read_rgb,
        to_lab,
    )

    target = to_lab(
        luminosity_standardize(read_rgb(check(reference, plan["reference_sha256"])))
    )
    patches = {}
    for field in manifest(plan):
        rows = [row for row in selection["selected"] if row["case"] == field["case"]]
        if not rows:
            continue
        path = cache / Path(field["source_rgb_path"]).name
        rgb = read_rgb(check(path, field["source_rgb_sha256"]))
        bounds = field["level_zero_capture_xyxy"]
        if rgb.shape != (bounds[3] - bounds[1], bounds[2] - bounds[0], 3):
            raise ValueError(
                "Decoded public RGB differs from the fixed capture geometry"
            )
        for row in rows:
            patch, n_different, _ = normalize_one(
                native_slice(rgb, row["native_xyxy"], bounds), target
            )
            if n_different:
                raise ValueError(
                    "The fixed E261 stain formula cross-check did not match"
                )
            patches[row["blind_key"]] = patch
    if len(patches) != len(selection["selected"]) or not patches:
        raise ValueError("The selected public pairs could not be prepared")
    with output.open("xb") as stream:
        np.savez(stream, **dict(sorted(patches.items())))


def score(checkpoint, blind_path, blind_sha):
    import tensorflow as tf

    from scripts.ml.smoke_e261_nbt_cpu import CLASSES, SIZE, build_classifier

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(261)
    tf.config.experimental.enable_op_determinism()
    with np.load(check(blind_path, blind_sha), allow_pickle=False) as patch_file:
        with tf.device("/CPU:0"):
            model = build_classifier(checkpoint)
            resize = tf.keras.layers.Resizing(SIZE, SIZE)
            chips = [resize(patch_file[key][None, ...])[0] for key in patch_file.files]
            input_batch = tf.keras.applications.mobilenet.preprocess_input(
                tf.cast(tf.stack(chips), tf.float32)
            )
            result = model(input_batch, training=False).numpy()
            repeated = model(input_batch, training=False).numpy()
        if (
            not np.isfinite(result).all()
            or not np.all((result >= 0) & (result <= 1))
            or not np.allclose(result.sum(axis=1), 1.0, atol=1e-6, rtol=0)
            or not np.array_equal(result, repeated)
        ):
            raise ValueError("Frozen CPU model did not give reproducible probabilities")
        return {
            "classes": CLASSES,
            "blind_input_sha256": blind_sha,
            "repeated_batch_outputs_bit_equal": True,
            "scores": dict(zip(patch_file.files, result.tolist(), strict=True)),
        }


def join(plan, selection, scored):
    if scored["classes"] != ["epithelium", "stroma", "adipocytes"]:
        raise ValueError("The frozen model class order changed")
    if set(scored["scores"]) != {row["blind_key"] for row in selection["selected"]}:
        raise ValueError("Blinded scores did not match the fixed candidate roster")
    receipt = load_json(
        ROOT / "e261-nbt-classifier-cpu-verification.json", E261_RECEIPT_SHA
    )
    previous = receipt["public_he_runtime"]["four_cpu_intra_op_threads"][
        "public_he_probabilities"
    ]
    old = [
        dict(region, probabilities=values)
        for region, values in zip(selection["old_support"], previous, strict=True)
    ]
    paired = {}
    for row in selection["selected"]:
        donor = paired.setdefault(row["case"], {})
        donor[row["target_label"]] = dict(
            row, probabilities=scored["scores"][row["blind_key"]]
        )
    differences = {}
    for case, regions in paired.items():
        differences[case] = (
            regions["1"]["probabilities"][0] - regions["2"]["probabilities"][0]
        )
    return {
        "coverage": selection["coverage"],
        "old_e261_crops": old,
        "new_pairs": paired,
        "tumor_minus_stroma_epithelium_probability_by_donor": differences,
        "median_donor_difference": statistics.median(differences.values())
        if differences
        else None,
        "stroma_saturation_threshold": plan["saturation_threshold"],
        "stroma_saturated_count": sum(
            row["2"]["probabilities"][0] >= plan["saturation_threshold"]
            for row in paired.values()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "prepare", "score", "join"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--blind-patches", type=Path)
    parser.add_argument("--blind-sha256")
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--scores-sha256")
    args = parser.parse_args()
    plan = load_json(ROOT / "e264-nbt-bcss-control-plan.json", PLAN_SHA)
    if args.stage == "score":
        write_json(
            args.out, score(args.checkpoint, args.blind_patches, args.blind_sha256)
        )
    elif args.stage == "select":
        write_json(args.out, select(plan, args.cache))
    else:
        selection = load_json(args.selection, args.selection_sha256)
        if selection["plan_sha256"] != PLAN_SHA:
            raise ValueError("The candidate roster differs from the prespecified plan")
        if args.stage == "prepare":
            prepare(plan, selection, args.cache, args.reference, args.out)
        else:
            results = load_json(args.scores, args.scores_sha256)
            if results["blind_input_sha256"] != args.blind_sha256:
                raise ValueError(
                    "The score artifact comes from different blinded inputs"
                )
            write_json(args.out, join(plan, selection, results))
    print(digest(args.out))


if __name__ == "__main__":
    main()
