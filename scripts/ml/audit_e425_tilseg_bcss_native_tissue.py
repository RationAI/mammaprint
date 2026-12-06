"""Audit TILseg's broad channels on the four exact native BCSS fields."""

import argparse
import hashlib
import json
import os
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from scripts.ml import acquire_e420_project_native_he as private
from scripts.ml import audit_e415_tilseg_default_weights as e415
from scripts.ml import audit_e416_tilseg_native_components as release
from scripts.ml import e264_nbt_bcss_controls as e264


REPORT = Path("outputs/mask-error-driven-loop-20261205")
SOURCE = REPORT / "bcss-vessel-check"
LOCK_SHA = "72b85704b9d65405deca37d0ab47e747eec9ce33badb36536971ee1b248f718d"
EDGE = 50
REQUIRE = release.require


def load(path, sha):
    return json.loads(release.pinned(path, sha).read_bytes())


def binding(lock, args):
    pins = lock["pins"]
    for dependency, key in (
        (e264, "e264_worker"),
        (release, "e416_preprocess_worker"),
        (e415, "e415_h5_static_parser"),
        (private, "e420_private_checks"),
    ):
        release.pinned(Path(dependency.__file__), pins[key])
    geometry = load(SOURCE / "geometry-preflight.json", pins["e72_geometry"])
    manifest = load(SOURCE / "score-ready-manifest.json", pins["e72_manifest"])
    check = load(SOURCE / "verified-sampling.json", pins["e72_reference_registration"])
    old = load(REPORT / "e264-nbt-bcss-control-plan.json", pins["e264_plan"])
    e264_selection = json.loads(
        private.read_private(
            args.e264_selection, pins["e264_exact_selected_cores"], limit=60_000
        )
    )
    REQUIRE(
        manifest["geometry_preflight_sha256"] == pins["e72_geometry"]
        and check["score_ready_manifest_sha256"] == pins["e72_manifest"]
        and len(check["fields"]) == len(manifest["fields"]) == 4
        and [row["case"] for row in check["fields"]]
        == [row["case"] for row in manifest["fields"]]
        and all(
            row["native_label_points"] == 256
            and row["native_label_disagreements"] == 0
            and row["weighted_rgb_points"] == 32
            and row["weighted_rgb_max_absolute_error"] == 0
            for row in check["fields"]
        )
        and e264_selection == e264.select(old, args.cache)
        and len(e264_selection["selected"]) == 2,
        "Original E72 registration or E264 exact blinded selection changed",
    )
    return geometry["review_cases"], manifest["fields"], e264_selection["selected"]


def graph(args, lock):
    spec = lock["author_release"]
    source = private.read_private(
        args.author_source, lock["pins"]["publisher_source_sha256"], limit=100_000
    )
    REQUIRE(
        release.git_blob(source) == spec["implement_py_git_blob_sha1"],
        "Released preprocessing source changed",
    )
    private.read_private(
        args.checkpoint, spec["e415_checkpoint_sha256"], digest_only=True
    )
    metadata, shapes, hashes = e415.hdf5_tensor_receipt(args.checkpoint)
    refs = SimpleNamespace(
        e415_lock=REPORT / "e415-tilseg-default-weights-lock.json",
        e415_probe=REPORT / "e415-tilseg-default-weights-probe.json",
        e415_transport=REPORT / "e415-tilseg-default-weights-transport.json",
        e412_receipt=REPORT / "e412-tilseg-3cc-cpu.json",
        checkpoint=args.checkpoint,
    )
    proof = load(refs.e415_probe, spec["e415_learned_probe_sha256"])
    tensor_digest = hashlib.sha256("".join(hashes).encode()).hexdigest()
    REQUIRE(
        len(hashes) == len(shapes) == metadata["stored_weight_tensor_count"] == 36
        and tensor_digest == proof["learned_tensor_digest_sha256"],
        "Existing author checkpoint identity or static tensor parser changed",
    )
    model, versions = release.load_model(refs, lock)
    return model, {
        "runtime": versions,
        "learned_weight_sha256": spec["e415_checkpoint_sha256"],
        "learned_tensor_digest_sha256": tensor_digest,
        "verified_weight_tensors": len(hashes),
        "e415_learned_output_reproduced_on_four_threads": True,
    }


def registered_pixels(cache, record, geom):
    mask_path = cache / Path(record["source_mask_path"]).name
    rgb_path = cache / Path(record["source_rgb_path"]).name
    capture = record["level_zero_capture_xyxy"]
    mask_box = geom["mask_native_bounds_xyxy"]
    pitch = record["native_um_per_pixel"]
    REQUIRE(
        list(capture) == geom["context_native_capture_xyxy"]
        and pitch == geom["native_um_per_pixel"]
        and all(0.24 <= px <= 0.26 for px in pitch)
        and geom["mask_sha256"] == record["source_mask_sha256"],
        "Original E72 image/mask registration changed",
    )
    meta = json.loads(
        private.read_private(
            cache / Path(geom["slide_metadata_path"]).name,
            geom["slide_metadata_sha256"],
            limit=20_000,
        )
    )
    REQUIRE(
        all(
            abs(meta[f"mm_{axis}"] * 1000 - scale) <= 1e-10
            for axis, scale in zip("xy", pitch, strict=True)
        )
        and capture[2] <= meta["sizeX"]
        and capture[3] <= meta["sizeY"],
        "Pinned DSA native pitch or source extents changed",
    )
    rgb = private.decode_png(
        private.read_private(
            rgb_path, record["source_rgb_sha256"], limit=record["source_rgb_size_bytes"]
        ),
        (capture[2] - capture[0], capture[3] - capture[1]),
    )
    points = json.loads(
        private.read_private(
            cache / f"pointcheck-{record['case']}.json",
            record["source_point_check_sha256"],
            limit=20_000,
        )
    )
    REQUIRE(
        len(points) == 3
        and all(
            np.array_equal(
                rgb[point["y"] - capture[1], point["x"] - capture[0]], point["rgb"]
            )
            for point in points
        ),
        "Cached RGB disagrees with the original independently requested native point values",
    )
    raw = private.read_private(mask_path, record["source_mask_sha256"], limit=1_000_000)
    with Image.open(BytesIO(raw), formats=["PNG"]) as source:
        REQUIRE(source.mode == "I;16", "Original indexed grayscale format changed")
        labels = np.asarray(source)
    REQUIRE(
        labels.shape == (mask_box[3] - mask_box[1], mask_box[2] - mask_box[0])
        and int(labels.max()) <= 21,
        "Original source index geometry changed",
    )
    return rgb, capture, labels, mask_box


def global_grid(capture, mask_box):
    x, y, x1, y1 = e264.common_area(capture, mask_box)
    return (
        EDGE * ((x + EDGE - 1) // EDGE),
        EDGE * ((y + EDGE - 1) // EDGE),
        EDGE * (x1 // EDGE),
        EDGE * (y1 // EDGE),
    )


def tile_labels(mask, mask_bounds, grid, threshold):
    x, y, x1, y1 = grid
    nx, ny = (x1 - x) // EDGE, (y1 - y) // EDGE
    tiles = e264.native_slice(mask, grid, mask_bounds).reshape(ny, EDGE, nx, EDGE)
    tumor, stroma = (np.sum(tiles == i, axis=(1, 3)).T for i in (1, 2))
    empty = np.all(tiles == 0, axis=(1, 3)).T
    REQUIRE(
        not np.any((tumor >= threshold) & (stroma >= threshold)),
        "Overlapping source classes",
    )
    labels = (tumor >= threshold).astype(np.uint8) + 2 * (stroma >= threshold).astype(
        np.uint8
    )
    return labels, empty


def summarize(status, probabilities, target):
    REQUIRE(
        status.shape == target.shape
        and probabilities.shape == (*target.shape, 3)
        and np.all(np.isin(status, (release.SCORED, release.BLANK))),
        "Author inference did not cover the exact complete-cell grid",
    )
    scored = status == release.SCORED
    class_stats = {}
    for kind, title in ((0, "mixed_or_other"), (1, "tumor"), (2, "stroma")):
        eligible = target == kind
        values = probabilities[eligible & scored].astype(np.float64)
        total = int(eligible.sum())
        stat = {
            "complete": total,
            "scoreable": len(values),
            "blank": total - len(values),
        }
        if kind != 0:
            REQUIRE(len(values) > 0, "A prespecified source label has no scored cells")
            stat["mean_raw_probability"] = values.mean(axis=0).tolist()
            stat["top_channel_counts"] = np.bincount(
                np.argmax(values, axis=1), minlength=3
            ).tolist()
        class_stats[title] = stat
    shift = np.asarray(class_stats["tumor"]["mean_raw_probability"]) - np.asarray(
        class_stats["stroma"]["mean_raw_probability"]
    )
    return {
        "by_source_annotation": class_stats,
        "tumor_minus_stroma_mean": shift.tolist(),
    }


def nested_readout(cores, grid, target, status, scores):
    core_support = {}
    for row in cores:
        x, y, x1, y1 = global_grid(row["native_xyxy"], grid)
        base_x, base_y = grid[:2]
        slc = (
            slice((x - base_x) // EDGE, (x1 - base_x) // EDGE),
            slice((y - base_y) // EDGE, (y1 - base_y) // EDGE),
        )
        code = int(row["target_label"])
        expected = 81 if code == 1 else 90
        REQUIRE(
            target[slc].size == expected and np.all(target[slc] == code),
            "E264's original complete high-purity cells changed on the global lattice",
        )
        core_support[code] = (status[slc], scores[slc], target[slc])
    arrays = (
        np.concatenate(
            [
                core_support[i][j].reshape(-1, 3)
                if j == 1
                else core_support[i][j].ravel()
                for i in (1, 2)
            ]
        )
        for j in range(3)
    )
    return {
        "scope": "Nested prespecified E264 same-case paired 519 px crops, 50 px cell probabilities reused exactly",
        **summarize(*arrays),
    }


def run_field(idx, record, geom, lock, args, model, selected):
    key = f"V{idx:02}"
    support = lock["frozen_case_support_before_scoring"][key]
    rgb, capture, mask, mask_box = registered_pixels(args.cache, record, geom)
    REQUIRE(
        [capture[2] - capture[0], capture[3] - capture[1]]
        == support["e72_capture_extent_xy"],
        "Original E72 native raster changed",
    )
    grid = global_grid(capture, mask_box)
    threshold = lock["predeclared_tiling"]["minimum_target_label_pixels"]
    labels, source_zero = tile_labels(mask, mask_box, grid, threshold)
    minimum = lock["predeclared_tiling"]["minimum_complete_cells_each_class_per_case"]
    REQUIRE(
        labels.size == support["complete"]
        and int((labels == 1).sum()) == support["tumor"] >= minimum
        and int((labels == 2).sum()) == support["stroma"] >= minimum,
        "Prespecified complete and high-purity support changed",
    )
    native = Image.fromarray(e264.native_slice(rgb, grid, capture))
    del rgb, mask
    status, probabilities = release.tile_forward(
        native, lambda batch: model(batch, training=False).numpy()
    )
    results = summarize(status, probabilities, labels)
    results["mixed_source_zero_only_cells"] = int(source_zero.sum())
    results["source_zero_only_blank_cells"] = int(
        np.sum(source_zero & (status == release.BLANK))
    )
    result = {
        "field_id": key,
        "pitch_um_xy": record["native_um_per_pixel"],
        "source_native_extent_px": support["e72_capture_extent_xy"],
        "complete_grid_shape_xy": list(labels.shape),
        "three_original_independent_DSA_native_RGB_points_reverified": True,
        **results,
    }
    digest = hashlib.sha256()
    for array in (status, probabilities, labels):
        digest.update(array.tobytes(order="C"))
    result["exact_status_probability_label_support_sha256"] = digest.hexdigest()
    nested = [row for row in selected if row["case"] == record["case"]]
    if nested:
        REQUIRE(
            key == lock["frozen_nested_e264_support_before_scoring"]["case"],
            "Nested E264 case changed",
        )
        result["nested_e264_case_only"] = nested_readout(
            nested, grid, labels, status, probabilities
        )
    return result


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "cache",
        "e264-selection",
        "checkpoint",
        "author-source",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    private.private_directory(args.output.parent)
    lock = load(args.lock, LOCK_SHA)
    geometry, source, selected = binding(lock, args)
    model, provenance = graph(args, lock)
    fields = []
    for idx, record in enumerate(source, 1):
        field = run_field(
            idx, record, geometry[record["case"]], lock, args, model, selected
        )
        fields.append(field)
        print(f"Finished {field['field_id']} complete native grid", flush=True)
    REQUIRE(
        sum("nested_e264_case_only" in field for field in fields) == 1,
        "The original nested E264 pair was not rejoined once",
    )
    private.write_private(
        args.output,
        private.encoded(
            {
                "experiment": "E425",
                "protocol_lock_sha256": LOCK_SHA,
                "worker_sha256": release.sha(Path(__file__)),
                "release_provenance": provenance,
                "model_raw_channel_order": list(release.CLASSES),
                "fields": fields,
                "scope": "Four fixed public BCSS native fields and one nested preregistered E264 case comparison",
            }
        ),
    )


if __name__ == "__main__":
    main()
