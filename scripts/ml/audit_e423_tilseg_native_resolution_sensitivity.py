"""Measure paired TILseg sensitivity to a fixed synthetic fourfold resolution loss."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from scripts.ml import acquire_e420_project_native_he as private
from scripts.ml import audit_e415_tilseg_default_weights as e415
from scripts.ml import audit_e416_tilseg_native_components as release


REPORT = Path("outputs/mask-error-driven-loop-20261205")
LOCK_SHA = "1d2b249386acb61c2daae2600294ac5b00bdc12ff8fb4a2165865cd2674f8762"
PHASE = 4


def images_on_common_support(rgb, bounds):
    x, y, x1, y1 = bounds
    require = release.require
    require(
        rgb.shape == (y1 - y, x1 - x, 3) and rgb.dtype == np.uint8,
        "Input pixels do not match the retained source extent",
    )
    grid_x, grid_y = (
        PHASE * ((x + PHASE - 1) // PHASE),
        PHASE * ((y + PHASE - 1) // PHASE),
    )
    border_x, border_y = PHASE * (x1 // PHASE), PHASE * (y1 // PHASE)
    aligned = Image.fromarray(rgb[grid_y - y : border_y - y, grid_x - x : border_x - x])
    reduced = aligned.resize(
        (aligned.width // PHASE, aligned.height // PHASE), Image.Resampling.BOX
    )
    restored = reduced.resize(aligned.size, Image.Resampling.NEAREST)
    tile = release.EDGE
    start_x, start_y = (
        tile * ((grid_x + tile - 1) // tile),
        tile * ((grid_y + tile - 1) // tile),
    )
    end_x, end_y = tile * (border_x // tile), tile * (border_y // tile)
    require(start_x < end_x and start_y < end_y, "No shared complete 50px tiles")
    shared = start_x - grid_x, start_y - grid_y, end_x - grid_x, end_y - grid_y
    return aligned.crop(shared), restored.crop(shared), list(aligned.size)


def phase_fixture():
    yy, xx = np.indices((215, 217))
    rgb = np.stack(
        ((xx + 3) // 4 % 200, (yy + 7) // 4 % 200, (xx + 3) // 4 % 200),
        axis=-1,
    ).astype(np.uint8)
    bounds = (3, 7, 220, 222)
    native, degraded, aligned = images_on_common_support(rgb, bounds)
    release.require(
        native.size == (150, 150)
        and aligned == [216, 212]
        and np.array_equal(np.asarray(native), rgb[43:193, 47:197])
        and np.array_equal(np.asarray(native), np.asarray(degraded)),
        "Unaligned fixture did not preserve known global phase or cell membership",
    )


def native_registry(path, lock):
    registry = json.loads(
        private.read_private(path, lock["private_anchor_registry_sha256"], limit=30_000)
    )
    release.require(
        registry["experiment"] == "E418"
        and registry["source_manifest_sha256"] == lock["original_e418_manifest_sha256"]
        and {row["field_id"] for row in registry["fields"]}
        == set(lock["fixed_anchor_fields_and_complete_cell_counts"])
        and len(registry["fields"]) == 4,
        "Unexpected retained control-anchored scope",
    )
    return registry["fields"]


def release_model_weight_contract(args, lock):
    pins = lock["pins"]
    for dependency, key in (
        (release, "e416_preprocess_and_graph_worker"),
        (e415, "e415_h5_static_parser"),
        (private, "e420_private_file_and_png_checks"),
    ):
        release.pinned(Path(dependency.__file__), pins[key])
    release.pinned(
        REPORT / "e416-tilseg-native-components-lock.json", pins["e416_release_lock"]
    )
    source = private.read_private(
        args.author_source, pins["publisher_source_sha256"], limit=100_000
    )
    spec = lock["author_release"]
    release.require(
        release.git_blob(source) == spec["implement_py_git_blob_sha1"],
        "Released preprocessing source differs from the E416 fixture",
    )
    private.read_private(
        args.checkpoint, spec["e415_checkpoint_sha256"], digest_only=True
    )
    metadata, shapes, hashes = e415.hdf5_tensor_receipt(args.checkpoint)
    release.require(
        metadata["stored_weight_tensor_count"] == len(shapes) == len(hashes) == 36,
        "Static E415 parser did not verify the full weight topology",
    )
    refs = SimpleNamespace(
        e415_lock=REPORT / "e415-tilseg-default-weights-lock.json",
        e415_probe=REPORT / "e415-tilseg-default-weights-probe.json",
        e415_transport=REPORT / "e415-tilseg-default-weights-transport.json",
        e412_receipt=REPORT / "e412-tilseg-3cc-cpu.json",
        checkpoint=args.checkpoint,
    )
    proof = json.loads(
        release.pinned(refs.e415_probe, spec["e415_learned_probe_sha256"]).read_bytes()
    )
    tensor_digest = hashlib.sha256("".join(hashes).encode()).hexdigest()
    release.require(
        tensor_digest == proof["learned_tensor_digest_sha256"],
        "Statically parsed weight tensors differ from E415",
    )
    model, versions = release.load_model(refs, lock)
    return model, {
        "runtime": versions,
        "learned_weight_sha256": spec["e415_checkpoint_sha256"],
        "statically_verified_tensors": len(hashes),
        "learned_tensor_digest_sha256": tensor_digest,
        "e415_learned_synthetic_probe_reproduced": True,
    }


def readout(native_status, low_status, native_scores, low_scores):
    require = release.require
    require(
        native_status.shape == low_status.shape
        and native_scores.shape == low_scores.shape
        and native_scores.shape == (native_status.size, 3)
        and np.all(np.isin(native_status, (release.SCORED, release.BLANK)))
        and np.all(np.isin(low_status, (release.SCORED, release.BLANK))),
        "Paired complete-cell support differs",
    )
    nat = native_status == release.SCORED
    low = low_status == release.SCORED
    common = nat & low
    a = native_scores[common].astype(np.float64)
    b = low_scores[common].astype(np.float64)
    top_a, top_b = np.argmax(a, axis=1), np.argmax(b, axis=1)
    transitions = np.bincount(3 * top_a + top_b, minlength=9).reshape(3, 3)
    require(
        int(transitions.sum()) == int(common.sum()),
        "Raw top transition support changed",
    )
    result = {
        "complete_common_visible_cells": int(nat.size),
        "status_rows_native_columns_degraded_order_scored_blank": [
            [int(common.sum()), int((nat & ~low).sum())],
            [int((~nat & low).sum()), int((~nat & ~low).sum())],
        ],
        "native_top_rows_degraded_top_columns_common_scored": transitions.tolist(),
        "top_channel_changed": int((top_a != top_b).sum()),
        "top_channel_change_fraction": float(np.mean(top_a != top_b))
        if common.any()
        else None,
        "mean_native_probability_common_scored": None,
        "mean_degraded_probability_common_scored": None,
        "mean_signed_probability_delta_degraded_minus_native": None,
        "mean_absolute_probability_delta": None,
        "mean_total_variation_distance": None,
    }
    if common.any():
        delta = b - a
        result.update(
            mean_native_probability_common_scored=a.mean(axis=0).tolist(),
            mean_degraded_probability_common_scored=b.mean(axis=0).tolist(),
            mean_signed_probability_delta_degraded_minus_native=delta.mean(
                axis=0
            ).tolist(),
            mean_absolute_probability_delta=np.abs(delta).mean(axis=0).tolist(),
            mean_total_variation_distance=float(np.abs(delta).sum(axis=1).mean() / 2),
        )
    return result


def compare_anchor(row, count, predict):
    present = private.read_private(
        Path(row["l0_anchor_path"]), row["l0_anchor_sha256"], limit=1_000_000
    )
    bounds = row["historical_l0_anchor_xyxy"]
    release.require(
        all(0.24 <= pitch <= 0.26 for pitch in row["native_pitch_um_xy"]),
        "Native control anchor physical scale is out of the locked range",
    )
    extent = (bounds[2] - bounds[0], bounds[3] - bounds[1])
    release.require(extent == (512, 512), "Unexpected original retained anchor extent")
    rgb = private.decode_png(present, extent)
    native, degraded, aligned = images_on_common_support(rgb, bounds)
    nat_status, nat_scores = release.tile_forward(native, predict)
    low_status, low_scores = release.tile_forward(degraded, predict)
    pair = (
        nat_status.ravel(),
        low_status.ravel(),
        nat_scores.reshape(-1, 3),
        low_scores.reshape(-1, 3),
    )
    release.require(
        nat_status.size == count, "Exact locked global 50px anchor-cell count changed"
    )
    digest = hashlib.sha256()
    for arm in pair:
        digest.update(arm.tobytes(order="C"))
    return pair, {
        "field_id": row["field_id"],
        "native_pitch_um_xy": row["native_pitch_um_xy"],
        "native_anchor_extent_px": list(extent),
        "aligned_l0_support_extent_px": aligned,
        "paired_status_and_probability_arrays_sha256": digest.hexdigest(),
        **readout(*pair),
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "anchor-registry", "author-source", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads(release.pinned(args.lock, LOCK_SHA).read_bytes())
    private.private_directory(args.output.parent)
    anchors = native_registry(args.anchor_registry, lock)
    phase_fixture()
    model, provenance = release_model_weight_contract(args, lock)
    pairs, results = [], []
    for row in sorted(anchors, key=lambda anchor: anchor["field_id"]):
        pair, result = compare_anchor(
            row,
            lock["fixed_anchor_fields_and_complete_cell_counts"][row["field_id"]],
            lambda data: model(data, training=False).numpy(),
        )
        pairs.append(pair)
        results.append(result)
    pooled = readout(*(np.concatenate(column) for column in zip(*pairs, strict=True)))
    release.require(
        pooled["complete_common_visible_cells"] == 342,
        "Combined exact visible support changed",
    )
    private.write_private(
        args.output,
        private.encoded(
            {
                "experiment": "E423",
                "source_lock_sha256": LOCK_SHA,
                "worker_sha256": release.sha(Path(__file__)),
                "geometry_fixture_passed": True,
                "release_provenance": provenance,
                "class_order": list(release.CLASSES),
                "native_fields_or_anchors_scored": 4,
                "anchors": results,
                "cell_weighted_pooled": pooled,
            }
        ),
    )


if __name__ == "__main__":
    main()
