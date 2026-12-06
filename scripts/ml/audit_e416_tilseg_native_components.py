"""Preflight and report exact native tumor-label support for TILseg 3CC tiles."""

import argparse
import ast
import gc
import hashlib
import importlib.metadata
import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image


LOCK_SHA = "70b5a388bc460863e169669a951b9bd27901e9cc8f0822d2af600e9f8e7a02a4"
CASES = ("ID0002", "ID0004", "ID0005", "ID0006")
NATIVE_DIMS = (4096, 3286)
EDGE = 50
SIDE = 48
AUTHOR_BATCH = 64
SCORED, BLANK, RIGHT, BOTTOM, CORNER = range(5)
STATUS = (
    "scored",
    "blank_complete",
    "partial_right",
    "partial_bottom",
    "partial_corner",
)
CLASSES = ("broad_epithelium", "other", "pooled_stroma")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned(path, digest, *, private=False):
    require(
        not path.is_symlink()
        and (not private or path.stat().st_mode & 0o077 == 0)
        and sha(path) == digest,
        f"Input identity changed for {path.name}",
    )
    return path


def write(path, value):
    with path.open("x") as output:
        output.write(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def blank(resized):
    white = int(np.all(resized > 230, axis=2).sum())
    return 10 * white > 9 * resized.shape[0] * resized.shape[1]


def layout(dims, edge=EDGE):
    width, height = dims
    nx, rx = divmod(width, edge)
    ny, ry = divmod(height, edge)
    status = np.full((nx + bool(rx), ny + bool(ry)), BLANK, dtype=np.uint8)
    if rx:
        status[nx:, :ny] = RIGHT
    if ry:
        status[:nx, ny:] = BOTTOM
    if rx and ry:
        status[nx, ny] = CORNER
    widths = (
        np.minimum(np.arange(status.shape[0]) * edge + edge, width)
        - np.arange(status.shape[0]) * edge
    )
    heights = (
        np.minimum(np.arange(status.shape[1]) * edge + edge, height)
        - np.arange(status.shape[1]) * edge
    )
    return nx, ny, status, widths[:, None] * heights[None, :]


def tile_forward(image, predict, *, batch_size=AUTHOR_BATCH):
    """Use exactly the complete author grid and keep three raw softmax outputs."""
    require(image.mode == "RGB", "Author RGB field must not be reoriented or recoded")
    nx, ny, status, _ = layout(image.size)
    scores = np.full((*status.shape, 3), np.nan, dtype=np.float32)
    batch, positions = [], []

    def flush():
        xx, yy = zip(*positions, strict=True)
        inputs = np.stack(batch).astype(np.float32) / np.float32(255)
        result = np.asarray(predict(inputs))
        require(
            result.dtype == np.float32
            and result.shape == (len(batch), 3)
            and np.all(np.isfinite(result) & (result >= 0) & (result <= 1))
            and float(np.max(np.abs(result.sum(axis=1) - 1))) <= 2e-6,
            "Unexpected pre-cleanup 3CC softmax",
        )
        scores[xx, yy] = result
        status[xx, yy] = SCORED
        batch.clear()
        positions.clear()

    for ix in range(nx):
        for iy in range(ny):
            x, y = EDGE * ix, EDGE * iy
            sample = np.asarray(
                image.crop((x, y, x + EDGE, y + EDGE)).resize((SIDE, SIDE))
            )
            if not blank(sample):
                batch.append(sample)
                positions.append((ix, iy))
                if len(batch) == batch_size:
                    flush()
    if batch:
        flush()
    return status, scores


def pixel_overlap(labels, source_components, counts_expected, *, edge=EDGE):
    """Exactly assign native whole pixel area by tile and component without resampling."""
    _, _, _, tile_cells = layout(labels.shape[::-1], edge=edge)
    tile_n = tile_cells.size
    n_select = len(source_components)
    n_labels = int(labels.max())
    require(
        len(set(source_components)) == n_select
        and all(0 < index <= n_labels for index in source_components),
        "Invalid native component keys",
    )
    lookup = np.zeros(n_labels + 1, dtype=np.int64)
    lookup[source_components] = np.arange(1, n_select + 1)
    yy, xx = np.nonzero(labels)
    nx_tile, ny_tile = tile_cells.shape
    tile = (xx // edge) * ny_tile + (yy // edge)
    selected = lookup[labels[yy, xx]]
    unique = np.bincount(
        tile * (n_select + 1) + selected, minlength=tile_n * (n_select + 1)
    ).reshape(tile_n, n_select + 1)
    whole = unique.sum(axis=1).reshape(nx_tile, ny_tile)
    require(
        np.array_equal(unique[:, 1:].sum(axis=0), counts_expected)
        and int(whole.sum()) == len(xx)
        and np.all(whole <= tile_cells),
        "Native component or author-area crosswalk did not conserve area",
    )
    return whole, unique[:, 1:]


def stats_for(weights, status, scores, full_author_tile):
    positive = weights > 0
    scored = (status == SCORED) & positive
    total = int(weights.sum())
    n_scored = int(weights[scored].sum())
    hard = np.argmax(scores[scored], axis=1)
    grouped = {
        name: int(weights[status == index].sum()) for index, name in enumerate(STATUS)
    }
    require(
        sum(grouped.values()) == total and grouped["scored"] == n_scored,
        "Status areas do not partition native label support",
    )
    require(
        np.isfinite(scores[scored]).all(),
        "Scored native tile lacks valid continuous output",
    )
    cls = {
        kind: int(weights[scored][hard == index].sum())
        for index, kind in enumerate(CLASSES)
    }
    return {
        "native_area_cells": total,
        "native_area_by_tile_status_cells": grouped,
        "tile_count_with_positive_reference": int(positive.sum()),
        "scored_tile_count_with_positive_reference": int(scored.sum()),
        "scored_author_area_tile_context_cells": {
            "wholly_author_positive_tile": int(
                weights[scored & full_author_tile].sum()
            ),
            "mixed_author_positive_unclassified_tile": int(
                weights[scored & ~full_author_tile].sum()
            ),
        },
        "weighted_broad_epithelium_mean": float(
            np.dot(weights[scored], scores[scored, 0].astype(np.float64)) / n_scored
        )
        if n_scored
        else None,
        "raw_argmax_native_positive_area_cells": cls,
        "raw_argmax_native_positive_area_fractions_when_scored": {
            kind: v / n_scored for kind, v in cls.items()
        }
        if n_scored
        else None,
    }


def field_readout(native_mask, reference, status, scores):
    from scipy import ndimage

    labels, _ = ndimage.label(native_mask, structure=np.ones((3, 3), dtype=np.int8))
    records = reference["component_reference_arrays"]
    component_ids = [r["native_component_label"] for r in records]
    counts = [r["native_component_positive_cells"] for r in records]
    whole, crosswalk = pixel_overlap(labels, component_ids, counts)
    _, _, expected, tile_cells = layout(native_mask.shape[::-1])
    require(
        status.shape == expected.shape == whole.shape
        and scores.shape == (*status.shape, 3),
        "Mismatched native tile geometry",
    )
    require(
        np.all(
            ((expected == BLANK) & ((status == BLANK) | (status == SCORED)))
            | ((expected != BLANK) & (status == expected))
        )
        and np.isfinite(scores[status == SCORED]).all()
        and np.isnan(scores[status != SCORED]).all(),
        "Ineligible tile was scored or padding was invented",
    )
    flattened = status.ravel()
    probabilities = scores.reshape(-1, 3)
    full_author = whole.ravel() == EDGE**2
    selected = crosswalk.sum(axis=1)
    selected_summary = stats_for(selected, flattened, probabilities, full_author)
    all_summary = stats_for(whole.ravel(), flattened, probabilities, full_author)
    component_stats = [
        {
            "native_component_label": label,
            **stats_for(crosswalk[:, ix], flattened, probabilities, full_author),
        }
        for ix, label in enumerate(component_ids)
    ]
    scored_counts = [
        x["native_area_by_tile_status_cells"]["scored"] for x in component_stats
    ]
    n_full = sum(n == cell_n for n, cell_n in zip(scored_counts, counts, strict=True))
    n_nonzero = sum(n > 0 for n in scored_counts)
    require(
        sum(scored_counts)
        == selected_summary["native_area_by_tile_status_cells"]["scored"],
        "Pooled component score support does not conserve cells",
    )
    require(
        int((tile_cells - whole).sum()) + all_summary["native_area_cells"]
        == native_mask.size,
        "Field total area differs",
    )
    return (
        {
            "all_native_area_cells": native_mask.size,
            "tile_grid_xy_ceiling_dimensions": list(status.shape),
            "tile_counts_by_status": {
                name: int((status == index).sum()) for index, name in enumerate(STATUS)
            },
            "total_native_area_by_tile_status_cells": {
                name: int(tile_cells[status == index].sum())
                for index, name in enumerate(STATUS)
            },
            "unclassified_area_coverage_only_cells": {
                name: int((tile_cells - whole)[status == index].sum())
                for index, name in enumerate(STATUS)
            },
            "all_author_positive": all_summary,
            "e407_complete_components_selected": selected_summary,
            "other_author_positive_not_in_e407_complete_selection": stats_for(
                whole.ravel() - selected, flattened, probabilities, full_author
            ),
            "components_total": len(records),
            "components_fully_scored": n_full,
            "components_partially_scored": n_nonzero - n_full,
            "components_unscored": len(records) - n_nonzero,
        },
        component_stats,
        whole,
    )


def author_fixture(source, scratch, approved_blob):
    require(
        git_blob(source.read_bytes()) == approved_blob, "Author fixture source changed"
    )
    tree = ast.parse(source.read_bytes(), str(source))
    wanted = {
        "goodTile",
        "makeClassMatrixForOneFile",
        "mostCommon",
        "cleanMatrixClasses",
    }
    definitions = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    require({n.name for n in definitions} == wanted, "Missing pinned author functions")
    yy, xx = np.indices((102, 151), dtype=np.uint16)
    pixels = np.stack((30 + xx, 50 + yy, (xx * 7) % 256), axis=-1).astype(np.uint8)
    pixels[:50, :50] = 255
    pixels[50:100, 100:150] = 230
    input_image = Image.fromarray(pixels)
    author_batches = []
    adapter_batches = []

    def factory(batches):
        def fake(batch, verbose=0):
            require(
                batch.shape[1:] == (48, 48, 3)
                and batch.dtype == np.float32
                and verbose == 0,
                "Author input contract changed",
            )
            start = sum(len(x) for x in batches)
            batches.append(batch.copy())
            return np.eye(3, dtype=np.float32)[np.arange(start, start + len(batch)) % 3]

        return fake

    fit = factory(author_batches)
    names = {
        "np": np,
        "gc": gc,
        "time": time,
        "PIL": SimpleNamespace(Image=Image),
        "utils": SimpleNamespace(
            img_to_array=lambda im: np.asarray(im, dtype=np.float32)
        ),
        "model1": SimpleNamespace(predict=fit),
        "dx": EDGE,
        "dy": EDGE,
    }
    exec(
        compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"),
        names,
    )
    private = scratch / "synthetic-author-comparison.png"
    input_image.save(private)
    author, _ = names["makeClassMatrixForOneFile"](private, batch_size=2)
    status, scores = tile_forward(input_image, factory(adapter_batches), batch_size=2)
    nx, ny, _, _ = layout(input_image.size)
    expected = np.full(status.shape, -1, dtype=int)
    expected[status == SCORED] = scores[status == SCORED].argmax(axis=1)
    require(
        np.array_equal(expected[:nx, :ny], author[:nx, :ny])
        and np.all(author[status >= RIGHT] == 0)
        and np.isnan(scores[status >= RIGHT]).all(),
        "Publisher matrix or partial handling changed",
    )
    require(
        len(author_batches) == len(adapter_batches)
        and all(
            np.array_equal(x, y)
            for x, y in zip(author_batches, adapter_batches, strict=True)
        ),
        "Packed model RGB or batch order differs",
    )
    near = np.full((48, 48, 3), 230, dtype=np.uint8)
    near.reshape(-1, 3)[:2073] = 231
    require(
        not blank(near) and names["goodTile"](Image.fromarray(near)),
        "Strict blank count lower fixture failed",
    )
    near.reshape(-1, 3)[2073] = 231
    require(
        blank(near) and not names["goodTile"](Image.fromarray(near)),
        "Strict blank count upper fixture failed",
    )
    legacy = np.ones((3, 4), dtype=int)
    legacy[0, 0], legacy[1, 2] = 2, 2
    require(
        names["cleanMatrixClasses"](legacy)[0, 0] == 1 and legacy[1, 2] == 2,
        "Historical cleanup first-iteration behavior changed",
    )


def geometry_fixture():
    labels = np.zeros((5, 7), dtype=int)
    labels[0:2, 1:3] = 2
    labels[2:5, 5:7] = 1
    labels[4, 0] = 3
    masks, comp = pixel_overlap(labels, [1, 2], [6, 4], edge=2)
    pure = Counter()
    for (yy, xx), label in np.ndenumerate(labels):
        if label:
            pure[(xx // 2, yy // 2, int(label))] += 1
    _, _, state, area = layout((7, 5), edge=2)
    for ix, iy in np.ndindex(state.shape):
        assert masks[ix, iy] == sum(pure[(ix, iy, cls)] for cls in (1, 2, 3))
        assert comp[ix * state.shape[1] + iy].tolist() == [
            pure[(ix, iy, 1)],
            pure[(ix, iy, 2)],
        ]
    require(
        int(area.sum()) == 35
        and int(area[state >= RIGHT].sum()) == 11
        and [int(masks[state == k].sum()) for k in (RIGHT, BOTTOM, CORNER)]
        == [2, 2, 1],
        "Independent drop strips fixture failed",
    )
    p = np.full((*state.shape, 3), np.nan, dtype=np.float32)
    state[0, 0], state[1, 0] = SCORED, SCORED
    p[0, 0] = [0.6, 0.3, 0.1]
    p[1, 0] = [0.1, 0.3, 0.6]
    result = stats_for(comp[:, 1], state.ravel(), p.reshape(-1, 3), masks.ravel() == 4)
    require(
        abs(result["weighted_broad_epithelium_mean"] - 0.35) < 1e-7
        and result["raw_argmax_native_positive_area_cells"]
        == dict(zip(CLASSES, (2, 0, 2), strict=True)),
        "Area-weighted synthetic output differs",
    )


def preflight(args, lock):
    refs = lock["input_pins"]
    result = json.loads(
        pinned(args.e407_result, refs["e407_result_sha256"]).read_bytes()
    )
    cases = {}
    for case in CASES:
        local = pinned(
            args.e407_geometry / f"{case}.json",
            refs["e407_geometry_manifest_sha256"][case],
            private=True,
        )
        manifest = json.loads(local.read_bytes())
        records = manifest["component_reference_arrays"]
        old = result["cases"][case]["complete_in_fixed_core_deduplicated"]
        require(
            manifest["case"] == case
            and len(records) == old["components"]
            and sum(r["native_component_positive_cells"] for r in records)
            == old["native_cells"],
            "E407 metadata labels/area changed",
        )
        cases[case] = old["components"]
    require(sum(cases.values()) == 433, "Unplanned native component count")
    with tempfile.TemporaryDirectory() as root:
        author_fixture(
            args.author_source,
            Path(root),
            lock["author_release"]["implement_py_git_blob_sha1"],
        )
    geometry_fixture()
    nx, ny, status, area = layout(NATIVE_DIMS)
    return {
        "experiment": "E416",
        "stage": "preflight_only",
        "lock_sha256": LOCK_SHA,
        "worker_sha256": sha(Path(__file__)),
        "pillow_fixture_version": importlib.metadata.version("pillow"),
        "source_pitch_nominal_um": 0.254,
        "source_tile_nominal_side_um": 12.7,
        "discovery_tile_nominal_side_um": 12.625,
        "complete_grid_xy": [nx, ny],
        "complete_candidate_tiles_per_field_before_blank": nx * ny,
        "complete_candidate_tiles_four_fields_before_blank": nx * ny * len(cases),
        "ceiling_grid_xy": list(status.shape),
        "native_area_cells_in_partial_right_bottom_corner": {
            STATUS[i]: int(area[status == i].sum()) for i in (RIGHT, BOTTOM, CORNER)
        },
        "native_area_reference_components_by_case": cases,
        "rgb_case_pixels_masks_weights_and_learned_model_opened": False,
        "exact_author_gc_and_ast_tile_fixture_parity": True,
        "exact_native_component_direction_and_dropped_area_fixture": True,
        "historical_cleanup_excluded_and_first_iteration_behavior_verified": True,
    }


def load_model(args, lock):
    spec = lock["author_release"]
    release = json.loads(
        pinned(args.e415_lock, spec["e415_protocol_sha256"]).read_bytes()
    )
    proof = json.loads(
        pinned(args.e415_probe, spec["e415_learned_probe_sha256"]).read_bytes()
    )
    transport = json.loads(
        pinned(args.e415_transport, spec["e415_transport_sha256"]).read_bytes()
    )
    baseline = json.loads(
        pinned(args.e412_receipt, spec["e412_cpu_receipt_sha256"]).read_bytes()
    )
    checkpoint = pinned(args.checkpoint, spec["e415_checkpoint_sha256"], private=True)
    require(
        proof["lock_sha256"] == spec["e415_protocol_sha256"]
        and proof["topology_only_complete_tensor_parity"]
        and proof["case_pixels_or_labels_opened"] is False
        and proof["learned_weight_tensors_changed"] == 36
        and proof["weight_sha256"]
        == transport["sha256"]
        == spec["e415_checkpoint_sha256"]
        and proof["git_blob_sha1"]
        == transport["git_blob_sha1"]
        == spec["discovery_checkpoint_git_blob_sha1"]
        and release["source"]["author_commit"] == spec["commit"]
        and checkpoint.stat().st_size == spec["discovery_checkpoint_bytes"],
        "Exact E415 weight load, transport and release receipts required",
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(4122026)
    versions = {
        n: importlib.metadata.version(n)
        for n in ("tensorflow", "keras", "h5py", "pillow")
    }
    require(
        versions == baseline["runtime_check"]["runtime"],
        "Cannot change the audited E415 CPU runtime",
    )
    cnn = tf.keras.applications.VGG19(
        include_top=False, weights=None, input_shape=(SIDE, SIDE, 3)
    )
    model = tf.keras.Sequential(
        [
            cnn,
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(1024, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(3, activation="softmax"),
        ]
    )
    require(
        model.count_params() == 20552771 and len(model.weights) == 36,
        "Exact topology changed",
    )
    model.load_weights(checkpoint)
    tensor_sha = []
    for arr in model.weights:
        data = np.asarray(arr)
        require(
            data.dtype == np.float32 and np.isfinite(data).all(),
            "Loaded weight tensor changed dtype or became nonfinite",
        )
        tensor_sha.append(
            hashlib.sha256(data.astype("<f4", copy=False).tobytes()).hexdigest()
        )
    require(
        hashlib.sha256("".join(tensor_sha).encode()).hexdigest()
        == proof["learned_tensor_digest_sha256"],
        "Actual loaded weights differ from E415",
    )
    yy, xx = np.indices((SIDE, SIDE), dtype=np.uint16)
    fixture = np.stack(
        ((7 * xx) % 256, (11 * yy) % 256, (3 * xx + 5 * yy) % 256), axis=-1
    )
    batch = np.stack((fixture, fixture[::-1, ::-1])).astype(np.float32) / np.float32(
        255
    )
    score = model(batch, training=False).numpy()
    require(
        hashlib.sha256(score.tobytes()).hexdigest()
        == proof["learned_synthetic_output_sha256"],
        "E415 learned probe no longer reproduces exactly",
    )
    return model, versions


def provenance(args, lock):
    spec = lock["input_pins"]
    operator = json.loads(
        pinned(
            args.operator_join, spec["e399_operator_sha256"], private=True
        ).read_bytes()
    )
    original = json.loads(
        pinned(args.e399_verification, spec["e399_verification_sha256"]).read_bytes()
    )
    require(
        tuple(sorted(r["case"] for r in operator)) == CASES
        and original["verified_field_count"] == 4
        and original["independent_exact_rgb_versus_blind_png_count"] == 4
        and original["verified_original_normalized_mask_pixel_parity_count"] == 4,
        "Missing E399 native image and paired-mask proofs",
    )
    return {r["case"]: r for r in operator}


def score_cases(args, lock):
    pre = json.loads(pinned(args.preflight, args.preflight_sha256).read_bytes())
    require(
        pre["lock_sha256"] == LOCK_SHA
        and pre["worker_sha256"] == sha(Path(__file__))
        and pre["exact_author_gc_and_ast_tile_fixture_parity"]
        and pre["pillow_fixture_version"] == "13.0.0",
        "Verify unchanged synthetic and geometry fixtures in the exact inference runtime",
    )
    by_case = provenance(args, lock)
    spec = lock["input_pins"]
    scope = json.loads(pinned(args.e399_scope, spec["e399_scope_sha256"]).read_bytes())
    transfer = json.loads(
        pinned(
            args.e399_source / "receipt.json",
            spec["e399_transfer_receipt_sha256"],
            private=True,
        ).read_bytes()
    )
    model, versions = load_model(args, lock)
    args.destination.mkdir(mode=0o700)
    receipts = {}
    for case in CASES:
        source = by_case[case]
        (rec,) = [
            t
            for m, t in zip(scope["members_in_order"], transfer["members"], strict=True)
            if m["case"] == case and m["role"] == "he"
        ]
        asset = args.e399_source / rec["encoded_asset"]
        require(
            Path(source["source_he"]) == asset
            and source["source_he_sha256"] == rec["asset_sha256"],
            "E399 encoded JPEG receipt or source binding changed",
        )
        image_path = pinned(asset, rec["asset_sha256"], private=True)
        verified = pinned(
            Path(source["blind_directory"]) / "field.png",
            source["he_blind_sha256"],
            private=True,
        )
        with Image.open(image_path) as image, Image.open(verified) as proof:
            require(
                image.size == proof.size == NATIVE_DIMS
                and image.mode == proof.mode == "RGB"
                and image.getexif().get(274, 1) == 1
                and np.array_equal(np.asarray(image), np.asarray(proof)),
                "Source JPEG differs from E399 canonical RGB",
            )
            status, scores = tile_forward(
                image, lambda batch: model.predict(batch, verbose=0)
            )
        calls = np.full(status.shape, -1, dtype=np.int8)
        calls[status == SCORED] = scores[status == SCORED].argmax(axis=1)
        record = args.destination / f"{case}.npz"
        np.savez_compressed(
            record, status=status, probabilities=scores, raw_argmax=calls
        )
        n = int((status == SCORED).sum())
        receipts[case] = {
            "tile_archive_sha256": sha(record),
            "source_jpeg_sha256": rec["asset_sha256"],
            "complete_scored_tiles": n,
            "complete_blank_tiles": int((status == BLANK).sum()),
        }
        print(f"{case}: {n} complete native tiles scored", flush=True)
    write(
        args.destination / "receipt.json",
        {
            "experiment": "E416",
            "stage": "raw_complete_tile_predictions",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": sha(Path(__file__)),
            "cpu_runtime": versions,
            "e415_probe_sha256": lock["author_release"]["e415_learned_probe_sha256"],
            "completed_cases": receipts,
            "no_hard_cleanup": True,
        },
    )


def accumulate(fields, name):
    field_stats = [entry[name] for entry in fields]
    coverage = {
        label: sum(
            row["native_area_by_tile_status_cells"][label] for row in field_stats
        )
        for label in STATUS
    }
    hard = {
        label: sum(
            row["raw_argmax_native_positive_area_cells"][label] for row in field_stats
        )
        for label in CLASSES
    }
    actual_n = coverage["scored"]
    return {
        "native_area_cells": sum(coverage.values()),
        "native_area_by_tile_status_cells": coverage,
        "weighted_broad_epithelium_mean": sum(
            row["weighted_broad_epithelium_mean"]
            * row["native_area_by_tile_status_cells"]["scored"]
            for row in field_stats
            if row["weighted_broad_epithelium_mean"] is not None
        )
        / actual_n
        if actual_n
        else None,
        "raw_argmax_native_positive_area_cells": hard,
        "raw_argmax_native_positive_area_fractions_when_scored": {
            k: v / actual_n for k, v in hard.items()
        }
        if actual_n
        else None,
        "scored_author_area_tile_context_cells": {
            label: sum(
                row["scored_author_area_tile_context_cells"][label]
                for row in field_stats
            )
            for label in field_stats[0]["scored_author_area_tile_context_cells"]
        },
    }


def readout(args, lock):
    spec = lock["input_pins"]
    sources = provenance(args, lock)
    old = json.loads(pinned(args.e407_result, spec["e407_result_sha256"]).read_bytes())
    first = (args.raw_first / "receipt.json").read_bytes()
    require(
        first == (args.raw_repeat / "receipt.json").read_bytes(),
        "Actual CPU replay receipt differs",
    )
    receipt = json.loads(first)
    require(
        receipt["lock_sha256"] == LOCK_SHA
        and receipt["worker_sha256"] == sha(Path(__file__))
        and receipt["no_hard_cleanup"]
        and tuple(sorted(receipt["completed_cases"])) == CASES,
        "Unexpected raw tile receipt",
    )
    args.private_readout.mkdir(mode=0o700)
    direct, private = {}, {}
    for case in CASES:
        source = sources[case]
        envelope = receipt["completed_cases"][case]
        first_path = pinned(
            args.raw_first / f"{case}.npz",
            envelope["tile_archive_sha256"],
            private=True,
        )
        pinned(
            args.raw_repeat / f"{case}.npz",
            envelope["tile_archive_sha256"],
            private=True,
        )
        require(
            source["source_he_sha256"] == envelope["source_jpeg_sha256"],
            "Raw tile receipt disagrees with E399 source",
        )
        template = json.loads(
            pinned(
                args.e407_geometry / f"{case}.json",
                spec["e407_geometry_manifest_sha256"][case],
                private=True,
            ).read_bytes()
        )
        require(
            template["case"] == case
            and template["normalized_native_mask_sha256"]
            == source["normalized_mask_sha256"],
            "Exact E407 component-to-mask link changed",
        )
        pinned(
            Path(source["original_mask"]), source["original_mask_sha256"], private=True
        )
        with (
            Image.open(
                pinned(
                    Path(source["normalized_mask"]),
                    source["normalized_mask_sha256"],
                    private=True,
                )
            ) as image,
            np.load(first_path, allow_pickle=False) as arrays,
        ):
            grid = np.asarray(image)
            require(
                image.mode == "L"
                and image.size == NATIVE_DIMS
                and np.logical_or(grid == 0, grid == 255).all(),
                "Unexpected native reference label lattice",
            )
            status, scores, calls = (
                arrays[k] for k in ("status", "probabilities", "raw_argmax")
            )
            require(
                np.array_equal(
                    calls[status == SCORED], scores[status == SCORED].argmax(axis=1)
                )
                and np.all(calls[status != SCORED] == -1),
                "Raw class assignment changed",
            )
            field, component, _ = field_readout(grid == 255, template, status, scores)
        require(
            field["components_total"]
            == old["cases"][case]["complete_in_fixed_core_deduplicated"]["components"]
            and field["e407_complete_components_selected"]["native_area_cells"]
            == old["cases"][case]["complete_in_fixed_core_deduplicated"][
                "native_cells"
            ],
            "Did not conserve frozen E407 selected denominator",
        )
        direct[case] = field
        private[case] = {
            "normalized_mask_sha256": source["normalized_mask_sha256"],
            "component_stats_by_native_label": component,
        }
    values = list(direct.values())
    write(
        args.private_readout / "native-component-tile-support.json",
        {
            "experiment": "E416",
            "owner_only": True,
            "lock_sha256": LOCK_SHA,
            "cases": private,
        },
    )
    return {
        "experiment": "E416",
        "stage": "exact_learned_cpu_readout",
        "lock_sha256": LOCK_SHA,
        "worker_sha256": sha(Path(__file__)),
        "exact_two_raw_cpu_replays_byte_identical": True,
        "raw_cpu_receipt_sha256": hashlib.sha256(first).hexdigest(),
        "cases": direct,
        "pooled_coverages": {
            name: accumulate(values, name)
            for name in (
                "all_author_positive",
                "e407_complete_components_selected",
                "other_author_positive_not_in_e407_complete_selection",
            )
        },
        "pooled_native_area_cells": sum(row["all_native_area_cells"] for row in values),
        "pooled_tile_counts_by_status": {
            label: sum(row["tile_counts_by_status"][label] for row in values)
            for label in STATUS
        },
        "pooled_component_counts": {
            label: sum(row[label] for row in values)
            for label in (
                "components_total",
                "components_fully_scored",
                "components_partially_scored",
                "components_unscored",
            )
        },
        "uses_no_outside_label_negatives": True,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    stages = parser.add_subparsers(dest="stage", required=True)
    v = stages.add_parser("preflight")
    s = stages.add_parser("score")
    s.add_argument("--preflight-sha256", required=True)
    r = stages.add_parser("readout")
    for stage, names in (
        (v, ("e407-result", "e407-geometry", "author-source", "output")),
        (
            s,
            (
                "operator-join",
                "e399-verification",
                "e399-scope",
                "e399-source",
                "e415-lock",
                "e415-transport",
                "e415-probe",
                "e412-receipt",
                "checkpoint",
                "preflight",
                "destination",
            ),
        ),
        (
            r,
            (
                "operator-join",
                "e399-verification",
                "e407-result",
                "e407-geometry",
                "raw-first",
                "raw-repeat",
                "private-readout",
                "output",
            ),
        ),
    ):
        for name in names:
            stage.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads(pinned(args.lock, LOCK_SHA).read_bytes())
    if args.stage == "preflight":
        write(args.output, preflight(args, lock))
    elif args.stage == "score":
        score_cases(args, lock)
    else:
        write(args.output, readout(args, lock))


if __name__ == "__main__":
    main()
