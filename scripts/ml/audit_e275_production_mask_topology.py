"""Replay the four registered E275 fields using an owner-only local JSON manifest.

Paths may be absolute or relative to the manifest. The `lock`, `e265_lock`, and
`original_he_receipt` entries each have `path` and `sha256`. The `tiling_config`,
`mask_metadata`, `wsi_metadata`, `original_geometry`, `e265_arrays`,
`e271_selection`, `e271_registration`, and `reader_seal` entries are paths
pinned by those locks or receipts.
Under `fields`, supply `original-A`, `control-A`, `original-B`, and `control-B`,
each with a pinned `mask` (`path` and `sha256`) and an `he` path. Input receipts
pin the H&E bytes. The output is a new deidentified JSON file.
"""

import argparse
import hashlib
import io
import json
import os
import stat
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import yaml
from PIL import Image
from scipy import ndimage


AXES = ("x", "y")
PAIRS = ("A", "B")
ROLES = ("original", "control")
CENTER_SIZE = (77, 77)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pinned(root, path, digest, label):
    raw = (root / path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"SHA-256 mismatch for {label}")
    return raw


def read_entry(root, entry, label):
    return read_pinned(root, entry["path"], entry["sha256"], label)


def projection(corners, pitch):
    return np.stack((np.floor(corners[0] / pitch), np.ceil(corners[1] / pitch))).astype(
        int
    )


def read_rgb(raw, label):
    with Image.open(io.BytesIO(raw)) as image:
        require(image.format == "PNG", f"{label} must be a PNG")
        require(
            "A" not in image.mode or np.all(np.asarray(image.getchannel("A")) == 255),
            f"{label} has non-opaque pixels",
        )
        return np.asarray(image.convert("RGB"))


def exact_source_center_geometry(tiles, l2_pitch, mask_pitch):
    ratio = np.asarray(l2_pitch / mask_pitch, dtype="float32")

    def arrow_round(indices, scale):
        scaled = pc.multiply(
            pa.array(indices, type=pa.int64()), pa.scalar(scale, type=pa.float32())
        )
        return pc.round(scaled).to_numpy().astype(int)

    starts = np.stack(
        [arrow_round(tiles[:, i] + 56, ratio[i]) for i in range(2)], axis=1
    )
    extent = np.array([arrow_round([112], scale)[0] for scale in ratio])
    require(
        np.array_equal(
            starts, np.rint((tiles + 56).astype("float32") * ratio).astype(int)
        )
        and np.array_equal(extent, np.rint(112 * ratio))
        and tuple(extent) == CENTER_SIZE,
        "Historical center geometry disagrees with the frozen sampling convention",
    )
    return starts, extent


def window_fractions(mask, starts, extent):
    require(
        np.all(starts >= 0) and np.all(starts + extent <= np.array(mask.shape[::-1])),
        "A historical center window falls outside its native mask region",
    )
    summed = np.pad(mask.astype("int64"), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    x, y = starts.T
    nx, ny = extent
    foreground = (
        summed[y + ny, x + nx] - summed[y, x + nx] - summed[y + ny, x] + summed[y, x]
    )
    return 1 - (nx * ny - foreground) / (nx * ny)


def pixel_overlap(count, start, pitch, edges):
    pixel_low = (start + np.arange(count)) * pitch
    return np.maximum(
        0, np.minimum(pixel_low + pitch, edges[1]) - np.maximum(pixel_low, edges[0])
    )


def topology(mask, bright, weights):
    labels, count = ndimage.label(~mask)
    areas = np.bincount(labels.ravel(), weights=weights.ravel(), minlength=count + 1)
    boundary = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    interior = np.ones(count + 1, dtype=bool)
    interior[0] = False
    interior[boundary] = False
    enclosed = areas[interior]
    area = weights.sum()
    return {
        "native_foreground_fraction": float(weights[mask].sum() / area),
        "enclosed_background_fraction": float(enclosed.sum() / area),
        "edge_connected_background_fraction": float(
            weights[~mask].sum() / area - enclosed.sum() / area
        ),
        "largest_enclosed_background_mm2": float(enclosed.max(initial=0) / 1e6),
        "enclosed_background_components_at_least_0_01_mm2": int(
            (enclosed >= 1e4).sum()
        ),
        "he_near_white_fraction": float(weights[bright].sum() / area),
        "near_white_inside_native_foreground_fraction_of_field": float(
            weights[bright & mask].sum() / area
        ),
        "near_white_inside_native_background_fraction_of_field": float(
            weights[bright & ~mask].sum() / area
        ),
    }


def registered_brightness(he, corners, l2_pitch, mask_pitch, low, high):
    read_low, read_high = projection(corners, l2_pitch)
    require(
        np.array_equal(he.shape[1::-1], read_high - read_low),
        "H&E region extent mismatch",
    )
    indices = []
    for axis in range(2):
        centers = (np.arange(low[axis], high[axis]) + 0.5) * mask_pitch[axis]
        location = np.floor(centers / l2_pitch[axis]).astype(int) - read_low[axis]
        clipped = np.clip(location, 0, (read_high - read_low)[axis] - 1)
        require(
            np.max(np.abs(location - clipped)) <= 1, "A mask center exceeds H&E support"
        )
        indices.append(clipped)
    color = he[indices[1][:, None], indices[0][None, :], :]
    minimum = color.min(axis=2)
    return (minimum >= 245) & (color.max(axis=2) - minimum <= 10)


def replay(inputs, root):
    def load_json(key, digest=None):
        value = inputs[key]
        if digest is None:
            return json.loads(read_entry(root, value, key))
        return json.loads(read_pinned(root, value, digest, key))

    lock = load_json("lock")
    require(lock["experiment"] == "E275", "Expected E275 method lock")
    pins = lock["pins"]
    config = yaml.safe_load(
        read_pinned(
            root,
            inputs["tiling_config"],
            pins["original_l2_tiling_config_sha256"],
            "tiling configuration",
        )
    )
    metadata_digest = pins["exact_tissue_mask_service_metadata_sha256"]
    (metadata,) = load_json("mask_metadata", metadata_digest)
    selection = load_json(
        "e271_selection", pins["e271_selection_and_registration_sha256"]
    )
    matched = load_json("e271_registration", selection["private_alias_mapping_sha256"])
    read_pinned(
        root, inputs["reader_seal"], pins["e271_reader_seal_sha256"], "E271 reader seal"
    )

    he_receipt = load_json("original_he_receipt")
    (wsi,) = load_json("wsi_metadata", he_receipt["source_metadata_sha256"])
    originals = load_json(
        "original_geometry", he_receipt["exact_protected_source_lock_sha256"]
    )
    source_id = originals["protected_source_wsi_path"]
    require(
        source_id == matched["protected_source_wsi_path"]
        and source_id.removeprefix("/mnt/") == wsi["id"],
        "Original and matched fields or metadata have different source slides",
    )
    mask_uri = config["dataset"]["mlflow_uris"]["tissue_masks"]
    mask_artifact = mask_uri.removeprefix("mlflow-artifacts:/")
    require(
        mask_artifact != mask_uri
        and metadata["id"]
        == f"secure_mlflow/{mask_artifact}/{Path(source_id).stem}.tiff",
        "Mask metadata does not identify the historical tissue mask",
    )
    require(
        len(metadata["channels"]) == 1 and metadata["channel_depth"] == 8,
        "Expected a single 8-bit mask channel",
    )

    pitch = np.array([metadata["pixel_size_nm"][axis] for axis in AXES]) / 1000
    mask_extent = np.array([metadata["extent"][axis] for axis in AXES])
    wsi_extent = np.array([wsi["extent"][axis] for axis in AXES])
    wsi_pitch = np.array([wsi["pixel_size_nm"][axis] for axis in AXES]) / 1000
    l2_pitch = np.asarray(matched["native_l2_spacing_um"])
    require(
        np.array_equal(
            originals["native_level0_spacing_um"], matched["native_level0_spacing_um"]
        )
        and np.allclose(
            wsi_pitch, originals["native_level0_spacing_um"], rtol=0, atol=1e-10
        )
        and np.allclose(
            l2_pitch,
            wsi_pitch * wsi["levels"][2]["downsample_factor"],
            rtol=0,
            atol=1e-10,
        )
        and np.array_equal(l2_pitch, originals["native_l2_spacing_um"])
        and np.max(np.abs(wsi_extent * wsi_pitch - mask_extent * pitch)) < 0.25,
        "WSI and mask physical extents or registered spacings disagree",
    )

    e265_lock = load_json("e265_lock")
    arrays_digest = pins["e265_exact_geometry_sha256"]
    require(
        e265_lock["experiment"] == "E265"
        and e265_lock["source_sha256"]["coordinate_only_geometry_and_mask_payload"]
        == arrays_digest,
        "E265 and E275 disagree on the canonical coordinate and tissue arrays",
    )
    raw_arrays = read_pinned(root, inputs["e265_arrays"], arrays_digest, "E265 arrays")
    with np.load(io.BytesIO(raw_arrays), allow_pickle=False) as arrays:
        prefix = f"p{matched['selected_private_bag_ordinal']}_"
        xy, raw_tissue = arrays[prefix + "xy"], arrays[prefix + "tissue"]
        require(
            np.array_equal(l2_pitch, arrays[prefix + "mpp"]),
            "E265 and E271 L2 spacings disagree",
        )
    require(
        xy.shape == (len(raw_tissue), 2) and raw_tissue.ndim == 1,
        "Unexpected E265 array shape",
    )

    he_pins = {
        p["protected_geometry_alias"].replace("window-", "original-", 1): p
        for p in he_receipt["panes"]
    }
    for pin in selection["new_cross_level_control_registrations"]:
        he_pins[pin["classified_role"]] = pin
    expected_rows = {p["match"]: p for p in selection["matches"]}
    windows = {
        f"original-{pair}": originals["windows"][f"window-{pair}"] for pair in PAIRS
    }
    windows.update({f"control-{pair}": matched["windows"][pair] for pair in PAIRS})
    names = [f"{role}-{pair}" for pair in PAIRS for role in ROLES]
    require(
        set(inputs["fields"]) == set(names),
        "The manifest must name the four frozen fields",
    )
    registered = []
    tile_origins = xy * l2_pitch
    tile_ends = (xy + 224) * l2_pitch
    for name in names:
        role, pair = name.split("-")
        count = expected_rows[pair][f"{role}_tiles"]
        corners = np.asarray(windows[name]["physical_xyxy_um"]).reshape(2, 2)
        low, high = projection(corners, pitch)
        require(
            np.all(low >= 0) and np.all(high <= mask_extent),
            f"{name} extends outside the mask",
        )
        mask_pin = inputs["fields"][name]["mask"]
        raw = read_entry(root, mask_pin, f"{name} native mask")
        color = read_rgb(raw, f"{name} native mask")
        require(
            np.array_equal(color.shape[1::-1], high - low)
            and np.all(color[:, :, :1] == color),
            f"{name} native mask extent or channels mismatch",
        )
        codes = np.unique(color[:, :, 0])
        require(
            len(codes) <= 2 and np.isin(codes, (0, 1, 255)).all(),
            f"{name} native mask is not binary",
        )
        mask = color[:, :, 0] != 0
        use = (
            (tile_origins >= corners[0] - 1e-8) & (tile_ends <= corners[1] + 1e-8)
        ).all(1)
        require(
            use.sum() == count and count > 0,
            f"{name} does not match the frozen historical row count",
        )
        starts, extent = exact_source_center_geometry(xy[use], l2_pitch, pitch)
        scores = window_fractions(mask, starts - low, extent)
        historical = raw_tissue[use]
        require(
            np.array_equal(scores, historical),
            f"{name} historical center score mismatch",
        )
        row = {
            "field": name,
            "read_response_bytes": len(raw),
            "native_mask_sha256": mask_pin["sha256"],
            "native_shape_wh": (high - low).tolist(),
            "mask_codes": codes.tolist(),
            "original_rows": count,
            "exact_historical_center_scores": count,
            "max_historical_center_score_residual": 0.0,
            "stored_center_score_mean": float(historical.mean()),
        }
        registered.append((row, mask, corners, low, high))

    rows = [field[0] for field in registered]
    require(
        sum(row["original_rows"] for row in rows) == 1048,
        "Expected exact parity on 1,048 historical rows",
    )
    for row, mask, corners, low, high in registered:
        name = row["field"]
        he_pin = he_pins[name]
        raw = read_pinned(
            root, inputs["fields"][name]["he"], he_pin["image_sha256"], f"{name} H&E"
        )
        require(
            len(raw) == he_pin["image_bytes"],
            f"{name} H&E receipt byte length mismatch",
        )
        bright = registered_brightness(
            read_rgb(raw, f"{name} H&E"), corners, l2_pitch, pitch, low, high
        )
        weights = np.outer(
            pixel_overlap(mask.shape[0], low[1], pitch[1], corners[:, 1]),
            pixel_overlap(mask.shape[1], low[0], pitch[0], corners[:, 0]),
        )
        require(
            abs(weights.sum() - 4e6) < 1e-4,
            f"{name} does not cover the frozen 2 mm square",
        )
        row.update(topology(mask, bright, weights))

    return {
        "experiment": "E275",
        "native_spacing_um": pitch.tolist(),
        "four_registered_regions": len(rows),
        "historical_center_size_px": list(CENTER_SIZE),
        "all_original_center_scores_exact": True,
        "new_mask_payload_bytes": sum(row["read_response_bytes"] for row in rows),
        "source_metadata_sha256": metadata_digest,
        "fields": rows,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--inputs", type=Path, required=True, help="owner-only local input manifest"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new deidentified JSON receipt"
    )
    args = parser.parse_args()
    try:
        with args.inputs.open("r", encoding="utf-8") as source:
            mode = os.fstat(source.fileno())
            require(
                stat.S_ISREG(mode.st_mode)
                and mode.st_uid == os.getuid()
                and not mode.st_mode & 0o077,
                "Input manifest must be an owner-only regular file",
            )
            inputs = json.load(source)
        receipt = replay(inputs, args.inputs.parent)
        encoded = json.dumps(receipt, sort_keys=True, allow_nan=False, indent=2) + "\n"
        with args.output.open("x", encoding="utf-8") as output:
            output.write(encoded)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"E275 replay failed: {error}\n")


if __name__ == "__main__":
    main()
