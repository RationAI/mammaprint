"""Verify the bounded M5 preview and adapt the sealed E346 landmark plan."""

import argparse
import gzip
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import build_opener

from PIL import Image

from scripts.ml.acquire_e336_lyon_sidecars import NoRedirect
from scripts.ml.audit_e341_lyon_m2_native_structure import hash_file, require, write
from scripts.ml.audit_e353_lyon_m5_structure import fetch_exact


LOCK_SHA = "7f17df2bb923eb8cf8e419d2c3266e0845c265ae2ab88569e3d7c13e57a62739"
ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "outputs/mask-error-driven-loop-20261205"
WORKERS = ROOT / "scripts/ml"
AUTHOR_ARTIFACTS = {
    "e352_public": REPORTS / "e352-lyon-m5-label-seal.json",
    "e353_structural": REPORTS / "e353-lyon-m5-structural.json",
    "e353_lock": REPORTS / "e353-lyon-m5-structural-lock.json",
    "e343_protocol": REPORTS / "e343-lyon-m2-registration-lock.json",
    "e346_roi_protocol": REPORTS / "e346-lyon-m2-roi-registration-lock.json",
    "e343_worker": WORKERS / "audit_e343_lyon_m2_registration.py",
    "e346_worker": WORKERS / "audit_e346_lyon_m2_roi_registration.py",
}


def get_json(path, expected):
    require(hash_file(path) == expected, "Pinned input changed")
    return json.loads(path.read_bytes())


def decode_preview(compressed, expected, policy):
    require(len(compressed) == expected, "Wrong exact preview length")
    max_bytes = policy["preview_max_expanded_bytes"]
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        png = stream.read(max_bytes + 1)
    require(len(png) <= max_bytes, "Decoded PNG exceeds accepted length")
    with Image.open(io.BytesIO(png)) as image:
        require(
            image.format == "PNG"
            and image.mode == "RGB"
            and 0
            < min(image.size)
            <= max(image.size)
            <= policy["preview_max_dimension"],
            "Expected bounded RGB PNG from the fixed source",
        )
        image.load()
        size = image.size
    return png, list(size)


def preview_stage(args, lock, files):
    expected = lock["preview"]
    source_lock = get_json(files["e353_lock"], lock["pins"]["e353_lock"])
    require(
        all(
            expected[k] == source_lock["geo_hires_preview"][k]
            for k in ("url", "compressed_bytes")
        ),
        "Preview source changed",
    )
    original = get_json(files["e343_protocol"], lock["pins"]["e343_protocol"])
    compressed = fetch_exact(build_opener(NoRedirect()), expected)
    png, size = decode_preview(
        compressed, expected["compressed_bytes"], original["source"]
    )
    for path, body in (
        (args.scratch / "preview.png.gz", compressed),
        (args.scratch / "preview.png", png),
    ):
        with path.open("xb") as stream:
            stream.write(body)
    write(
        args.scratch / "preview.json",
        {
            "lock_sha256": LOCK_SHA,
            "source": expected["url"],
            "compressed_body_bytes": len(compressed),
            "compressed_sha256": hash_file(args.scratch / "preview.png.gz"),
            "png_sha256": hash_file(args.scratch / "preview.png"),
            "dimensions_xy": size,
            "mode": "RGB",
            "native_tiff_rgb_bytes_read": 0,
        },
    )


def plan_stage(args, lock, files):
    roles = get_json(args.roles, lock["pins"]["e352_roles"])
    public = get_json(files["e352_public"], lock["pins"]["e352_public"])
    positions = next(
        item
        for item in public["cached_source_files"]
        if item["basename"] == args.positions.name
    )
    require(
        hash_file(args.positions) == positions["sha256"], "Positions differed from E352"
    )
    preview = json.loads((args.preview / "preview.json").read_bytes())
    png_path = args.preview / "preview.png"
    original = get_json(files["e343_protocol"], lock["pins"]["e343_protocol"])
    compressed_path = args.preview / "preview.png.gz"
    require(
        preview["lock_sha256"] == LOCK_SHA
        and preview["source"] == lock["preview"]["url"]
        and hash_file(compressed_path) == preview["compressed_sha256"]
        and hash_file(png_path) == preview["png_sha256"],
        "Exact preview receipt changed",
    )
    png, size = decode_preview(
        compressed_path.read_bytes(),
        lock["preview"]["compressed_bytes"],
        original["source"],
    )
    require(
        png == png_path.read_bytes() and size == preview["dimensions_xy"],
        "Preview decode differs",
    )
    metadata = get_json(files["e353_structural"], lock["pins"]["e353_structural"])
    native = metadata["native_tiff"]
    scale = metadata["geo_scale"]["values"]["tissue_hires_scalef"]
    original["source"] |= {
        "preview_url": preview["source"],
        "preview_compressed_bytes": preview["compressed_body_bytes"],
        "geo_hires_scalef": scale,
        "native_url": native["url"],
        "native_bytes": native["compressed_bytes"],
        "archive_md5": native["publisher_md5"],
        "native_shape_xy": native["native_dims_xy"],
        "native_first_payload_byte": native["raw_rgb_layout"]["first"],
        "native_last_payload_byte_inclusive": native["first_ifd_offset"] - 1,
        "native_tile_side": native["tile_dims_xy"][0],
        "native_tile_columns": native["tile_grid_count_xy"][0],
        "native_tile_rows": native["tile_grid_count_xy"][1],
        "native_bytes_per_tile": native["raw_rgb_layout"]["per_tile_bytes"],
        "native_bytes_per_stored_row": native["raw_rgb_layout"]["per_stored_row_bytes"],
    }
    # Give the inherited worker only coordinate references. It computes the three
    # centers before looking at preview texture and never receives class names.
    roles = {
        key: [{"barcode": spot["barcode"]} for spot in roles[key]]
        for key in ("exact_near_interface_spots", "separated_named_controls")
    }
    prior, stripped, ledger, adapted, result = (
        args.scratch / f"{name}.json"
        for name in ("prior", "coords", "positions", "roi", "selection")
    )
    write(prior, original)
    write(stripped, roles)
    write(ledger, positions)
    roi = get_json(files["e346_roi_protocol"], lock["pins"]["e346_roi_protocol"])
    roi["registration_protocol_sha256"] = hash_file(prior)
    roi["inputs"] |= {
        "fixed_e341_private_spot_selection_sha256": hash_file(stripped),
        "e342_geo_hires_scalef": scale,
        "e343_geo_preview_sha256": preview["png_sha256"],
    }
    write(adapted, roi)
    subprocess.run(
        [
            sys.executable,
            str(files["e346_worker"]),
            "--lock",
            str(adapted),
            "--prior-lock",
            str(prior),
            "--selection",
            str(stripped),
            "--preview",
            str(png_path),
            "--positions",
            str(args.positions),
            "--positions-receipt",
            str(ledger),
            "--output",
            str(result),
        ],
        check=True,
        cwd=ROOT,
    )
    write(
        args.scratch / "receipt.json",
        json.loads(result.read_bytes())
        | {
            "experiment": lock["experiment"],
            "lock_sha256": LOCK_SHA,
            "asset_adapted_e343_protocol_sha256": hash_file(prior),
            "asset_adapted_e346_roi_protocol_sha256": hash_file(adapted),
            "preview_acquisition": preview,
            "physical_scanner_pitch_verified": False,
            "tiff_registration_verified": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preview", "plan"))
    for param in ("lock", "scratch", "preview", "roles", "positions"):
        parser.add_argument(
            f"--{param}", type=Path, required=param in ("lock", "scratch")
        )
    args = parser.parse_args()
    os.umask(0o077)
    lock = get_json(args.lock, LOCK_SHA)
    for key, path in AUTHOR_ARTIFACTS.items():
        require(hash_file(path) == lock["pins"][key], f"Pinned input changed ({key})")
    args.scratch.mkdir(mode=0o700)
    if args.stage == "preview":
        preview_stage(args, lock, AUTHOR_ARTIFACTS)
    else:
        require(
            all([args.preview, args.roles, args.positions]),
            "Exact role, preview and position packets are required for planning",
        )
        plan_stage(args, lock, AUTHOR_ARTIFACTS)


if __name__ == "__main__":
    main()
