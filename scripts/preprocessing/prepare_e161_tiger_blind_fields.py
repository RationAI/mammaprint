"""Verify and re-encode unchanged native H&E RGB for isolated E161 blind readers."""

import argparse
import json
import os
import tempfile
from hashlib import md5, sha256
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.preprocessing.acquire_e161_tiger_roi_pairs import (
    LOCK_SHA,
    load_pinned,
    pinned_assets,
)


def verify_receipt(acquired, lock, scope, acquisition_sha):
    assets, total = pinned_assets(lock, scope)
    if acquired.is_symlink() or acquired.stat().st_mode & 0o077:
        raise ValueError("Expected owner-private native acquisition")
    receipt = load_pinned(acquired / "acquisition.json", acquisition_sha)
    if (
        receipt["lock_sha256"] != LOCK_SHA
        or receipt["scope_sha256"] != lock["e160_selected_scope_sha256"]
        or receipt["total_bytes"] != total
        or receipt["requests"] != len(assets)
    ):
        raise ValueError("Native acquisition changed scope")
    records = {}
    for (alias, kind, _, size, etag), item in zip(
        assets, receipt["assets"], strict=True
    ):
        if (alias, kind, size, etag) != (
            item["alias"],
            item["kind"],
            item["bytes"],
            item["etag"],
        ):
            raise ValueError("Native acquisition offset or source identity changed")
        records.setdefault(alias, {})[kind] = item
    return records


def native_pixels(path, record, size_xy, mode):
    if (
        path.is_symlink()
        or path.stat().st_mode & 0o077
        or path.stat().st_size != record["bytes"]
    ):
        raise ValueError("Expected owner-private PNG with exact archive bytes")
    raw = path.read_bytes()
    if (
        sha256(raw).hexdigest() != record["sha256"]
        or md5(raw, usedforsecurity=False).hexdigest() != record["etag"]
    ):
        raise ValueError("Native PNG provenance changed")
    with Image.open(BytesIO(raw)) as im:
        if im.format != "PNG" or im.mode != mode or im.size != tuple(size_xy):
            raise ValueError("Released image is not the expected native PNG envelope")
        im.verify()
    with Image.open(BytesIO(raw)) as im:
        pixels = np.array(im)
    alt = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if mode == "RGB":
        alt = alt[..., ::-1]
    if pixels.dtype != np.uint8 or not np.array_equal(pixels, alt):
        raise ValueError("Independent native image decoders disagree")
    return pixels


def blind_fields(args):
    lock = load_pinned(args.lock, LOCK_SHA)
    scope = load_pinned(args.scope, lock["e160_selected_scope_sha256"])
    assets = verify_receipt(args.acquired, lock, scope, args.acquisition_sha256)
    if args.output.exists() or args.output.parent.stat().st_mode & 0o077:
        raise ValueError("Expected fresh blind receipt in private output directory")
    os.umask(0o077)
    rows = []
    for alias, field in zip(lock["field_aliases"], scope["selected"], strict=True):
        record = assets[alias]["image"]
        width, height = field["roi"]["roi_shape_xy"]
        rgb = native_pixels(
            args.acquired / alias / "image.png", record, (width, height), "RGB"
        )
        path = Path(tempfile.mkdtemp(prefix=f"e161-blind-{alias}-", dir="/private/tmp"))
        with (path / "field.png").open("xb") as handle:
            Image.fromarray(rgb).save(handle, format="PNG")
        with Image.open(path / "field.png") as blind:
            if not np.array_equal(np.asarray(blind), rgb) or blind.info:
                raise ValueError("Blind RGB changed or carries source metadata")
        (path / "README.md").write_text(
            f"# {alias}\n\nNative H&E, {width} × {height} px, nominal 0.50 µm/px on both axes. "  # noqa: RUF001
            "Describe what is visible and where. Use top, middle or bottom and left, center or right "
            "for location. Flag ambiguity, quality limits and unclear appearance. "
            "The packet contains one field.\n"
        )
        rows.append(
            {
                "alias": alias,
                "path": str(path),
                "source_sha256": record["sha256"],
                "blind_png_sha256": sha256(
                    (path / "field.png").read_bytes()
                ).hexdigest(),
                "native_rgb_sha256": sha256(rgb.tobytes()).hexdigest(),
                "size_xy": [width, height],
            }
        )
    args.output.write_text(
        json.dumps(
            {
                "analysis_lock_sha256": LOCK_SHA,
                "acquisition_sha256": args.acquisition_sha256,
                "fields": rows,
            },
            indent=2,
        )
        + "\n"
    )
    for row in rows:
        print(row["alias"], row["path"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "scope", "acquired", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--acquisition-sha256", required=True)
    blind_fields(parser.parse_args())
