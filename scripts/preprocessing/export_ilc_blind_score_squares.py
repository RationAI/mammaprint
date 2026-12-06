"""Render sealed native ILC scoring squares for an anonymous H&E-only read."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from preprocessing.slide_statistics import file_digest, write_json
from scripts.preprocessing.prepare_e99_ilc_native import FOOTPRINT, checked_json
from scripts.preprocessing.prepare_e101_ilc_native import checked_asset


SCALE_BAR_UM = 50
PROBE_SIDE = 64


def export(args, root):
    import openslide

    selection = checked_json(args.selection, args.selection_sha256)
    manifest = checked_json(args.contexts, args.contexts_sha256)
    donor = selection["donor"]
    if (
        donor not in ("ST55", "ST43")
        or donor != manifest["donor"]
        or not selection["geometry_only"]
        or len(selection["pairs"]) != 5
        or len(selection["selected"]) != 10
        or len(manifest["fields"]) != 10
        or manifest["registration_receipt_sha256"]
        != selection["registration_receipt_sha256"]
    ):
        raise ValueError(
            "The source manifest must bind the ten registered scoring squares"
        )
    selected = {row["alias"]: row for row in selection["selected"]}
    fields = {row["alias"]: row for row in manifest["fields"]}
    if len(fields) != 10 or set(fields) != set(selected):
        raise ValueError("Source context or locked field identity changed")
    slide_path = checked_asset(
        args.assets,
        f"NDPI_H&E_IMAGES/{donor}.ndpi",
        args.native_receipt,
        args.native_receipt_sha256,
    )
    rng = np.random.default_rng(int(args.selection_sha256[:16], 16))
    assigned = {
        f"R{i:02d}": str(alias)
        for i, alias in enumerate(rng.permutation(sorted(fields)), start=1)
    }
    display = root / "blind"
    display.mkdir(mode=0o700)
    mpp = np.asarray(selection["native_mpp_xy"])
    side = round(FOOTPRINT / float(mpp.min()))
    dimensions = set()
    details = {}
    with openslide.OpenSlide(slide_path) as slide:
        for anonymous, alias in sorted(assigned.items()):
            rgb = fields[alias]
            locked = selected[alias]
            for key in ("center_native_xy", "native_context_bounds_xyxy"):
                if rgb[key] != locked[key]:
                    raise ValueError(
                        "The native context geometry changed after selection"
                    )
            rel = Path(rgb["native_context_png"])
            source = args.contexts.parent / rel
            if (
                rel.name != str(rel)
                or file_digest(source) != rgb["native_context_sha256"]
            ):
                raise ValueError(
                    "The source RGB hash differs from the native context manifest"
                )
            low, high = np.asarray(rgb["native_context_bounds_xyxy"]).reshape(2, 2)
            center = np.asarray(rgb["center_native_xy"])
            edges = np.r_[
                center - low - FOOTPRINT / (2 * mpp),
                center - low + FOOTPRINT / (2 * mpp),
            ]
            origin = np.floor(center - PROBE_SIDE / 2).astype(int)
            probe_left, probe_top = map(int, origin - low)
            with Image.open(source) as image:
                if (
                    image.mode != "RGB"
                    or image.size != tuple(high - low)
                    or (edges[:2] < 0).any()
                    or (edges[2:] > image.size).any()
                    or not np.allclose(
                        (edges[2:] - edges[:2]) * mpp, FOOTPRINT, rtol=0, atol=1e-10
                    )
                ):
                    raise ValueError(
                        "The source native pixels do not cover the exact scoring square"
                    )
                dimensions.add(image.size)
                with (
                    slide.read_region(
                        tuple(map(int, origin)), 0, (PROBE_SIDE, PROBE_SIDE)
                    ) as probe,
                    image.crop(
                        (
                            probe_left,
                            probe_top,
                            probe_left + PROBE_SIDE,
                            probe_top + PROBE_SIDE,
                        )
                    ) as crop,
                ):
                    if (
                        probe.getchannel("A").getextrema() != (255, 255)
                        or probe.convert("RGB").tobytes() != crop.tobytes()
                    ):
                        raise ValueError(
                            "Independent native RGB read differs from the source context"
                        )
                square = image.transform(
                    (side, side),
                    Image.Transform.EXTENT,
                    tuple(edges),
                    Image.Resampling.BICUBIC,
                )
            with Image.new("RGB", (side, side + 52), "white") as panel:
                panel.paste(square)
                paint = ImageDraw.Draw(panel)
                paint.text((18, side + 18), anonymous, fill="black")
                end = side - 26
                start = end - round(SCALE_BAR_UM / FOOTPRINT * side)
                paint.line((start, side + 32, end, side + 32), fill="black", width=3)
                paint.text((start, side + 12), f"{SCALE_BAR_UM} µm", fill="black")
                path = display / f"{anonymous}.png"
                panel.save(path)
            square.close()
            details[anonymous] = {
                "display_sha256": file_digest(path),
                "native_score_edge_box": (edges + np.tile(low, 2)).tolist(),
                "native_context_sha256": rgb["native_context_sha256"],
            }
    key_path = root / "private-blind-key.json"
    details_path = root / "verified-private-detail.json"
    write_json(key_path, assigned)
    write_json(details_path, details)
    write_json(
        root / "verification.json",
        {
            "status": "ten_locked_native_contexts_and_blind_score_squares_verified",
            "donor": donor,
            "sha256": {
                "source_context_manifest": args.contexts_sha256,
                "geometry_selection": args.selection_sha256,
                "native_source_receipt": args.native_receipt_sha256,
                "private_blind_alias_key": file_digest(key_path),
                "private_verification": file_digest(details_path),
            },
            "source_context_sizes_xy": [list(size) for size in sorted(dimensions)],
            "source_native_rgb_without_resampling": True,
            "independent_native_crop_checks": {
                "fields": len(details),
                "crop_size_xy": [PROBE_SIDE, PROBE_SIDE],
                "exact_rgb_matches": len(details),
            },
            "blind_display_fields": len(details),
            "display_score_square_um": [FOOTPRINT, FOOTPRINT],
            "display_score_square_pixels": [side, side],
            "display_scale_bar_um": SCALE_BAR_UM,
            "display_only_resampling": "Pillow bicubic extent preserving fractional native score edges",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "contexts", "assets", "native-receipt", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("selection-sha256", "contexts-sha256", "native-receipt-sha256"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Use a new owner-private output under an existing directory")
    with TemporaryDirectory(prefix=".ilc-blind-", dir=args.output.parent) as temp:
        out = Path(temp) / "result"
        out.mkdir(mode=0o700)
        export(args, out)
        if args.output.exists():
            raise FileExistsError(args.output)
        os.rename(out, args.output)


if __name__ == "__main__":
    main()
