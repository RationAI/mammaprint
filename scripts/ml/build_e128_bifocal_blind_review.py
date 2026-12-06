"""Build a sealed, appearance-only BIFOCAL packet from the verified E126 geometry."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from scipy import ndimage

from scripts.ml import audit_e126_bifocal_optics as optics


DISPLAY_SIDE = 640
INSTRUCTIONS = """# Blinded H&E appearance review

Review the two sets separately. Use the panel aliases in your notes. Click each
panel to see it at full display size. The scale bar applies to the square image.

Describe where fine chromatin texture and nuclear borders are discernible or
uncertain. Compare the appearance of detail loss within each set, including soft
edge spread or coarser contrast change, when visible. Note whether the tissue
layout stays consistent within each set and where you see a possible shift.
Describe a visible line or discontinuity by approximate location and what the
tissue does on either side. Use “none seen” or “uncertain” where appropriate.

Keep the review qualitative. Do not count structures, make a diagnosis, rank
the panels, or guess how any panel was produced. Use only this reader packet.

For each set, return four notes for chromatin, detail loss, tissue consistency,
and discontinuities. Cite the panel aliases that support each observation.
"""


def checked_json(path, expected_sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"Manifest digest changed: {path.name}")
    return json.loads(raw)


def load_assets(path, source):
    if source["revision"] != optics.RELEASE or source["payload_bytes"] != sum(
        spec.bytes for spec in optics.SCANNERS.values()
    ):
        raise ValueError("Acquisition does not match the paired field")
    records = {row["filename"]: row for row in source["files"]}
    assets = {}
    for scanner, spec in optics.SCANNERS.items():
        basename = f"{scanner.replace('_', '-')}.ome.tif"
        row = records.pop(basename)
        if (row["bytes"], row["sha256"]) != (spec.bytes, spec.sha256):
            raise ValueError("Acquisition TIFF pin differs from E126")
        assets[scanner] = path.parent / basename
    if records or len(source["files"]) != len(assets):
        raise ValueError("Acquisition must contain exactly the two pinned TIFFs")
    return assets


def cases(fixed, design):
    """Return the immutable condition metadata before any plane is read."""
    anchor = fixed["metadata_focus_proxy_anchor_um"]
    positions = fixed["z_offsets_um"]
    if len(positions) != 21 or positions != list(optics.Z_OFFSETS):
        raise ValueError("The acquired TIFF z-axis differs from the original lock")
    result = []
    for offset in design["true_axial_offsets_from_anchor_um"]:
        absolute = anchor + offset
        result.append(
            {"type": "optical", "offset_um": offset, "native_z_um": absolute,
             "plane_index": positions.index(absolute)}
        )
    for sigma in design["digital_lateral_gaussian_sigma_um"]:
        result.append(
            {"type": "gaussian", "sigma_um": sigma, "native_z_um": anchor,
             "plane_index": positions.index(anchor)}
        )
    return result


def export_images(path, spec, fixed, conditions, directory):
    x0, y0, x1, y1 = fixed["native_roi_xyxy_px"]
    hx, hy = fixed["gaussian_halo_xy_px"]
    mpp_x, mpp_y = fixed["mpp_xy"]
    width, height = x1 - x0, y1 - y0
    hx = max(hx, int(np.ceil(4 * max(optics.BLUR_UM) / mpp_x)))
    hy = max(hy, int(np.ceil(4 * max(optics.BLUR_UM) / mpp_y)))
    inner = (slice(hy, hy + height), slice(hx, hx + width))
    if min(x0 - hx, y0 - hy) < 0 or x1 + hx > spec.shape_xy[0] or y1 + hy > spec.shape_xy[1]:
        raise ValueError("Native halo does not have full support")

    with tifffile.TiffFile(path, _multifile=False, _useframes=False) as tif:
        optics.read_ome(tif, spec)
        anchor_index = fixed["z_offsets_um"].index(fixed["metadata_focus_proxy_anchor_um"])
        anchor = optics.read_roi(tif, anchor_index, spec, (x0 - hx, y0 - hy, x1 + hx, y1 + hy))
        for condition in conditions:
            index = condition["plane_index"]
            if condition["type"] == "gaussian":
                sigma = condition["sigma_um"]
                blurred = ndimage.gaussian_filter(
                    anchor.astype(np.float64), (sigma / mpp_y, sigma / mpp_x, 0),
                    mode="reflect", truncate=4,
                )[inner]
                rgb = np.floor(blurred + 0.5).clip(0, 255).astype(np.uint8)
            else:
                rgb = anchor[inner] if index == anchor_index else optics.read_roi(
                    tif, index, spec, (x0, y0, x1, y1)
                )
            condition["native_rgb_sha256"] = hashlib.sha256(rgb.tobytes()).hexdigest()
            raster = Image.fromarray(rgb).resize((DISPLAY_SIDE, DISPLAY_SIDE), Image.Resampling.LANCZOS)
            preview = Image.new("RGB", (DISPLAY_SIDE, DISPLAY_SIDE + 30), (246, 246, 246))
            preview.paste(raster, (0, 0))
            pen = ImageDraw.Draw(preview)
            bar = round(20.0 / (width * mpp_x) * DISPLAY_SIDE)
            pen.line((14, DISPLAY_SIDE + 15, 14 + bar, DISPLAY_SIDE + 15), fill="black", width=3)
            pen.text((22 + bar, DISPLAY_SIDE + 8), "20 µm", fill="black")
            preview.save(directory / f"{condition['alias']}.png", optimize=True)


def write_viewer(path, sets):
    path.joinpath("instructions.md").write_text(INSTRUCTIONS)
    body = "".join(
        f"<h2>{key}</h2><section>" + "".join(
            f'<figure><a href="images/{alias}.png"><img src="images/{alias}.png" alt="{alias}"></a>'
            f"<figcaption>{alias}</figcaption></figure>" for alias in aliases
        ) + "</section>" for key, aliases in sets.items()
    )
    path.joinpath("index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>H&amp;E review</title>'
        '<style>body{font:16px system-ui;margin:1.75rem;background:#fff;color:#161616}'
        'section{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:1rem}'
        'figure{margin:0}img{width:100%;display:block}figcaption{text-align:center}</style>'
        '<h1>Blinded H&amp;E review</h1><p><a href="instructions.md">Reader instructions</a>. '
        'Click a panel for full size.</p>' + body + '</html>'
    )


def build(args):
    design = checked_json(args.design_lock, args.design_lock_sha256)
    source = checked_json(args.source_manifest, design["source_manifest_sha256"])
    assets = load_assets(args.source_manifest, source)
    geometry = checked_json(args.geometry_lock, args.geometry_lock_sha256)
    if geometry != optics.geometry_lock(assets, optics.SCANNERS):
        raise ValueError("E126 OME geometry is unverified or differs from the pinned TIFFs")
    if (
        design["field"] != geometry["field"]
        or design["source_focus_metadata_sha256"] != geometry["metadata_focus_proxy_e124_sha256"]
        or design["true_axial_offsets_from_anchor_um"] != [-2, -1, 0, 1, 2]
        or design["digital_lateral_gaussian_sigma_um"] != list(optics.BLUR_UM)
    ):
        raise ValueError("Review source or comparison arms differ from the frozen design")
    planned = {}
    for scanner, fixed in geometry["scanners"].items():
        if {"bounds_xyxy": fixed["native_roi_xyxy_px"],
            "anchor_um": fixed["metadata_focus_proxy_anchor_um"]} != design["scanner_native_center"][scanner]:
            raise ValueError("The scanner-native crop or focus anchor changed")
        planned[scanner] = cases(fixed, design)

    rng = random.SystemRandom()
    shuffled = list(planned)
    rng.shuffle(shuffled)
    panel_aliases = rng.sample([f"P{i:02d}" for i in range(1, 100)], k=14)
    sets = {}
    for scanner, group in zip(shuffled, ("Set J", "Set Q"), strict=True):
        rng.shuffle(planned[scanner])
        sets[group] = []
        for condition in planned[scanner]:
            condition.update(alias=panel_aliases.pop(), group=group)
            sets[group].append(condition["alias"])

    args.output.mkdir(mode=0o700, exist_ok=False)
    with TemporaryDirectory(prefix="staging-", dir=args.output) as staging:
        base = Path(staging)
        reader = base / "reader"
        private = base / "private"
        reader.mkdir(mode=0o700)
        private.mkdir(mode=0o700)
        directory = reader / "images"
        directory.mkdir(mode=0o700)
        key = {"design_sha256": args.design_lock_sha256, "geometry_sha256": args.geometry_lock_sha256,
               "source_manifest_sha256": design["source_manifest_sha256"], "scanners": planned}
        # Seal randomized assignment before the first TIFF plane is decoded.
        optics.write_json(private / "predecode-lock.json", key)
        for scanner, spec in optics.SCANNERS.items():
            export_images(assets[scanner], spec, geometry["scanners"][scanner], planned[scanner], directory)
        write_viewer(reader, sets)
        checksums = {str(path.relative_to(reader)): optics.sha256(path)
                     for path in sorted(reader.rglob("*")) if path.is_file()}
        optics.write_json(reader / "manifest.json", {"sets": sets, "file_sha256": checksums})
        key.update(reader_manifest_sha256=optics.sha256(reader / "manifest.json"),
                   predecode_lock_sha256=optics.sha256(private / "predecode-lock.json"))
        optics.write_json(private / "key.json", key)
        for folder in (reader, private):
            for path in sorted(folder.rglob("*"), reverse=True):
                path.chmod(0o500 if path.is_dir() else 0o400)
            folder.rename(args.output / folder.name)
            (args.output / folder.name).chmod(0o500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-manifest", "design-lock", "geometry-lock", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("design-lock-sha256", "geometry-lock-sha256"):
        parser.add_argument(f"--{name}", required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
