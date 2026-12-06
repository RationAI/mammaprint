"""Export sealed E330 native RGB and map cores plus an opaque H&E-only reader packet."""

from __future__ import annotations

import argparse
import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from preprocessing.slide_statistics import file_digest, write_json
from scripts.preprocessing.prepare_e99_ilc_native import (
    checked_json,
    native_frames,
    png_geometry,
)
from scripts.preprocessing.screen_e99_ilc_controls import encode_outputs


E330_VERIFICATION = "d4a3b92292589c72ed5e7ebcd5938d16a0086325069fb8e0f967a220d8bcf6f4"
E330_FIELDS = "bc1c6a8d2f014f90748753c0fee2807799f3ef2869ec8e544d54575212f99e6f"
REFERENCE_LABEL_SHA = "c9a33b62fbf55f285ee4d664703fff01e46be7d124f18a2d80273b07e8002e80"
SAMPLER_SHA = "698604ebf41c0957d68c8d6b745ed5e37f495de14c8952670cb9d31e3d10ccee"
OVERVIEW_UM = 1344
CENTER_UM = 217.5
VIEW_SIDE = 620
READBACK_SIDE = 64


def loaded_inputs(args):
    registration = checked_json(args.verified / "verification.json", E330_VERIFICATION)
    sealed = checked_json(args.verified / "private-fields.json", E330_FIELDS)
    native = checked_json(args.verified / "native-member.json", registration["native_receipt_sha256"])
    if (
        registration["status"] != "native_geometry_and_first_five_interval_pairs_verified"
        or registration["private_field_lock_sha256"] != sealed["field_lock_sha256"]
        or sealed["donor"] != "ST65"
        or registration["eligibility"]["identical_opaque_native_probe_reads"] != 10
        or registration["map_origin_native_xy"] != [0, 0]
    ):
        raise ValueError("An E330 native eligibility or map registration check failed")
    fields = sealed["fields"]
    expected = [(i, role) for i in range(1, 6) for role in ("mixed", "map_stroma_only")]
    if [(row["pair"], row["group"]) for row in fields] != expected or len({row["alias"] for row in fields}) != 10:
        raise ValueError("The handoff requires all ten E330 fields in their existing pair order")
    slide = args.verified / "ST65.ndpi"
    if (
        file_digest(slide) != native["sha256"]
        or file_digest(args.map) != REFERENCE_LABEL_SHA
        or list(png_geometry(args.map)) != registration["map_size_xy"]
        or file_digest(args.sampler) != SAMPLER_SHA
    ):
        raise ValueError("A pinned E330 source slide, original map or sampler changed")
    return registration, native, fields, slide


def render_reader_panel(image, edges, alias, destination):
    overview = image.resize((VIEW_SIDE, VIEW_SIDE), Image.Resampling.LANCZOS)
    center = image.transform(
        (VIEW_SIDE, VIEW_SIDE), Image.Transform.EXTENT, tuple(edges), Image.Resampling.BICUBIC,
    )
    with Image.new("RGB", (2 * VIEW_SIDE + 32, VIEW_SIDE + 56), "white") as panel:
        left, right, top = 8, VIEW_SIDE + 24, 44
        panel.paste(overview, (left, top))
        panel.paste(center, (right, top))
        draw = ImageDraw.Draw(panel)
        draw.text((left, 10), f"{alias}   Overview 1,344 um", fill="black", font_size=20)
        draw.text((right, 10), "Center 217.5 um", fill="black", font_size=20)
        panel.save(destination, compress_level=2)
    overview.close()
    center.close()


def export_context(slide, row, mpp, dimensions, path, reader_panel, reader_alias):
    low, high = np.asarray(row["native_context_bounds_xyxy"], dtype=int).reshape(2, 2)
    center = np.asarray(row["center_native_xy"])
    edges = np.asarray(row["native_assessment_core_edges_xyxy"]) - np.tile(low, 2)
    shape = tuple(map(int, high - low))
    if (
        (low < 0).any() or (high > dimensions).any()
        or (edges[:2] < 0).any() or (edges[2:] > high - low).any()
        or not np.allclose((edges[2:] - edges[:2]) * mpp, CENTER_UM, rtol=0, atol=1e-10)
        or not np.allclose(edges.reshape(2, 2).mean(axis=0), center - low, rtol=0, atol=1e-10)
        or np.any((high - low) * mpp < OVERVIEW_UM)
        or np.any((high - low) * mpp > OVERVIEW_UM + 2 * mpp)
    ):
        raise ValueError("The sealed native context or assessment bounds changed")
    with slide.read_region(tuple(map(int, low)), 0, shape) as rgba:
        if rgba.getchannel("A").getextrema() != (255, 255):
            raise ValueError("A sealed field has incomplete native image coverage")
        with rgba.convert("RGB") as rgb:
            rgb.save(path, compress_level=1)
            render_reader_panel(rgb, edges, reader_alias, reader_panel)
    origin = np.floor(center - READBACK_SIDE / 2).astype(int)
    x, y = map(int, origin - low)
    with (
        Image.open(path) as saved,
        slide.read_region(tuple(map(int, origin)), 0, (READBACK_SIDE, READBACK_SIDE)) as probe,
        saved.crop((x, y, x + READBACK_SIDE, y + READBACK_SIDE)) as exported,
        probe.convert("RGB") as probe_rgb,
    ):
        if (
            saved.mode != "RGB" or saved.size != shape or probe.getchannel("A").getextrema() != (255, 255)
            or exported.tobytes() != probe_rgb.tobytes()
        ):
            raise ValueError("Lossless native PNG differs from independent center pixels")
    return list(shape)


def run(args):
    import openslide

    if args.output.exists() or args.output.parent.stat().st_mode & 0o077:
        raise ValueError("Use a new owner-only handoff folder under a private directory")
    registration, native, fields, slide_path = loaded_inputs(args)
    ordering = [row["alias"] for row in fields]
    secrets.SystemRandom().shuffle(ordering)
    blind_order = {alias: f"R-{secrets.token_hex(4).upper()}" for alias in ordering}
    if len(set(blind_order.values())) != 10:
        raise RuntimeError("Opaque alias collision")
    with TemporaryDirectory(prefix=".e333-handoff-", dir=args.output.parent) as temp:
        temp = Path(temp)
        bundle = temp / "packet"
        model, blind, restricted = (bundle / k for k in ("model", "blind", "restricted"))
        for path in (model, blind, restricted):
            path.mkdir(parents=True)
        labels = [{"alias": row["alias"], "label_bbox_map_xyxy": row["label_bbox_map_xyxy"]} for row in fields]
        pal = temp / "palette.rgb"
        command = [str(args.sampler), str(args.map), str(pal), str(temp / "unused.index"), "1", "1"]
        encode_outputs(command, pal, temp, model, labels)
        shape_counts = set()
        records = []
        with openslide.OpenSlide(slide_path) as slide:
            dims, mpp = native_frames(slide)
            if dims.tolist() != registration["native_size_xy"] or mpp.tolist() != registration["native_mpp_xy"]:
                raise ValueError("The native scanner geometry differs from verified E330")
            for row, label in zip(fields, labels, strict=True):
                alias = row["alias"]
                name = f"{alias}-context.png"
                opaque = blind_order[alias]
                shape = export_context(slide, row, mpp, dims, model / name, blind / f"{opaque}.png", opaque)
                shape_counts.add(tuple(shape))
                bbox = np.asarray(row["label_bbox_map_xyxy"]).reshape(2, 2)
                with Image.open(model / label["label_file"]) as lab:
                    if lab.mode != "L" or lab.size != tuple(bbox[1] - bbox[0]) or lab.getextrema()[1] > 4:
                        raise ValueError("Exact registered class PNG format changed")
                records.append({
                    "alias": alias, "native_context_png": name, "native_context_sha256": file_digest(model / name),
                    "label_file": label["label_file"], "label_sha256": label["label_sha256"],
                })
        write_json(model / "manifest.json", {
            "schema_version": 1, "e330_fields_sha256": E330_FIELDS,
            "e330_verification_sha256": E330_VERIFICATION, "fields": records,
        })
        shown = [{"alias": opaque, "view": f"{opaque}.png", "sha256": file_digest(blind / f"{opaque}.png")}
                 for opaque in blind_order.values()]
        write_json(blind / "manifest.json", {"schema_version": 1, "fields": shown})
        (blind / "README.md").write_text(
            "# H&E field quality read\n\n"
            "Each PNG shows an overview on the left and its exact centered field on the right. "
            "Read every opaque alias. Mark `pass` if the center is evaluable and fully shown. "
            "Otherwise mark `abstain` and name the reason as `not_evaluable`, `artifact`, "
            "or `position_incomplete`. Use an artifact flag when the artifact prevents an evaluable read. "
            "Record visible limitations briefly. Do not assign a diagnosis or guess a field's role.\n",
            encoding="utf-8",
        )
        blind_sha = file_digest(blind / "manifest.json")
        model_sha = file_digest(model / "manifest.json")
        key = restricted / "alias-key.json"
        write_json(key, {
            "schema_version": 1, "e330_fields_sha256": E330_FIELDS, "e330_verification_sha256": E330_VERIFICATION,
            "e333_manifest_sha256": model_sha, "blind_manifest_sha256": blind_sha,
            "native_slide_sha256": native["sha256"], "canonical_to_opaque": blind_order,
        })
        write_json(restricted / "handoff-receipt.json", {
            "experiment": "E333", "schema_version": 1, "field_count": len(records),
            "e330_fields_sha256": E330_FIELDS, "e330_verification_sha256": E330_VERIFICATION,
            "e333_manifest_sha256": model_sha, "blind_manifest_sha256": blind_sha,
            "alias_key_sha256": file_digest(key), "native_slide_sha256": native["sha256"],
            "original_map_sha256": REFERENCE_LABEL_SHA, "native_context_sizes_xy": sorted(shape_counts),
            "native_context_probe_rgb_matches": len(records), "assessment_core_um": CENTER_UM,
            "h_and_e_reader_status": "awaiting_separate_blind_read", "model_scores_computed": False,
        })
        args.output.mkdir(mode=0o700)
        try:
            os.replace(bundle, args.output)
        except OSError:
            args.output.rmdir()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("verified", "map", "sampler", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    os.umask(0o077)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
