"""Prepare role-blind native quality pilot crops from exact cached Lyon RGB rows."""

import argparse
import json
import os
import secrets
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml import audit_e347_lyon_m2_nominal_scale as native
from scripts.ml.audit_e360_lyon_m5_contexts import tile_vectors


LOCK_SHA = "3bc946214d8138ba8b5cb2efb325b10849569e0c8f729afbc4f2cae3aa22659a"
STRUCTURE = Path("outputs/mask-error-driven-loop-20261205/e353-lyon-m5-structural.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_file(path, digest, *, private=True):
    require(
        path.is_file()
        and not path.is_symlink()
        and (not private or not path.stat().st_mode & 0o077),
        "Expected the exact local file with matching privacy",
    )
    require(native.streamed_sha(path) == digest, "Pinned file digest changed")
    return path


def verified_json(path, digest, *, private=True):
    return json.loads(verified_file(path, digest, private=private).read_bytes())


def crop_geometry(context, source, mpp, side):
    center = np.asarray(context["center_tiff_edge_xy"], dtype=float)
    geometric_lo = (center * mpp - side / 2) / mpp
    geometric_hi = (center * mpp + side / 2) / mpp
    lo, hi = np.floor(geometric_lo).astype(int), np.ceil(geometric_hi).astype(int)
    outer_lo, outer_hi = np.asarray(context["maximum_bounds_xyxy"]).reshape(2, 2)
    require(
        center.shape == (2,)
        and np.all(np.isfinite(center))
        and np.max(np.abs((geometric_lo + geometric_hi) / 2 - center)) <= 1e-10
        and np.all(outer_lo >= 0)
        and np.all(outer_lo <= lo)
        and np.all(lo < hi)
        and np.all(hi <= outer_hi)
        and np.all(outer_hi <= source["native_shape_xy"]),
        "Fixed narrow bounds must preserve and fit the original context center",
    )
    return [int(v) for v in np.r_[lo, hi]], [
        int(v) for v in np.r_[lo - outer_lo, hi - outer_lo]
    ]


def crop_case(case, args, policy, output):
    pins = policy[case]
    geometry = verified_json(getattr(args, f"{case}_geometry"), pins["geometry_sha256"])
    manifest_path = getattr(args, f"{case}_manifest")
    manifest = verified_json(manifest_path, pins["manifest_sha256"])
    receipt_path = getattr(args, f"{case}_transport_receipt")
    receipt = verified_json(receipt_path, pins["receipt_sha256"])
    mpp = policy["geometry"]["nominal_mpp"]
    rule = policy["geometry"]["hypothesis"]
    side = policy["geometry"]["nominal_side_um"]
    require(
        geometry["experiment"] == manifest["experiment"] == pins["experiment"]
        and geometry["native_reads_qualified"] is True
        and set(geometry["contexts"])
        == set(manifest["contexts"])
        == set(native.CONTEXT_IDS)
        and [
            row["mpp_nominal"]
            for row in geometry["mpp_hypotheses"]
            if row["id"] == rule
        ]
        == [mpp]
        and manifest["geometry_sha256"] == pins["geometry_sha256"]
        and manifest["transport_receipt_sha256"] == pins["receipt_sha256"]
        and receipt.get("geometry_sha256", receipt.get("plan_sha256"))
        == pins["geometry_sha256"],
        "Original verified native geometry, scoring crop manifest or receipt moved",
    )
    source = geometry["source"]
    if case == "m2":
        offsets, counts = native.raw_tile_layout(
            verified_file(args.m2_tile_arrays, pins["tile_arrays_sha256"])
        )
    else:
        structure = verified_json(STRUCTURE, pins["structure_sha256"], private=False)
        offsets, counts = tile_vectors(
            args.m5_tile_offsets, args.m5_tile_counts, structure["native_tiff"]
        )
    for row in receipt["ranges"]:
        path = receipt_path.parent / row["file"]
        require(
            path.is_file()
            and not path.is_symlink()
            and not path.stat().st_mode & 0o077,
            "Exact cached RGB source fragment must remain owner-only",
        )
    original_rows = native.checked_ranges(geometry, receipt, receipt_path.parent)
    full_bytes = sum(hi - lo for lo, hi, _ in original_rows)
    require(
        full_bytes == receipt["body_bytes"] == geometry["native_bytes"],
        "Full context bytes changed",
    )
    packet = output / f"P{secrets.token_hex(6)}"
    packet.mkdir(mode=0o700)
    fields, mapping, dims, parts = [], {}, [], []
    for name in native.CONTEXT_IDS:
        ctx, original = geometry["contexts"][name], manifest["contexts"][name]
        full_bounds = ctx["maximum_bounds_xyxy"]
        require(
            original["maximum_bounds_xyxy"] == full_bounds
            and original["native_tile_row_registration_verified"] is True
            and original["native_context_png"] == f"{name}.png",
            "Original RGB no longer binds to the nominal registration",
        )
        bounds, within_original = crop_geometry(ctx, source, mpp, side)
        fragments = list(native.context_fragments(bounds, source, offsets, counts))
        parts.extend(fragments)
        rgb = native.assemble_rgb(
            {"maximum_bounds_xyxy": bounds, "fragments": fragments},
            original_rows,
            source,
        )
        cached_path = verified_file(
            manifest_path.parent / original["native_context_png"],
            original["native_context_sha256"],
        )
        with Image.open(cached_path) as cached:
            require(
                cached.mode == "RGB"
                and list(cached.size) == original["rgb_dimensions_xy"]
                and np.array_equal(np.asarray(cached.crop(within_original)), rgb),
                "Subcrop does not exactly match the prior approved RGB",
            )
        alias = f"F{secrets.token_hex(6)}"
        png = packet / f"{alias}.png"
        dimensions = [int(x) for x in rgb.shape[1::-1]]
        Image.fromarray(rgb).save(png, format="PNG")
        png.chmod(0o600)
        with Image.open(png) as decoded:
            require(
                decoded.mode == "RGB" and np.array_equal(np.asarray(decoded), rgb),
                "Pilot crop storage is not exact RGB",
            )
        digest = native.streamed_sha(png)
        fields.append(
            {
                "alias": alias,
                "file": png.name,
                "rgb_dimensions_xy": dimensions,
                "png_sha256": digest,
            }
        )
        mapping[alias] = {
            "context_id": name,
            "rgb_bounds_xyxy": bounds,
            "png_sha256": digest,
        }
        dims.append(dimensions)
    secrets.SystemRandom().shuffle(fields)
    native.write_json(packet / "fields.json", {"fields": fields})
    merged = native.merge_fragments(parts)
    small_bytes = sum(row["bytes"] for row in merged)
    require(0 < small_bytes < full_bytes, "Proposed minimal row union must be smaller")
    return (
        {
            "capture": case.upper(),
            "full_context_rgb_bytes": full_bytes,
            "full_context_range_count": len(original_rows),
            "minimal_context_rgb_bytes_if_fetched": small_bytes,
            "minimal_context_range_count": len(merged),
            "rgb_bytes_saved_if_stopped_at_minimal_context": full_bytes - small_bytes,
            "fraction_rgb_bytes_saved_if_stopped": 1 - small_bytes / full_bytes,
            "sorted_crop_rgb_dimensions_xy": sorted(dims),
            "exact_pixel_parity_with_original_native_rgb": True,
            "source_receipt_sha256": pins["receipt_sha256"],
        },
        {
            "packet_basename": packet.name,
            "view_manifest_sha256": native.streamed_sha(packet / "fields.json"),
            "aliases": mapping,
            "full_new_transport_plan": merged,
        },
    )


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    for name in (
        "lock",
        "output",
        "m2-geometry",
        "m2-manifest",
        "m2-transport-receipt",
        "m2-tile-arrays",
        "m5-geometry",
        "m5-manifest",
        "m5-transport-receipt",
        "m5-tile-offsets",
        "m5-tile-counts",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    return parser.parse_args()


def prepare_packets(args, policy, protocol_sha):
    args.output.mkdir(mode=0o700)
    public = {}
    private = {}
    for case in ("m2", "m5"):
        public[case], private[case] = crop_case(case, args, policy, args.output)
    native.write_json(args.output / "operator-map.private.json", {"captures": private})
    native.write_json(
        args.output / "transport-and-pixel-verification.json",
        {
            "experiment": policy["experiment"],
            "scope_lock_sha256": protocol_sha,
            "nominal_side_um": policy["geometry"]["nominal_side_um"],
            "nominal_mpp": policy["geometry"]["nominal_mpp"],
            "new_network_bytes": 0,
            "captures": public,
        },
    )


def main():
    os.umask(0o077)
    args = parse_args(__doc__)
    policy = verified_json(args.lock, LOCK_SHA, private=False)
    prepare_packets(args, policy, LOCK_SHA)


if __name__ == "__main__":
    main()
