"""Freeze P22 preview landmarks using the original E368 registration policy."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import linalg

from scripts.ml import audit_e368_p13_preview_landmarks as baseline
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


LOCK_SHA = "9e46f85592cc74cff8a46d73b6a49a4286878337c57d2b7fcdb02ce765652f76"
RESULT_DIR = Path("outputs/mask-error-driven-loop-20261205")


def independent_metadata_check(path, positions, alignment_result, max_body):
    with gzip.open(positions, "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with gzip.open(path, "rb") as stream:
        content = stream.read(max_body + 1)
    require(
        len(content) <= max_body, "Author Loupe metadata exceeds the decode ceiling"
    )
    authored = json.loads(content)
    loupe = sorted(authored["oligo"], key=lambda row: (row["row"], row["col"]))
    geo = sorted(rows, key=lambda row: (int(row["array_row"]), int(row["array_col"])))
    require(
        len(geo) == len(loupe) == 4992
        and len({(p["row"], p["col"]) for p in loupe}) == 4992
        and len({r["barcode"] for r in geo}) == 4992,
        "Original author assignment does not preserve a unique full roster",
    )
    rows_and_tissue = [
        (int(r["array_row"]), int(r["array_col"]), bool(int(r["in_tissue"])))
        for r in geo
    ]
    require(
        rows_and_tissue
        == [(p["row"], p["col"], p.get("tissue", False)) for p in loupe],
        "Independently sorted oligo rows or tissue flags differ",
    )
    x = np.asarray([[p["imageX"], p["imageY"], 1.0] for p in loupe])
    y = np.asarray(
        [[int(r["pxl_col_in_fullres"]), int(r["pxl_row_in_fullres"])] for r in geo]
    )
    require(np.isfinite(x).all(), "An author frame coordinate is not finite")
    q, r = linalg.qr(x, mode="economic")
    fit = linalg.solve_triangular(r, q.T @ y).T
    reported = np.asarray(alignment_result["loupe_xy_to_geo_fullres_xy_affine"])
    require(
        np.allclose(fit, reported, rtol=0, atol=1e-7),
        "Independent QR fit disagrees with E368 inherited solve",
    )
    error = np.linalg.norm(x @ fit.T - y, axis=1)
    return {
        "independent_sorted_array_rows_and_tissue_flags_match": len(rows_and_tissue),
        "in_tissue_count": sum(t for _, _, t in rows_and_tissue),
        "loupe_tissue_flags_omitted": sum("tissue" not in p for p in loupe),
        "independent_loupe_to_geo_fit_max_pixel_residual": float(error.max()),
        "independent_loupe_to_geo_qr_max_affine_parameter_delta": float(
            np.max(np.abs(fit - reported))
        ),
        "metadata_affine_xy_determinant": float(np.linalg.det(fit[:, :2])),
        "loupe_to_geo_relation_measures_native_tiff_orientation": False,
    }


def verify_codec_union(scout, structure):
    native = structure["native_structure"]["levels"][0]
    x0, y0, x1, y1 = scout["rect_inclusive_xyxy"]
    tw, th = native["tile_size_xy"]
    cols, rows = native["tile_grid_xy"]
    expected = {
        i * cols + j
        for i in range(rows)
        for j in range(cols)
        if j * tw <= x1 and (j + 1) * tw > x0 and i * th <= y1 and (i + 1) * th > y0
    }
    ranges = scout["ranges"]
    require(
        len(ranges) == len(expected) and {r["tile_id"] for r in ranges} == expected,
        "Independent full-grid coverage found the wrong exact tiles",
    )
    for r in ranges:
        tile = r["tile_id"]
        start, n = native["tile_offsets"][tile], native["tile_bytecounts"][tile]
        require(
            (r["start"], r["end_inclusive"], r["bytes"]) == (start, start + n - 1, n),
            "Exact compressed bounds changed",
        )
    require(
        sum(native["tile_bytecounts"][i] for i in expected) == scout["bytes"],
        "Independent union byte sum changed",
    )
    return {
        "independent_full_grid_codec_union_reproduced": True,
        "exact_codec_tiles": len(expected),
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lock", "preview", "alignment", "positions", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    lock = read(args.lock, LOCK_SHA)
    pins = lock["pins"]
    require(
        hash_file(Path(baseline.__file__)) == pins["e368_preview_worker"],
        "Inherited E368 landmark worker changed",
    )
    e377 = read(
        RESULT_DIR / "e377-p22-held-spot-selection.json", pins["e377_frozen_spots"]
    )
    e382 = read(
        RESULT_DIR / "e382-p22-structure-continuation.json",
        pins["e382_native_structure"],
    )
    e343 = read(
        RESULT_DIR / "e343-lyon-m2-registration-lock.json", pins["e343_template_policy"]
    )
    e346 = read(
        RESULT_DIR / "e346-lyon-m2-roi-registration-lock.json", pins["e346_roi_policy"]
    )
    require(
        e377["status"] == "qualified_exact_held_roles_native_registration_pending"
        and e382["status"] == "verified_level_zero_and_ome_metadata"
        and e382["conditional_next_preview_asset"]
        == {"url": lock["preview"]["url"], "bytes": lock["preview"]["compressed_bytes"]}
        and e382["conditional_next_alignment_asset"]
        == {
            "url": lock["alignment"]["url"],
            "bytes": lock["alignment"]["compressed_bytes"],
        },
        "Prior exact P22 author scope changed",
    )
    for path in (args.preview, args.alignment):
        headers = path.with_suffix(path.suffix + ".headers").read_text().splitlines()
        require(
            sum(line.startswith("HTTP/") for line in headers) == 1,
            "A response contains a redirect or extra HTTP envelope",
        )
    receipt = {
        key: baseline.verify_transport(getattr(args, key), lock[key])
        for key in ("preview", "alignment")
    }
    require(
        sum(x["bytes"] for x in receipt.values())
        == lock["total_exact_approved_body_bytes"],
        "Unexpected preview byte scope",
    )
    caller = {
        "selected": {
            "files": {
                "spatial_tissue_positions.csv.gz": e377["transport"][
                    "exact_geo_metadata_bodies"
                ]["spatial_tissue_positions.csv.gz"]
            }
        },
        "official_geo_scales": e377["official_geo_scales"],
        "coordinate_only_eligibility": e377["coordinate_only_eligibility"],
    }
    cap = lock["alignment"]["maximum_decoded_bytes"]
    alignment = baseline.align_sidecars(args.alignment, args.positions, caller, cap)
    independent = independent_metadata_check(
        args.alignment, args.positions, alignment, cap
    )
    png, size = baseline.decode_preview(
        args.preview.read_bytes(), lock["preview"]["compressed_bytes"], e343["source"]
    )
    with Image.open(io.BytesIO(png)) as image:
        plan = baseline.landmark_plan(np.asarray(image), caller, e382, e343, e346)
    scout = plan.get("candidate_scout")
    write(
        args.output,
        {
            "experiment": "E384",
            "protocol_sha256": LOCK_SHA,
            "accepted_exact_author_payloads": receipt,
            "accepted_author_payload_bytes": sum(x["bytes"] for x in receipt.values()),
            "author_preview_dimensions_xy": size,
            "author_preview_png_sha256": hashlib.sha256(png).hexdigest(),
            "loupe_geometry": alignment,
            "independent_author_metadata_check": independent,
            "landmark_plan": plan,
            "independent_codec_union_check": verify_codec_union(scout, e382)
            if scout
            else None,
            "native_tiff_image_payload_bytes_read": 0,
            "native_image_transform_verified": False,
            "model_inference_performed": False,
        },
    )


if __name__ == "__main__":
    main()
