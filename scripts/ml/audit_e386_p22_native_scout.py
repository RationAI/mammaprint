"""Verify the frozen P22 native scout with the original eight-orientation matcher."""

import argparse
import gzip
import hashlib
import http.client
import io
import os
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
from scipy import ndimage

from scripts.ml import audit_e370_p13_native_scout as original
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


LOCK_SHA = "35b24d714b291f5f7a7b262541bbb4cd68ac2a69622bdaff70023299ec5e8435"
RECEIPTS = Path("outputs/mask-error-driven-loop-20261205")


def load_inputs(lock, preview_path):
    pins = lock["pins"]
    require(
        hash_file(Path(original.__file__)) == pins["e370_scout_worker"],
        "Independent Deflate, coverage and scope helpers changed",
    )
    read(RECEIPTS / "e377-p22-held-spot-selection.json", pins["e377_held_spot_roles"])
    e382 = read(
        RECEIPTS / "e382-p22-structure-continuation.json", pins["e382_tile_index"]
    )
    e384 = read(
        RECEIPTS / "e384-p22-preview-landmarks.json", pins["e384_original_abstention"]
    )
    e385 = read(RECEIPTS / "e385-p22-landmark-separation.json", pins["e385_scout_plan"])
    inherited = read(
        RECEIPTS / "e343-lyon-m2-registration-lock.json",
        pins["e343_predeclared_matcher"],
    )
    native = e382["native_structure"]
    root = native["levels"][0]
    original_plan = e384["landmark_plan"]
    chosen = e385["landmark_plan"]
    scout = chosen["candidate_scout"]
    rows = scout["ranges"]
    require(
        e382["status"] == "verified_level_zero_and_ome_metadata"
        and e382["exact_source_url"] == lock["source"]
        and e382["exact_source_etag"] == lock["etag"]
        and e382["image_payload_bytes_read"] == 0
        and e385["e384_immutable_abstention_sha256"] == pins["e384_original_abstention"]
        and e385["native_tiff_image_payload_bytes_read"] == 0
        and not e385["lattice_roles_changed"]
        and original_plan["status"] == "abstained_before_native_reads"
        and chosen["exact_preview_centers_xy"]
        == original_plan["exact_preview_centers_xy"]
        and all(
            chosen["landmarks"][role] == original_plan["landmarks"][role]
            for role in ("scout_fit", "fit_1", "holdout_1", "holdout_2")
        )
        and chosen["status"] == "qualified_bounded_compressed_tile_scout"
        and sum(row["bytes"] for row in rows)
        == scout["bytes"]
        == lock["approved_scout_bytes"]
        and [[r["start"], r["end_inclusive"]] for r in rows] == lock["ranges"]
        and all(
            row["end_inclusive"] - row["start"] + 1
            == row["bytes"]
            == root["tile_bytecounts"][row["tile_id"]]
            and row["start"] == root["tile_offsets"][row["tile_id"]]
            for row in rows
        ),
        "Exact E382/E384/E385 source, roles or byte scope changed",
    )
    cap = inherited["source"]["preview_max_expanded_bytes"]
    require(
        hash_file(preview_path)
        == e384["accepted_exact_author_payloads"]["preview"]["sha256"],
        "Exact cached author preview changed",
    )
    with gzip.open(preview_path, "rb") as stream:
        png = stream.read(cap + 1)
    require(
        len(png) <= cap
        and hashlib.sha256(png).hexdigest()
        == e384["author_preview_png_sha256"]
        == e385["author_preview_png_sha256"],
        "Exact author preview changed after decode",
    )
    with Image.open(io.BytesIO(png)) as image:
        require(
            list(image.size) == e385["author_preview_dimensions_xy"],
            "Wrong preview size",
        )
        preview = original.darkness(np.asarray(image))
    binding = {
        "source": {
            "native_shape_xy": native["ome_dimensions_xy"],
            "geo_hires_scalef": e384["loupe_geometry"]["geo_hires_scalef"],
        },
        "landmarks": inherited["landmarks"],
    }
    return native, e385, inherited, binding, preview


def acquire(lock, raw, rows):
    endpoint = urlsplit(lock["source"])
    require(
        endpoint.scheme == "https"
        and endpoint.netloc == "ftp.ebi.ac.uk"
        and not endpoint.query
        and not endpoint.fragment,
        "Exact public EBI HTTPS origin is required",
    )
    require(
        raw.is_dir() and not raw.is_symlink() and not any(raw.iterdir()),
        "Use fresh scratch",
    )
    connection = http.client.HTTPSConnection(endpoint.netloc, timeout=35)
    accepted = []
    try:
        for row in rows:
            lo, hi, size = (row[k] for k in ("start", "end_inclusive", "bytes"))
            expected = f"bytes {lo}-{hi}/{lock['size']}"
            connection.request(
                "GET",
                endpoint.path,
                headers={
                    "Range": f"bytes={lo}-{hi}",
                    "If-Match": lock["etag"],
                    "Accept-Encoding": "identity",
                },
            )
            with connection.getresponse() as response:
                require(
                    response.status == 206
                    and response.getheader("Content-Range") == expected
                    and response.getheader("Content-Length") == str(size)
                    and response.getheader("Content-Encoding", "identity") == "identity"
                    and response.getheader("ETag") == lock["etag"],
                    "Same-origin conditional exact 206 refused before accepting any response body",
                )
                headers = (
                    "HTTP/1.1 206 Partial Content\n"
                    f"Content-Range: {expected}\nContent-Length: {size}\n"
                    f"Content-Encoding: identity\nETag: {response.getheader('ETag')}\n"
                )
                body = response.read(size)
            require(len(body) == size, "Exact scout response body is truncated")
            stem = raw / f"tile-{row['tile_id']}"
            stem.with_suffix(".deflate").write_bytes(body)
            stem.with_suffix(".headers").write_text(headers)
            accepted.append(row)
    except (OSError, http.client.HTTPException, ValueError) as error:
        return {
            "status": "abstained_after_native_scout_transport_failure",
            "failed_range": row,
            "accepted_ranges_before_failure": accepted,
            "accepted_native_body_bytes": sum(item["bytes"] for item in accepted),
            "attempted_native_body_bytes": sum(item["bytes"] for item in accepted)
            + row["bytes"],
            "literal_error": f"{type(error).__name__}: {error}",
        }
    finally:
        connection.close()
    return None


def score(lock, raw, native, receipt, inherited, binding, preview, matcher):
    selected = receipt["landmark_plan"]
    plan = selected["candidate_scout"]
    for row in plan["ranges"]:
        headers = (raw / f"tile-{row['tile_id']}.headers").read_text().splitlines()
        require(f"ETag: {lock['etag']}" in headers, "Cached source ETag changed")
    rgb, accepted = original.pixels_in_rect(lock, raw, plan, native)
    scale = binding["source"]["geo_hires_scalef"]
    antialias = ndimage.gaussian_filter(
        original.darkness(rgb), sigma=0.45 / scale, truncate=3.0, mode="nearest"
    )
    geometry = inherited["geometry"]
    thresholds = inherited["registration"]
    matrices = np.asarray(geometry["candidate_matrices_xy_order"])
    rect = np.asarray(plan["rect_inclusive_xyxy"])
    shape = receipt["author_preview_dimensions_xy"]
    point = selected["landmarks"]["scout_fit"]["xy"]
    fits = [
        matcher(
            binding,
            preview,
            shape,
            point,
            matrix,
            np.zeros(2),
            geometry["scout_max_translation_preview_equivalent_px_per_axis"],
            rect,
            antialias,
        )
        for matrix in matrices
    ]
    best, second = sorted(range(len(fits)), key=lambda i: (-fits[i]["correlation"], i))[
        :2
    ]
    top = fits[best]
    margin = top["correlation"] - fits[second]["correlation"]
    eligible = (
        top["interior_peak"]
        and top["correlation"] >= thresholds["minimum_scout_correlation"]
        and margin >= thresholds["minimum_scout_margin_over_next_orientation"]
        and top["within_orientation_margin"]
        >= thresholds["minimum_scout_margin_over_next_position_outside_3_px_chebyshev"]
    )
    result = {
        "accepted_tiles": accepted,
        "accepted_native_body_bytes": sum(row["bytes"] for row in accepted),
        "attempted_native_body_bytes": lock["approved_scout_bytes"],
        "independent_deflate_decode_and_full_pixel_coverage": True,
        "native_scout_pixels": rgb.shape[0] * rgb.shape[1],
        "native_scout_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "scores_by_matrix_index": fits,
        "best_matrix_index": best,
        "best_matrix": matrices[best].tolist(),
        "orientation_margin": margin,
        "passes_scout_gate": bool(eligible),
        "status": "abstained_after_native_scout",
    }
    if eligible:
        rounded = np.rint(top["translation_xy_preview_equivalent"]).astype(int)
        scope = original.confirmation_plan(
            native,
            receipt,
            selected,
            matrices[best],
            rounded,
            binding,
            geometry[
                "later_max_translation_from_rounded_scout_preview_equivalent_px_per_axis"
            ],
            inherited["transport"],
        )
        result |= {
            "confirmation_plan": scope,
            "status": "qualified_scout_planned_confirmation"
            if scope["passes_original_cap"]
            else "qualified_scout_confirmation_abstained_under_original_combined_cap",
            "rounded_scout_translation_xy_preview_equivalent": rounded.tolist(),
        }
    return result


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "raw", "preview", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--acquire", action="store_true")
    args = parser.parse_args()
    lock = read(args.lock, LOCK_SHA)
    inputs = load_inputs(lock, args.preview)
    matcher = original.load_matcher(lock["pins"]["e346_matcher_worker"])
    rows = inputs[1]["landmark_plan"]["candidate_scout"]["ranges"]
    result = acquire(lock, args.raw, rows) if args.acquire else None
    if result is None:
        result = score(lock, args.raw, *inputs, matcher)
    write(
        args.output,
        {
            "experiment": "E386",
            "protocol_sha256": LOCK_SHA,
            "exact_source_url": lock["source"],
            "exact_source_etag": lock["etag"],
            "e384_original_abstention_sha256": lock["pins"]["e384_original_abstention"],
            "e385_scope_sha256": lock["pins"]["e385_scout_plan"],
            "native_transform_verified": False,
            "confirmation_native_body_bytes_read": 0,
            "model_inference_performed": False,
        }
        | result,
    )


if __name__ == "__main__":
    main()
