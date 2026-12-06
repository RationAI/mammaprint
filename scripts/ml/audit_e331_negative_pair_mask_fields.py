"""Select fixed local xOpat field requests for the E324 crossing pair."""

from __future__ import annotations

import argparse
import json
import os
import stat
from fractions import Fraction
from hashlib import file_digest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

from scripts.ml import acquire_e301_registered_control_overviews as registration
from scripts.ml import audit_e300_mask_only_control_fields as historic
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys


LOCK_SHA = "84d9886555ae1c4b488361cee868901fb9b66fb03f1f6f3797f0f1ea38cc0803"


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pin(path, expected, private=False):
    info = path.lstat()
    historic.check(
        stat.S_ISREG(info.st_mode) and sha(path) == expected, "Pinned input changed"
    )
    if private:
        historic.check(
            info.st_uid == os.getuid() and not info.st_mode & 0o077,
            "Expected protected owner-only input",
        )
    return path


def read(path, expected, private=False):
    return json.loads(pin(path, expected, private).read_bytes())


def write(path, data):
    with path.open("x") as out:
        json.dump(data, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def choose_pair(lattice, centers, n, high, low, tissue_hist, cancer_hist):
    support = (n >= 12) & (2 * high >= n)
    targets = np.flatnonzero(support & (2 * low >= high))
    comparators = np.flatnonzero(support & (4 * (high - low) >= 3 * high))
    counters = {
        "complete_nonempty_candidate_squares": len(n),
        "minimum_original_tile_support_fields": int((n >= 12).sum()),
        "high_cancer_support_fields": int(support.sum()),
        "target_role_fields": len(targets),
        "comparator_role_fields": len(comparators),
        "same_dose_pairs": 0,
        "same_dose_nonoverlapping_pairs": 0,
        "also_tissue_matched_pairs": 0,
        "also_cancer_fraction_matched_pairs": 0,
        "fully_matched_pairs": 0,
    }
    by_count = {m: comparators[n[comparators] == m] for m in np.unique(n[comparators])}
    low_rate = np.divide(
        low, high, out=np.zeros(len(low), dtype=float), where=high != 0
    )
    ranked = None
    quality = None
    selected = None
    for i in targets:
        js = by_count.get(n[i], np.empty(0, dtype=np.int64))
        counters["same_dose_pairs"] += len(js)
        delta = lattice.centers_um[centers[js]] - lattice.centers_um[centers[i]]
        js = js[
            np.any(np.abs(delta) >= historic.WIDTH_UM - historic.GEOMETRY_TOL, axis=1)
        ]
        counters["same_dose_nonoverlapping_pairs"] += len(js)
        tissue_delta = np.abs(tissue_hist[js] - tissue_hist[i]).sum(axis=1)
        valid = 5 * tissue_delta <= n[i]
        js, tissue_delta = js[valid], tissue_delta[valid]
        counters["also_tissue_matched_pairs"] += len(js)
        high_delta = np.abs(high[js] - high[i])
        valid = 20 * high_delta <= n[i]
        js, tissue_delta, high_delta = js[valid], tissue_delta[valid], high_delta[valid]
        counters["also_cancer_fraction_matched_pairs"] += len(js)
        cancer_delta = np.abs(
            cancer_hist[js] * high[i] - cancer_hist[i] * high[js, None]
        ).sum(axis=1)
        divisor = high[js] * high[i]
        idx = np.flatnonzero(5 * cancer_delta <= divisor)
        counters["fully_matched_pairs"] += len(idx)
        if not len(idx):
            continue

        jj = js[idx]
        delta = lattice.centers_um[centers[jj]] - lattice.centers_um[centers[i]]
        distance = np.sum(delta**2, axis=1)
        # Restrict to best comparator for a fixed target, then compare target winners
        # by exact rational contrasts across different field denominators.
        order = np.lexsort(
            (
                centers[jj],
                distance,
                cancer_delta[idx] / divisor[idx],
                tissue_delta[idx],
                high_delta[idx],
                low_rate[jj],
            )
        )
        pos = order[0]
        k = idx[pos]
        j = js[k]
        target_low, comparator_low = (
            Fraction(int(low[t]), int(high[t])) for t in (i, j)
        )
        tissue_tv = Fraction(int(tissue_delta[k]), 2 * int(n[i]))
        cancer_tv = Fraction(int(cancer_delta[k]), 2 * int(divisor[k]))
        rank = (
            comparator_low - target_low,
            int(high_delta[k]),
            tissue_tv,
            cancer_tv,
            -int(low[i]),
            float(distance[pos]),
            int(centers[i]),
            int(centers[j]),
        )
        if ranked is None or rank < ranked:
            ranked = rank
            selected = (i, j)
            # E300 uses this tuple to format match quality, independent of rank order.
            quality = (
                -target_low,
                -int(low[i]),
                tissue_tv,
                Fraction(int(high_delta[k]), int(n[i])),
                cancer_tv,
                comparator_low - 1,
            )

    return counters, selected, quality


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "binder", "private-output", "public-output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    pins = read(args.lock, LOCK_SHA)["inputs_sha256"]
    pin(Path(historic.__file__), pins["E300_shape_worker"])
    pin(Path(registration.__file__), pins["E301_registration_worker"])
    binder = read(args.binder, pins["E324_geometry_only_crossing_pair_binder"], True)
    aliases = [e["geometry_alias"] for e in binder["blinded_fields"]]
    locate = ["e322_nomination", "e322_asset_receipt", "e322_protected_path_map"]
    nomination, assets, sources = (
        read(Path(binder[k]), binder[f"{k}_sha256"], True) for k in locate
    )
    source = read(Path(sources["e291_receipt"]), pins["E291_source_metadata_receipt"])[
        "source_sha256"
    ]
    geometry = pin(Path(binder["geometry_file"]), pins["E324_geometry"], True)
    historic.check(
        binder["geometry_sha256"] == pins["E324_geometry"], "Protected geometry changed"
    )
    pair_no = binder["source_nomination_ordinal"]
    expected_aliases = {f"pair-{pair_no:02d}-{role}" for role in ("miss", "control")}
    historic.check(
        len(aliases) == 2 and set(aliases) == expected_aliases,
        "Crossing pair aliases changed",
    )
    row_by_role = nomination["private_pairs"]["nominated"][pair_no - 1]["rows"]
    expected = {a["arm"]: a for a in assets["assets"] if a["nomination"] == pair_no}
    slide_names = {r["slide"] for r in row_by_role.values()}
    original = pin(
        Path(sources["original_tiling"]) / "slides.parquet",
        source["original_tiling_slides"],
    )
    names = [
        p
        for p in pq.read_table(original, columns=["path"])["path"].to_pylist()
        if Path(p).stem in slide_names
    ]
    native_columns = [
        "path",
        "level",
        "extent_x",
        "extent_y",
        "downsample",
        "mpp_x",
        "mpp_y",
    ]
    metadata = {
        Path(r["path"]).stem: r
        for r in pq.read_table(
            original, columns=native_columns, filters=[("path", "in", names)]
        ).to_pylist()
    }
    historic.check(
        len(names) == len(metadata) == 2 and set(metadata) == slide_names,
        "Exact native slide metadata missing",
    )

    blinded = []
    requests = []
    with (
        np.load(geometry, allow_pickle=False) as g,
        patch.object(historic, "choose_pair", choose_pair),
    ):
        for i, alias in enumerate(aliases, 1):
            role = alias.split("-")[-1]
            row, expected_row = row_by_role[role], expected[role]
            xy, pitch, tissue, masks = (
                g[f"{alias}_{key}"] for key in ("xy", "mpp", "tissue", "masks")
            )
            digest = coordinate_digest(native_keys(xy))
            native = metadata[row["slide"]]
            historic.check(
                digest == expected_row["expected_original_coordinate_sha256"]
                and len(xy)
                == row["count"]
                == expected_row["expected_original_coordinate_rows"]
                and native["level"] == 2
                and np.array_equal(pitch, [native["mpp_x"], native["mpp_y"]])
                and np.all(np.isfinite(tissue) & (tissue >= 0) & (tissue <= 1))
                and np.all(np.isfinite(masks) & (masks >= 0) & (masks <= 1)),
                "Original coordinate, pitch or mask coverage differs",
            )
            support, quality, fields = historic.select_fields(xy, pitch, tissue, masks)
            if quality is not None:
                quality["low_epithelial_fraction_contrast"] = (
                    quality["target_low_epithelial_fraction_of_high_cancer"]
                    + quality["comparator_high_epithelial_fraction_of_high_cancer"]
                    - 1
                )
            blinded.append(
                {
                    "original_tile_rows": len(xy),
                    "candidate_support": support,
                    "match_quality": quality,
                }
            )
            if fields is None:
                continue
            extent = np.asarray([native["extent_x"], native["extent_y"]])
            for f in fields:
                bounds = np.asarray(f["protected_native_l2_outward_request_xyxy"])
                historic.check(
                    np.all(bounds[:2] >= 0) and np.all(bounds[2:] <= extent),
                    "Original L2 bounds are outside the stored slide extent",
                )
            requests.append(
                {
                    "control_slot": i,
                    "private_original_wsi_locator": native["path"],
                    "original_tile_coordinate_digest": digest,
                    "original_l2_mpp_xy": pitch.tolist(),
                    "stored_native_l2_downsample": float(native["downsample"]),
                    "stored_l2_extent_xy": extent.tolist(),
                    "fields": fields,
                }
            )

    matched = len(requests)
    caps = {
        "metadata_requests": matched,
        "metadata_bytes_cap": registration.METADATA_CAP * matched,
        "image_requests": 4 * matched,
        "image_bytes_cap": 2
        * matched
        * (registration.CROP_CAP + registration.ANCHOR_CAP),
    }
    private = {
        "experiment": "E331",
        "lock_sha256": LOCK_SHA,
        "metadata_then_pixels_separately_authorized": True,
        "matched_control_requests": requests,
        "metadata_and_crop_budget": caps,
        "reader_inputs_exclude": binder["reader_inputs_exclude"],
        "registration_note": "Check original identity, L2 pitch, both pyramid extents and actual L0/L2 transform against source metadata before binding exact anchor origins. Use E301 centered anchors and image-registration gates.",
    }
    parent = args.private_output.parent.lstat()
    historic.check(
        stat.S_ISDIR(parent.st_mode)
        and stat.S_IMODE(parent.st_mode) == 0o700
        and parent.st_uid == os.getuid(),
        "Expected owner-private output directory",
    )
    write(args.private_output, private)
    write(
        args.public_output,
        {
            "experiment": "E331",
            "lock_sha256": LOCK_SHA,
            "matched_slides": matched,
            "input_slides": 2,
            "matched_fields": matched * 2,
            "registered_anchor_requests": matched * 2,
            "complete_four_field_design": matched == 2,
            "match_support_blinded_order": sorted(
                blinded, key=lambda x: json.dumps(x, sort_keys=True)
            ),
            "proposed_transfer_caps": caps,
            "owner_private_request_sha256": sha(args.private_output),
            "body_or_network_reads": 0,
            "original_mask_only_scope": True,
        },
    )


if __name__ == "__main__":
    main()
