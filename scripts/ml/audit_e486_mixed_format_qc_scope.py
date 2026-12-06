"""Freeze and verify an outcome-blind mixed-format production-mask sample."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from scripts.ml import audit_e473_original_piqe_covariates as prior
from scripts.ml import audit_e482_production_qc_provenance as anchor
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys


ROOT = Path("outputs/mask-error-driven-loop-20261205")
LOCK_SHA = "58586720fe11a169b9780887197abbceec3a3696f7ddd80595a5ab547de1dda7"
VERIFY_SHA = "aa25710e6b1a6df28f4054462ef180bbbcc978a4e602c0b7dcbe5c58ab6af184"
CACHE_SHA = "6eb192b2c4153a2382a742004433f2223b27f9bad8e878cfe8d67445d1b9f9f8"
ANCHOR_SHA = "b81816b7cf4f79f638689d55337f298509cbb1abc98553699490cedcfbf9be35"
E467_RECEIPT_SHA = "1857f23537ec1e96c3527df165a217f9db62e9dea6053ada5be850f56e0ab688"
E467_METADATA = Path("/private/tmp/e465-visibility.3yKlPFm2/e467-reviewed-metadata")
QUOTAS = {".mrxs": 2, ".tiff": 3}
ORIGINAL_SOURCE_ROOTS = {
    ".mrxs": Path("/mnt/data/MOU/breast/mammaprint"),
    ".tiff": Path("/mnt/projects/quality_control/resampled_mammaprint"),
}
STRIPE_ROWS = 256
FIELDS = (
    "id",
    "path",
    "level",
    "stride_x",
    "stride_y",
    "tile_extent_x",
    "tile_extent_y",
    "extent_x",
    "extent_y",
    "mpp_x",
    "mpp_y",
    "downsample",
)
EXPECTED_CSV = (
    "slide_id",
    "normalized_family",
    "held_fold",
    "n_original_retained_cm5_tiles",
    "piqe_clean_mean",
    "piqe_clean_p10_linear",
    "piqe_clean_fraction_lt_0_60",
)
native, require = prior.native, prior.require


def original_candidates(path, witness, slides):
    rows = pq.read_table(native.pinned(path, witness), columns=list(FIELDS)).to_pylist()
    by_stem = defaultdict(list)
    for row in rows:
        by_stem[Path(row["path"]).stem].append(row)
    chosen = []
    for ordinal, slide in enumerate(slides):
        hits = by_stem[str(slide)]
        require(
            len(hits) == 1,
            "The original training source path does not identify a unique source",
        )
        row = hits[0]
        path = Path(row["path"])
        source_format = path.suffix.casefold()
        require(
            path.parent == ORIGINAL_SOURCE_ROOTS.get(source_format)
            and re.fullmatch(r"[A-Za-z0-9_-]+", path.stem)
            and [row[k] for k in FIELDS[2:7]] == [2, 112, 112, 224, 224]
            and all(
                type(row[k]) is int and row[k] > 0 for k in ("extent_x", "extent_y")
            )
            and all(
                math.isfinite(row[k]) and row[k] > 0
                for k in ("mpp_x", "mpp_y", "downsample")
            ),
            "The original canonical source, geometry or source format differs",
        )
        chosen.append(row | {"ordinal": ordinal, "format": source_format})
    return chosen


def select(candidates, families):
    anchor_family = str(families[anchor.TRAINING_ORDINAL])
    canonical = {form: {} for form in QUOTAS}
    for row in candidates:
        family = str(families[row["ordinal"]])
        if family != anchor_family:
            canonical[row["format"]].setdefault(family, row)
    selected, counts = (
        [candidates[anchor.TRAINING_ORDINAL] | {"process_control": True}],
        {},
    )
    for form, take in QUOTAS.items():
        rows = sorted(
            canonical[form].values(),
            key=lambda r: (r["extent_x"] * r["extent_y"], r["ordinal"]),
        )
        counts[form[1:]] = len(rows)
        ranks = [(len(rows) - 1) * rank // (take + 1) for rank in range(1, take + 1)]
        require(
            len(set(ranks)) == take,
            "A format cannot support the frozen distinct array-area ranks",
        )
        selected.extend(
            rows[k] | {"format_rank_zero_based": k, "process_control": False}
            for k in ranks
        )
    require(
        len({families[r["ordinal"]] for r in selected}) == len(selected) == 6,
        "Fresh family separation failed",
    )
    require(
        Counter(r["format"] for r in selected[1:]) == QUOTAS,
        "Fresh original format quotas changed",
    )
    return selected, counts


def roles(row):
    p = Path(row["path"])
    filename = p.with_suffix(".tiff").name
    return {
        "wsi": p.relative_to("/mnt").as_posix(),
        "qc": f"projects/mammaprint/qc_masks/Piqe_piqe_median_activity_mask_{filename}",
        "tissue": f"secure_mlflow/3/{anchor.TISSUE_RUN}/artifacts/tissue_masks/{filename}",
    }


def bounded_local_native_metadata(selected):
    wanted = {roles(row)["wsi"] for row in selected}
    evidence = native.pinned(
        E467_METADATA / "receipt.deidentified.json", E467_RECEIPT_SHA, private=True
    )
    receipt = json.loads(evidence.read_bytes())
    require(
        receipt["experiment"] == "E467" and receipt["verified_metadata_responses"] == 8,
        "Documented local authoritative native candidate cache changed",
    )
    found = {}
    for i in range(1, 9):
        path = E467_METADATA / f"metadata-{i:02d}.private.json"
        native.owner(path)
        require(
            path.stat().st_size <= 16_000,
            "An original local WSI metadata document is oversized",
        )
        records = json.loads(path.read_bytes())
        require(
            len(records) == 1, "Expected a single original local source metadata record"
        )
        for item in records:
            locator = item["id"]
            if locator in wanted:
                require(
                    locator not in found,
                    "Original local native source metadata is ambiguous",
                )
                found[locator] = {
                    "extent_xy": [item["extent"][a] for a in ("x", "y")],
                    "pitch_um_xy": [
                        item["pixel_size_nm"][a] / 1000 for a in ("x", "y")
                    ],
                    "archived_l2_extent_xy": [
                        item["levels"][2]["extent"][a] for a in ("x", "y")
                    ],
                    "archive_level2_downsample": item["levels"][2]["downsample_factor"],
                    "local_metadata_sha256": native.sha(path),
                }
    return found


def approved_local_geometry(row, metadata, control):
    extent = [row[f"extent_{a}"] for a in ("x", "y")]
    factor = row["downsample"]
    pitch = [row[f"mpp_{a}"] / factor for a in ("x", "y")]
    if row["process_control"]:
        require(
            anchor.case_receipt(roles(row))["exact_path_triplet_sha256"]
            == control["exact_path_triplet_sha256"],
            "E484 process-control route changed",
        )
        found = control["file_info"]["geometry"]["wsi"]
        record = {
            "extent_xy": found["extent_xy"],
            "pitch_um_xy": [x / 1000 for x in found["pitch_nm_xy"]],
            "archived_l2_extent_xy": extent,
            "archive_level2_downsample": factor,
            "local_metadata_sha256": ANCHOR_SHA,
        }
    else:
        record = metadata.get(roles(row)["wsi"])
    intervals = (
        [[x, x] for x in record["extent_xy"]]
        if record
        else [
            [math.floor((e - 1) * factor) + 1, math.ceil((e + 1) * factor) - 1]
            for e in extent
        ]
    )
    if record:
        require(
            record["archived_l2_extent_xy"] == extent
            and record["archive_level2_downsample"] == factor
            and all(
                abs(x / factor - e) < 1
                for x, e in zip(record["extent_xy"], extent, strict=True)
            )
            and all(
                math.isclose(x, y, rel_tol=1e-8)
                for x, y in zip(record["pitch_um_xy"], pitch, strict=True)
            ),
            "Local authoritative source geometry and original archived coordinates differ",
        )
    return {
        "archived_l2_extent_xy": extent,
        "archived_l2_pitch_um_xy": [row[f"mpp_{a}"] for a in ("x", "y")],
        "archived_l2_downsample": factor,
        "independent_exact_native_source_metadata": record,
        "conditional_native_extent_intervals_if_archive_rounding_within_one_level2_px": intervals,
        "conditional_largest_mask_shape_if_same_E484_eightfold_floored_writer": [
            b // 8 for _, b in intervals
        ],
    }


def cached_rows(
    tile_path, tile_sha, selected, expected, digests, qc, slides, families, folds
):
    source = native.pinned(tile_path, tile_sha)
    ids = {r["id"]: r for r in selected}
    table = ds.dataset(source).to_table(
        columns=["slide_id", "x", "y", "blur_overlap", "tissue_overlap"],
        filter=ds.field("slide_id").isin(sorted(ids)),
        use_threads=False,
    )
    keys = table["slide_id"].to_numpy(zero_copy_only=False)
    require(set(ids) == set(keys), "Original selected coordinate rows are incomplete")
    data = {}
    for key, row in ids.items():
        ordinal = row["ordinal"]
        filtered = keys == key
        xy = np.column_stack(
            [table[k].to_numpy(zero_copy_only=False)[filtered] for k in ("x", "y")]
        )
        packed = native_keys(xy)
        order = np.argsort(packed)
        check = coordinate_digest(packed[order])
        require(
            len(packed) == expected[ordinal] == len(set(packed.tolist()))
            and check == digests[ordinal].decode(),
            "Exact original selected CM5 coordinate witness changed",
        )
        clean, tissue = (
            table[n].to_numpy(zero_copy_only=False)[filtered].astype(np.float64)
            for n in ("blur_overlap", "tissue_overlap")
        )
        match = qc[str(slides[ordinal])]
        require(
            match["normalized_family"] == str(families[ordinal])
            and int(match["held_fold"]) == folds[ordinal]
            and int(match["n_original_retained_cm5_tiles"]) == len(packed)
            and np.all(np.isfinite(clean) & (clean > 0.50) & (clean <= 1))
            and np.all(np.isfinite(tissue) & (tissue > 0.25) & (tissue <= 1))
            and prior.primary_stats(clean)
            == tuple(float(match[k]) for k in EXPECTED_CSV[-3:]),
            "Original stored overlap values or E473 aggregate failed",
        )
        data[ordinal] = {
            "original_retained_coordinate_rows": len(packed),
            "exact_original_coordinate_digest": check,
            "original_ordered_stored_QC_clean_float64_sha256": hashlib.sha256(
                clean[order].astype("<f8").tobytes()
            ).hexdigest(),
            "original_ordered_stored_tissue_positive_float64_sha256": hashlib.sha256(
                tissue[order].astype("<f8").tobytes()
            ).hexdigest(),
            "nonconstant_original_QC_overlap": bool(np.min(clean) < np.max(clean)),
            "nonconstant_original_tissue_overlap": bool(
                np.min(tissue) < np.max(tissue)
            ),
        }
    return data


def run(args):
    native.owner(args.out, directory=True)
    native.pinned(ROOT / "e486-mixed-format-production-mask-protocol.md", LOCK_SHA)

    def read(name, sha):
        return json.loads(native.pinned(ROOT / name, sha).read_bytes())

    checked = read("e473-original-cm5-piqe-verification.json", VERIFY_SHA)
    control = read("e482-production-qc-geometry-result.json", ANCHOR_SHA)
    require(
        checked["repeated_original_scope_records_equal_bytes"]
        and checked["original_CM5_training_QC"]["private_original_piqe_table_sha256"]
        == CACHE_SHA,
        "Exact prior QC-cache coverage changed",
    )
    paths, witness, slides, folds, families, expected, digests = prior.load_scope()
    original = paths["original_tiling"]
    selected, eligible = select(
        original_candidates(
            original / "slides.parquet", witness["original_tiling_slides"], slides
        ),
        families,
    )
    with native.pinned(args.qc, CACHE_SHA, private=True).open(
        newline="", encoding="utf-8"
    ) as stream:
        csv_read = csv.DictReader(stream)
        require(
            tuple(csv_read.fieldnames) == EXPECTED_CSV,
            "Unexpected E473 crop-level input schema",
        )
        qc = {row["slide_id"]: row for row in csv_read}
    require(
        set(qc) == set(slides),
        "Expected complete exact one-row-per-slide E473 QC cache",
    )
    metadata = bounded_local_native_metadata(selected)
    qct = cached_rows(
        original / "tiles.parquet",
        witness["original_tiling_tiles"],
        selected,
        expected,
        digests,
        qc,
        slides,
        families,
        folds,
    )
    members = []
    for row in selected:
        i = row["ordinal"]
        members.append(
            {
                "original_training_ordinal": i,
                "accession_family": str(families[i]),
                "source_format": row["format"][1:],
                "original_production_raster_locators": roles(row),
                "process_control": row["process_control"],
                "geometry_evidence": approved_local_geometry(row, metadata, control),
                "stored_overlap_witness": qct[i],
            }
        )
    plan = args.out / "exact-sources.private.json"
    native.write(
        plan,
        {
            "experiment": "E486",
            "protocol_sha256": LOCK_SHA,
            "E473_verification_sha256": VERIFY_SHA,
            "E482_anchor_geometry_sha256": ANCHOR_SHA,
            "members": members,
        },
    )
    widths, cells = [], []
    for member in members:
        w, h = member["geometry_evidence"][
            "conditional_largest_mask_shape_if_same_E484_eightfold_floored_writer"
        ]
        widths.append(w)
        cells.append(w * h)
    result = {
        "experiment": "E486",
        "status": "verified_outcome_blind_roster_and_exact_original_overlap_inputs",
        "protocol_sha256": LOCK_SHA,
        "original_E14_and_E473_training_eligible_slides": len(slides),
        "original_TIFF_and_MRXS_formats_verified": True,
        "canonical_source_families_eligible_excluding_anchor_by_format": eligible,
        "selected_fresh_sources_by_format": {k[1:]: v for k, v in QUOTAS.items()},
        "original_E484_MRXS_process_control": 1,
        "selected_distinct_accession_families": len(members),
        "fresh_sources_with_locally_documented_exact_native_extent": sum(
            not m["process_control"]
            and m["geometry_evidence"]["independent_exact_native_source_metadata"]
            is not None
            for m in members
        ),
        "original_stored_QC_and_tissue_values_reverified_for_selected_cases": len(qct),
        "original_retained_tile_rows_reverified_total": sum(
            v["original_retained_coordinate_rows"] for v in qct.values()
        ),
        "nonconstant_stored_QC_cases": sum(
            v["nonconstant_original_QC_overlap"] for v in qct.values()
        ),
        "nonconstant_stored_tissue_cases": sum(
            v["nonconstant_original_tissue_overlap"] for v in qct.values()
        ),
        "known_compressed_anchor_QC_and_tissue_TIFF_pair_bytes": sum(
            control[f"{r}_raw_head"]["content_length"] for r in ("qc", "tissue")
        ),
        "fresh_source_actual_TIFF_length_or_encoding_known": 0,
        "conditional_logical_mask_cells_if_E484_grid_and_archive_rounding_match": sum(
            cells
        ),
        "conditional_largest_mask_canvas_cells": max(cells),
        "conditional_decoded_uint8_gray_two_mask_bytes": 2 * sum(cells),
        "conditional_decoded_uint8_RGB_two_mask_bytes": 6 * sum(cells),
        "conditional_pixels_in_one_largest_256_row_stripe": max(widths) * STRIPE_ROWS,
        "conditional_two_RGB_uint8_and_three_bool_work_buffers_bytes_before_decoder": 9
        * max(widths)
        * STRIPE_ROWS,
        "network_requests": 0,
        "source_wsi_or_mask_pixel_reads": 0,
        "assay_targets_or_model_predictions_opened": 0,
        "cluster_manifest_created": False,
        "exact_owner_private_inventory_sha256": native.sha(plan),
    }
    native.write(args.out / "readiness.deidentified.json", result)
    print(native.encoded(result).decode(), end="")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qc", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
