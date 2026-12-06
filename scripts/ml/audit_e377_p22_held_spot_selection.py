"""Freeze and verify the next distinct BCARC conventional Visium capture."""

import argparse
import csv
import gzip
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.ml import audit_e363_swarbrick_visium_replication as baseline
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


LOCK_SHA = "19973dbb53bc9e899d9c5952d3a7debd888ce455e73dae45e0a39d5641d94ce2"
RESULT_DIR = Path("outputs/mask-error-driven-loop-20261205")
E363 = "e363-swarbrick-visium-replication"
POSITIONS = "spatial_tissue_positions.csv.gz"
SCALES = "spatial_scalefactors_json.json.gz"


def reconcile_metadata(args, lock):
    pins = lock["pinned_predecessors"]
    require(
        hash_file(Path(baseline.__file__)) == pins["e363_worker"],
        "Inherited worker changed",
    )
    prior = read(RESULT_DIR / f"{E363}.json", pins["e363_result"])
    protocol = read(RESULT_DIR / f"{E363}-lock.json", pins["e363_protocol"])
    _, replay = baseline.analyze(args, protocol)
    for key in (
        "metadata_eligible_ranked_sections",
        "raw_not_in_tissue_filtered",
        "conventional_sections",
        "distinct_donors",
    ):
        require(replay[key] == prior[key], "Original cached E363 atlas ranking changed")
    prior_donor = prior["selected"]["donor"]
    require(
        prior_donor == lock["prior_conventional_donor"], "Original scored donor changed"
    )
    inherited_rank = replay["metadata_eligible_ranked_sections"]
    summary = replay["raw_not_in_tissue_filtered"]
    held_rank = [key for key in inherited_rank if summary[key]["donor"] != prior_donor]
    chosen = held_rank[0]
    donor = summary[chosen]["donor"]
    require(
        chosen == lock["eligible_frozen_section"]
        and donor == lock["eligible_frozen_donor"]
        and donor not in baseline.SEEN_HD,
        "Highest-ranked remaining section differs from the frozen distinct donor",
    )
    files = baseline.source_index(args.geo_filelist)[chosen]
    for key, published in lock["exact_body_reads"].items():
        official = files[key]
        require(
            official == published | {"gsm": lock["frozen_geo_sample"]},
            "The exact selected GEO sidecar changed",
        )
    bia = json.loads(args.bia_index.read_bytes())["items"]
    images = [
        item
        for item in bia
        if item["Name"] == f"{chosen}.ome.tif" and item["Type"] == "aligned H&E image"
    ]
    require(len(images) == 1, "Expected one aligned H&E asset")
    image = images[0]
    require(
        image["Donor"] == image["Tissue"] == donor
        and image["Assay"] == "Visium"
        and image["path"] == f"images/he/aligned_images/visium/{chosen}.ome.tif"
        and image["Size"] == lock["exact_head_only"]["native_aligned_tiff"]["bytes"]
        and lock["exact_head_only"]["native_aligned_tiff"]["url"].endswith(
            f"/Files/{image['path']}"
        ),
        "Image, section and published donor disagree",
    )
    require(
        files["spatial_tissue_hires_image.png.gz"]
        == lock["exact_head_only"]["author_hires_preview"]
        | {"gsm": lock["frozen_geo_sample"]},
        "Preview does not belong to the frozen GEO sample",
    )
    all_labels = baseline.archive_members(
        args.zip_tail.read_bytes(),
        args.annotation_range.read_bytes(),
        protocol["source"],
    )
    required = min(summary[chosen]["invasive"], summary[chosen]["fibrous"])
    eligible_minima = sorted(
        min(summary[k]["invasive"], summary[k]["fibrous"]) for k in inherited_rank
    )
    audit = {
        "original_atlas_conventional_sections": len(summary),
        "original_atlas_conventional_donors": replay["distinct_donors"],
        "original_metadata_eligible_sections": len(inherited_rank),
        "metadata_eligible_sections_after_prior_donor_exclusion": len(held_rank),
        "metadata_eligible_distinct_donors_after_prior_donor_exclusion": len(
            {summary[k]["donor"] for k in held_rank}
        ),
        "prior_donor": prior_donor,
        "chosen_donor": donor,
        "chosen_section": chosen,
        "chosen_absolute_rank_before_prior_donor_exclusion": inherited_rank.index(
            chosen
        )
        + 1,
        "chosen_geo_sample": lock["frozen_geo_sample"],
        "n_metadata_eligible_with_min_arm_count_at_least_chosen": sum(
            n >= required for n in eligible_minima
        ),
        "weaker_arm_label_only_count_distribution_min_q1_median_q3_max": np.quantile(
            eligible_minima, [0, 0.25, 0.5, 0.75, 1]
        ).tolist(),
        "selected_label_only_counts": summary[chosen],
        "selected_author_aligned_tiff_index_url": baseline.IMAGE_PREFIX + image["path"],
        "selected_published_alignment_sidecar": files["alignment.json.gz"],
        "spatial_positions_used_in_ranking": False,
        "model_scores_used_in_ranking": False,
        "representative_atlas_sample": False,
    }
    return audit, all_labels[chosen]


def transport_checks(path, lock):
    def check_headers(header_path, asset):
        text = header_path.read_text(encoding="iso-8859-1")
        lines = text.strip().splitlines()
        require(
            lines
            and lines[0].split()[1] == "200"
            and sum(s.startswith("HTTP/") for s in lines) == 1,
            "A publisher request did not return one exact HTTP 200 response",
        )
        headers = {}
        for line in lines[1:]:
            name, marker, value = line.partition(":")
            if marker:
                headers[name.lower()] = value.strip()
        require(
            headers.get("content-length") == str(asset["bytes"])
            and headers.get("content-encoding", "identity") == "identity"
            and "content-range" not in headers,
            "Publisher length or content-encoding changed",
        )
        return {
            "status": 200,
            "content_length": asset["bytes"],
            "accept_ranges": headers.get("accept-ranges"),
            "etag": headers.get("etag"),
            "last_modified": headers.get("last-modified"),
        }

    sidecar_receipts = {}
    paths = {}
    for key, asset in lock["exact_body_reads"].items():
        filename = asset["url"].rsplit("/", 1)[-1]
        body = path / filename
        receipt = check_headers(path / f"{filename}.headers", asset)
        require(
            body.stat().st_size == asset["bytes"],
            "Exact compressed metadata body size changed",
        )
        sidecar_receipts[key] = asset | receipt | {"sha256": hash_file(body)}
        paths[key] = body
    head_receipts = {}
    unavailable_heads = []
    for key, name in (
        ("native_aligned_tiff", "native.head"),
        ("author_hires_preview", "preview.head"),
    ):
        asset = lock["exact_head_only"][key]
        header_path = path / name
        if not header_path.is_file() or header_path.stat().st_size == 0:
            unavailable_heads.append(
                {
                    "asset": key,
                    "status": "no_publisher_HEAD_response",
                    "url": asset["url"],
                }
            )
            continue
        head_receipts[key] = asset | check_headers(header_path, asset)
    require(
        sum(v["bytes"] for v in sidecar_receipts.values()) == 70714,
        "Metadata transfer exceeds locked scope",
    )
    return paths, {
        "exact_geo_metadata_bodies": sidecar_receipts,
        "zero_body_heads": head_receipts,
        "unavailable_heads": unavailable_heads,
        "accepted_geo_metadata_body_bytes": 70714,
        "image_body_bytes": 0,
    }


def check_geometry(path, labels, geometry):
    """Independently verify Euclidean-pitch support for the chosen exact roles."""
    with gzip.open(path, "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    roles = {row[""]: baseline.spot_role(row) for row in labels}
    arm_points = {
        channel: np.asarray(
            [
                (int(row["array_row"]), int(row["array_col"]))
                for row in rows
                if roles.get(row["barcode"]) == channel and row["in_tissue"] == "1"
            ]
        )
        for channel in ("invasive", "fibrous")
    }

    def mapped(points):
        return np.asarray(points, dtype=float) * np.asarray([np.sqrt(3) / 2, 0.5])

    rgb_roles = ["invasive", "fibrous"]
    pair = mapped(geometry["chosen_interface_array_row_col"])
    controls = mapped(geometry["chosen_controls_array_row_col"])
    midpoint = pair.mean(axis=0)
    local = [
        int(
            np.count_nonzero(
                np.linalg.norm(mapped(arm_points[r]) - midpoint, axis=1) <= 2 + 1e-10
            )
        )
        for r in rgb_roles
    ]
    by_control = [
        [
            int(
                np.count_nonzero(
                    np.linalg.norm(mapped(arm_points[r]) - ctr, axis=1) <= 2 + 1e-10
                )
            )
            for r in rgb_roles
        ]
        for ctr in controls
    ]
    mid = np.linalg.norm(controls - midpoint, axis=1)
    control_distance = float(np.linalg.norm(controls[0] - controls[1]))
    require(
        abs(float(np.linalg.norm(pair[0] - pair[1])) - 1) <= 1e-10,
        "Independent lattice adjacency failed",
    )
    require(
        local == geometry["interface_local_named_support_by_role"] and min(local) >= 3,
        "Independent midpoint support changed",
    )
    require(
        [by_control[0][0], by_control[1][1]]
        == geometry["separated_local_named_support_by_role"]
        and by_control[0][1] == by_control[1][0] == 0
        and min(mid) >= 4 - 1e-10
        and control_distance >= 4 - 1e-10,
        "Independent separated-role geometry failed",
    )
    return {
        "independent_euclidean_pitch_gate_reproduced": True,
        "controls_local_invasive_and_fibrous_counts_in_role_order": by_control,
        "separated_controls_to_midpoint_pitches": mid.tolist(),
        "separated_controls_pitch_distance": control_distance,
        "all_original_spot_barcode_labels_remain_author_categories": True,
    }


def annotation_audit(labels):
    classified = [(baseline.spot_role(row), row) for row in labels]
    return {
        "raw_epithelial_counts": dict(Counter(row["epithelial"] for row in labels)),
        "raw_stromal_counts": dict(Counter(row["stroma"] for row in labels)),
        "raw_collapsed_counts": dict(Counter(row["single_layer"] for row in labels)),
        "retained_invasive_stromal_co_annotations_preserved": dict(
            Counter(row["stroma"] for label, row in classified if label == "invasive")
        ),
        "retained_fibrous_epithelial_annotations": dict(
            Counter(
                row["epithelial"] for label, row in classified if label == "fibrous"
            )
        ),
        "unassigned_to_either_strict_role": sum(
            label is None for label, _ in classified
        ),
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for option in (
        "lock",
        "annotation-range",
        "range-headers",
        "zip-tail",
        "sample-sheet",
        "geo-filelist",
        "bia-index",
        "transport-dir",
        "output",
    ):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    lock = read(args.lock, LOCK_SHA)
    audit, labels = reconcile_metadata(args, lock)
    paths, receipts = transport_checks(args.transport_dir, lock)
    with gzip.open(paths[SCALES], "rt") as stream:
        scale = json.load(stream)
    chosen = None
    independent = None
    try:
        chosen = baseline.spot_geometry(paths[POSITIONS], labels)
    except ValueError as exc:
        if str(exc) != "No fully qualified named pair and separated controls":
            raise
        status = "abstained_no_qualified_spatial_roles"
    else:
        independent = check_geometry(paths[POSITIONS], labels, chosen)
        status = "qualified_exact_held_roles_native_registration_pending"
    write(
        args.output,
        {
            "experiment": "E377",
            "protocol_sha256": LOCK_SHA,
            "worker_sha256": hash_file(Path(__file__)),
            "status": status,
            "selection_audit": audit,
            "author_label_audit": annotation_audit(labels),
            "transport": receipts,
            "coordinate_only_eligibility": chosen,
            "independent_coordinate_geometry": independent,
            "official_geo_scales": scale,
            "image_payload_bytes_read": 0,
            "model_scores_read": 0,
            "same_experiment_donor_distinction_verified": True,
            "assay_overlap_or_pretraining_independence_verified": False,
            "physical_native_tiff_scale_or_registration_verified": False,
        },
    )


if __name__ == "__main__":
    main()
