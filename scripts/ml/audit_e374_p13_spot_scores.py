"""Bind exact P13 assembly and blinded review to the unchanged E348 scorer."""

import argparse
import hashlib
import os
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from scripts.ml import audit_e348_lyon_m2_spot_scores as scoring


LOCK = scoring.REPORT / "e374-p13-spot-scoring-lock.json"
LOCK_SHA = "43b2a0073be95d2c70a557185e8b8cbc59917b5d84ad3c3719edf5d342abb9fc"
RANGE_FIELDS = ("tile_id", "tile_xy", "file", "start", "end_inclusive", "bytes")
ASSEMBLY_STAGE = "exact_e373_assembly_frozen_before_independent_scoring_release"
OPAQUE_ALIAS = re.compile(r"F[0-9a-f]{16}")
check, read, write = scoring.check, scoring.read, scoring.write


def load_lock():
    lock = read(LOCK, LOCK_SHA)
    pins = lock["pins"]
    reference = scoring.load_lock()
    check(
        lock["experiment"] == "E374"
        and pins["e348_protocol"] == scoring.LOCK_SHA
        and scoring.file_digest(Path(scoring.__file__)) == pins["e348_worker"]
        and lock["model"] == reference["model"]
        and lock["primary_diameter_um"] == reference["primary_diameter_um"],
        "Original E348 scorer, checkpoint contract or primary disk changed",
    )
    return lock


def exact_plan(geometry, lock):
    pins = lock["pins"]
    plan = scoring.private_read(geometry, pins["e372_exact_geometry"])
    geometry_lock = read(
        scoring.REPORT / "e372-p13-full-context-plan-lock.json", pins["e372_protocol"]
    )
    structure = read(
        scoring.REPORT / "e367-p13-native-structure.json", pins["e367_structure"]
    )
    spacing = structure["native_structure"]["ome_spacing_um_xy"]
    check(
        structure["absolute_scanner_calibration_independently_verified"] is False
        and plan["source"]["author_ome_spacing_um_xy"]
        == geometry_lock["author_ome_spacing_um_xy"]
        == spacing
        and spacing[0] == spacing[1]
        and [spacing[0] * scale for scale in geometry_lock["multipliers"]]
        == lock["nominal_mpp"]
        and geometry_lock["secondary_diameter_native_px"]
        == lock["secondary_diameter_native_px"]
        and plan["pinned_predecessors_sha256"]["e367"] == pins["e367_structure"],
        "Fixed author OME geometry or the P13 display footprint changed",
    )
    _, _, _, display_eligible = scoring.validate_geometry(
        plan, lock, experiment="E372", geometry_lock_sha256=pins["e372_protocol"]
    )
    check(display_eligible, "Exact P13 display footprint failed prior support")
    return plan


def check_transport(plan, review, receipt, pins):
    asset = {
        "url": plan["source"]["native_url"],
        "compressed_bytes": plan["source"]["native_bytes"],
    }
    check(
        review["experiment"] == receipt["experiment"] == "E373"
        and review["stage"] == "exact_context_transfer_receipt_for_review"
        and receipt["stage"] == "exact_native_context_additional_bodies"
        and review["geometry_sha256"]
        == receipt["geometry_sha256"]
        == pins["e372_exact_geometry"]
        and receipt["review_sha256"] == pins["e373_exact_transport_review"]
        and receipt["asset"] == review["asset"] == asset
        and receipt["reused_bodies_fetched"] == 0
        and review["fixed_cached_body_bytes"] == plan["reusable_bytes"]
        and review["total_context_tile_bytes"] == plan["native_bytes"]
        and receipt["new_body_bytes"]
        == review["maximum_new_body_bytes"]
        == plan["additional_bytes"]
        and review["exact_new_ranges"] == plan["additional_ranges"]
        and review["cached_tiles_no_network"] == plan["verified_reusable_tiles"]
        and len(receipt["ranges"]) == plan["additional_range_count"],
        "Exact E373 transfer or previous-cache accounting differs",
    )
    for actual, expected in zip(
        receipt["ranges"], plan["additional_ranges"], strict=True
    ):
        start, end = expected["start"], expected["end_inclusive"]
        check(
            {key: actual[key] for key in RANGE_FIELDS} == expected
            and actual["status"] == 206
            and actual["content_range"]
            == f"bytes {start}-{end}/{asset['compressed_bytes']}"
            and scoring.HEX64.fullmatch(actual["body_sha256"]),
            "An E373 body differs from its fixed tile interval or HTTP receipt",
        )


def check_assembly(plan, manifest, blind, readback, hashes):
    check(
        manifest["experiment"] == "E372"
        and manifest["assembly_experiment"] == readback["experiment"] == "E373"
        and all(
            manifest[key] == hashes[key]
            for key in ("geometry_sha256", "review_sha256", "transport_receipt_sha256")
        )
        and all(readback[key] == value for key, value in hashes.items())
        and manifest["independent_stitch_matches_every_context_pixel"] is True
        and readback["independent_stitch_matches_every_context_pixel"] is True
        and readback["independent_png_decode_matches_every_context_pixel"] is True
        and readback["opaque_copies_byte_equal_to_analysis_pngs"] is True
        and set(manifest["contexts"]) == set(scoring.CONTEXT_IDS)
        and readback["checked_context_count"] == len(scoring.CONTEXT_IDS),
        "Exact E373 independent reconstruction and crop lineage changed",
    )
    expected_blind = Counter()
    expected_digests = {}
    pixels = 0
    for name in scoring.CONTEXT_IDS:
        left, top, right, bottom = bounds = plan["contexts"][name][
            "maximum_bounds_xyxy"
        ]
        dimensions = (right - left, bottom - top)
        row = manifest["contexts"][name]
        check(
            row["native_context_png"] == f"{name}.png"
            and scoring.HEX64.fullmatch(row["native_context_sha256"])
            and row["maximum_bounds_xyxy"] == bounds
            and row["rgb_dimensions_xy"] == list(dimensions)
            and row["native_tile_row_registration_verified"] is True,
            "P13 assembled RGB context differs from its approved bounding box",
        )
        expected_digests[name] = row["native_context_sha256"]
        expected_blind[(row["native_context_sha256"], dimensions)] += 1
        pixels += dimensions[0] * dimensions[1]
    review_fields = blind["fields"]
    check(
        set(blind) == {"fields"}
        and len(review_fields)
        == len({row["alias"] for row in review_fields})
        == len(scoring.CONTEXT_IDS)
        and all(
            set(row) == {"alias", "file", "png_sha256", "rgb_dimensions_xy"}
            and OPAQUE_ALIAS.fullmatch(row["alias"])
            and row["file"] == f"{row['alias']}.png"
            for row in review_fields
        )
        and Counter(
            (row["png_sha256"], tuple(row["rgb_dimensions_xy"]))
            for row in review_fields
        )
        == expected_blind
        and readback["native_context_sha256"] == expected_digests
        and readback["checked_rgb_pixels"] == pixels,
        "Blind view bytes, dimensions or independent coverage differ from the frozen contexts",
    )


def freeze(args, lock):
    """Freeze assembly metadata only, without hashing or opening original RGB or assets."""
    pins = lock["pins"]
    plan = exact_plan(args.geometry, lock)
    review = read(
        scoring.REPORT / "e373-p13-context-transfer-review.json",
        pins["e373_exact_transport_review"],
    )
    receipt = scoring.private_read(
        args.transport_receipt, args.transport_receipt_sha256
    )
    check_transport(plan, review, receipt, pins)
    manifest = scoring.private_read(args.crop_manifest, args.crop_manifest_sha256)
    blind = scoring.private_read(
        args.blind_view_manifest, args.blind_view_manifest_sha256
    )
    readback = scoring.private_read(args.rgb_readback, args.rgb_readback_sha256)
    hashes = {
        "geometry_sha256": pins["e372_exact_geometry"],
        "review_sha256": pins["e373_exact_transport_review"],
        "transport_receipt_sha256": args.transport_receipt_sha256,
        "crop_manifest_sha256": args.crop_manifest_sha256,
        "blind_view_manifest_sha256": args.blind_view_manifest_sha256,
    }
    check_assembly(plan, manifest, blind, readback, hashes)
    return {
        "experiment": "E374",
        "stage": ASSEMBLY_STAGE,
        "protocol_sha256": LOCK_SHA,
        "worker_sha256": scoring.file_digest(Path(__file__)),
        **hashes,
        "independent_rgb_readback_sha256": args.rgb_readback_sha256,
        "e348_numerical_method_sha256": pins["e348_worker"],
    }


def score(args, lock):
    pins = lock["pins"]
    assembly = scoring.private_read(args.run_lock, args.run_lock_sha256)
    check(
        assembly["experiment"] == "E374"
        and assembly["stage"] == ASSEMBLY_STAGE
        and assembly["protocol_sha256"] == LOCK_SHA
        and assembly["worker_sha256"] == scoring.file_digest(Path(__file__))
        and assembly["geometry_sha256"] == pins["e372_exact_geometry"]
        and assembly["review_sha256"] == pins["e373_exact_transport_review"]
        and assembly["crop_manifest_sha256"] == args.crop_manifest_sha256
        and assembly["e348_numerical_method_sha256"] == pins["e348_worker"],
        "Exact E374 pre-release assembly freeze changed",
    )
    release = scoring.private_read(args.quality_seal, args.quality_seal_sha256)
    check(
        release["e374_assembly_scope_sha256"] == args.run_lock_sha256
        and release["e373_blind_review_manifest_sha256"]
        == assembly["blind_view_manifest_sha256"],
        "The independent operator quality seal does not bind this exact opaque packet and assembly",
    )
    args.geometry_sha256 = pins["e372_exact_geometry"]
    args.threads = 4
    return scoring.score_frozen(
        args,
        lock,
        experiment="E374",
        geometry_experiment="E372",
        protocol_sha256=LOCK_SHA,
        geometry_lock_sha256=pins["e372_protocol"],
        exact_geometry_sha256=pins["e372_exact_geometry"],
        exact_crop_manifest_sha256=assembly["crop_manifest_sha256"],
    ) | {
        "e374_assembly_scope_sha256": args.run_lock_sha256,
        "e373_blind_review_manifest_sha256": assembly["blind_view_manifest_sha256"],
        "e373_independent_rgb_readback_sha256": assembly[
            "independent_rgb_readback_sha256"
        ],
        "e348_numerical_method_sha256": pins["e348_worker"],
        "nominal_base_anchor": "E367_author_OME_export_spacing",
    }


def synthetic_hash(name):
    return hashlib.sha256(name.encode()).hexdigest()


def synthetic_checks(geometry, lock):
    pins = lock["pins"]
    plan = exact_plan(geometry, lock)
    review = read(
        scoring.REPORT / "e373-p13-context-transfer-review.json",
        pins["e373_exact_transport_review"],
    )
    with TemporaryDirectory() as directory:
        root = Path(directory)

        def metadata(name, payload):
            path = root / (name + ".json")
            write(path, payload)
            return path, scoring.file_digest(path)

        coords = pins["e372_exact_geometry"]
        review_sha = pins["e373_exact_transport_review"]
        source = review["asset"]["compressed_bytes"]
        ranges = [
            row
            | {
                "status": 206,
                "body_sha256": synthetic_hash(row["file"]),
                "content_range": f"bytes {row['start']}-{row['end_inclusive']}/{source}",
            }
            for row in plan["additional_ranges"]
        ]
        transfer_payload = {
            "experiment": "E373",
            "stage": "exact_native_context_additional_bodies",
            "geometry_sha256": coords,
            "review_sha256": review_sha,
            "asset": review["asset"],
            "reused_bodies_fetched": 0,
            "new_body_bytes": plan["additional_bytes"],
            "ranges": ranges,
        }
        transport, transport_sha = metadata("transport", transfer_payload)
        fixtures = {}
        blind = []
        pixels = 0
        for i, name in enumerate(scoring.CONTEXT_IDS):
            left, top, right, bottom = bounds = plan["contexts"][name][
                "maximum_bounds_xyxy"
            ]
            dims = [right - left, bottom - top]
            alias = f"F{i:016x}"
            digest = synthetic_hash(name)
            fixtures[name] = {
                "native_context_png": name + ".png",
                "native_context_sha256": digest,
                "maximum_bounds_xyxy": bounds,
                "rgb_dimensions_xy": dims,
                "native_tile_row_registration_verified": True,
            }
            blind.append(
                {
                    "alias": alias,
                    "file": alias + ".png",
                    "png_sha256": digest,
                    "rgb_dimensions_xy": dims,
                }
            )
            pixels += dims[0] * dims[1]
        manifest, manifest_sha = metadata(
            "crops",
            {
                "experiment": "E372",
                "assembly_experiment": "E373",
                "geometry_sha256": coords,
                "review_sha256": review_sha,
                "transport_receipt_sha256": transport_sha,
                "independent_stitch_matches_every_context_pixel": True,
                "contexts": fixtures,
            },
        )
        blind_manifest, blind_sha = metadata("blind", {"fields": blind[::-1]})
        readback, readback_sha = metadata(
            "readback",
            {
                "experiment": "E373",
                "geometry_sha256": coords,
                "review_sha256": review_sha,
                "crop_manifest_sha256": manifest_sha,
                "blind_view_manifest_sha256": blind_sha,
                "transport_receipt_sha256": transport_sha,
                "checked_context_count": 3,
                "checked_rgb_pixels": pixels,
                "native_context_sha256": {
                    name: row["native_context_sha256"] for name, row in fixtures.items()
                },
                "independent_stitch_matches_every_context_pixel": True,
                "independent_png_decode_matches_every_context_pixel": True,
                "opaque_copies_byte_equal_to_analysis_pngs": True,
            },
        )
        frozen = freeze(
            SimpleNamespace(
                geometry=geometry,
                crop_manifest=manifest,
                crop_manifest_sha256=manifest_sha,
                transport_receipt=transport,
                transport_receipt_sha256=transport_sha,
                blind_view_manifest=blind_manifest,
                blind_view_manifest_sha256=blind_sha,
                rgb_readback=readback,
                rgb_readback_sha256=readback_sha,
            ),
            lock,
        )
        release = {
            "schema_version": 1,
            "experiment": "E374",
            "geometry_sha256": coords,
            "crop_manifest_sha256": manifest_sha,
            "independent_he_review_sha256": synthetic_hash("reviewer"),
            "independent_review_closed": True,
            "masked_roles": True,
            "masked_model_scores": True,
            "operator_release": True,
            "e373_blind_review_manifest_sha256": blind_sha,
            "contexts": {
                name: {
                    "he_quality_pass": name != "interface",
                    "native_registration_pass": True,
                }
                for name in scoring.CONTEXT_IDS
            },
        }
        run_lock, run_lock_sha = metadata("run-scope", frozen)
        release["e374_assembly_scope_sha256"] = run_lock_sha
        seal, seal_sha = metadata("synthetic-decline", release)
        args = SimpleNamespace(
            geometry=root / "missing",
            crop_manifest=root / "missing",
            crop_manifest_sha256=manifest_sha,
            quality_seal=seal,
            quality_seal_sha256=seal_sha,
            assets=root / "missing",
            run_lock=run_lock,
            run_lock_sha256=run_lock_sha,
        )
        result = score(args, lock)
        check(
            result["status"] == "abstained_before_rgb_or_model_access"
            and result["failed_gate_counts"]
            == {"he_quality_pass": 1, "native_registration_pass": 0},
            "A single H&E decline did not abstain for the whole P13 capture",
        )
        unbound, unbound_sha = metadata(
            "synthetic-unbound",
            release | {"e373_blind_review_manifest_sha256": "0" * 64},
        )
        args.quality_seal, args.quality_seal_sha256 = unbound, unbound_sha
        try:
            score(args, lock)
        except ValueError as exc:
            check(
                "does not bind" in str(exc),
                "Unexpected refusal of the unbound blind packet",
            )
        else:
            raise ValueError("An unbound H&E review passed")
    return {
        "experiment": "E374",
        "protocol_sha256": LOCK_SHA,
        "metadata_only": True,
        "real_exact_e372_geometry_qualified": True,
        "synthetic_assembly_verified": True,
        "synthetic_single_decline_abstains_before_all_scorer_data_or_model_access": True,
        "synthetic_unbound_blind_review_refused": True,
        "real_model_scores_created": False,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, paths, digests in (
        ("preflight", (), ()),
        (
            "freeze-assembly",
            (
                "crop-manifest",
                "transport-receipt",
                "blind-view-manifest",
                "rgb-readback",
            ),
            (
                "crop-manifest",
                "transport-receipt",
                "blind-view-manifest",
                "rgb-readback",
            ),
        ),
        (
            "score",
            ("crop-manifest", "run-lock", "quality-seal", "assets"),
            ("crop-manifest", "run-lock", "quality-seal"),
        ),
    ):
        stage = stages.add_parser(name)
        for key in ("geometry", "output", *paths):
            stage.add_argument(f"--{key}", type=Path, required=True)
        for key in digests:
            stage.add_argument(f"--{key}-sha256", required=True)
    args = parser.parse_args()
    lock = load_lock()
    if args.stage == "preflight":
        result = synthetic_checks(args.geometry, lock)
    else:
        worker = freeze if args.stage == "freeze-assembly" else score
        result = worker(args, lock)
    write(args.output, result)


if __name__ == "__main__":
    main()
