"""Replay the two frozen epithelial masks after independent P22 H&E release."""

import argparse
import os
from pathlib import Path

import numpy as np

from scripts.ml import audit_e348_lyon_m2_spot_scores as scoring
from scripts.ml import audit_e393_p22_scorer_preflight as protocol
from scripts.ml.audit_e341_lyon_m2_native_structure import hash_file, read, write


THREADS = 4
ASSEMBLY_SHA = "eea9f7d914af9be0f69963cbf2d7f902894de2a5cd4ae6922df895788aa13840"


def admitted_contexts(args, lock):
    root = args.assembly
    packet = root / "reviewer-packet"
    scoring.check(args.assembly_sha256 == ASSEMBLY_SHA, "Expected the frozen E394 packet")
    proof = scoring.private_read(
        root / "e394-packet-verification.json", args.assembly_sha256
    )
    anonymous_proof = scoring.private_read(
        packet / "packet-verification.json",
        proof["independent_reviewer_packet_receipt_sha256"],
    )
    geometry_sha = lock["pins"]["e388_plan"]
    fields_sha = proof["view_manifest_sha256"]
    fields = scoring.private_read(packet / "blind/fields.json", fields_sha)["fields"]
    review = scoring.private_read(args.quality_review, args.quality_review_sha256)
    scoring.check(
        proof["experiment"] == "E394"
        and proof["stage"] == anonymous_proof["stage"] == "role_blind_packet_ready"
        and proof["geometry_sha256"]
        == anonymous_proof["geometry_sha256"]
        == geometry_sha
        and proof["local_replays_exact"] is True
        and proof["native_rgb_replays"] == 2
        and proof["independent_stitch_matches_every_context_pixel"] is True
        and proof["roles_or_overlay_in_blinded_views"] is False
        and proof["aliases_byte_equal_to_verified_native_pngs"] is True
        and anonymous_proof["view_manifest_sha256"] == fields_sha
        and review["schema_version"] == 1
        and review["view_manifest_sha256"] == fields_sha
        and review["closed"] is True
        and review["masked_roles_and_model_scores"] is True
        and len(fields) == len(scoring.CONTEXT_IDS),
        "Exact assembly or independently closed H&E review changed",
    )
    blind = {row["alias"]: row for row in fields}
    opinions = review["fields"]
    scoring.check(
        blind.keys() == opinions.keys()
        and all(
            opinions[name]["png_sha256"] == row["png_sha256"]
            and type(opinions[name]["he_quality_pass"]) is bool
            for name, row in blind.items()
        ),
        "Each exact anonymous image requires a quality decision",
    )
    failures = sum(not row["he_quality_pass"] for row in opinions.values())
    if failures:
        return failures, None, None

    confirm_path = scoring.REPORT / "e387-p22-native-confirmation.json"
    confirmation = read(
        confirm_path, "0d7e97753ddef75ec1f36fab0bc99fc55f51230ca171f24fddbb3e116b9a54d1"
    )
    scoring.check(
        confirmation["native_axis_and_origin_verified"] is True,
        "Actual held-landmark confirmation did not pass",
    )
    mapping = scoring.private_read(
        packet / "blind-map.private.json", args.mapping_sha256
    )["aliases"]
    manifest_path = root / "rgb-first/crop-manifest.private.json"
    crop = scoring.private_read(manifest_path, args.crop_manifest_sha256)
    scoring.check(
        crop["geometry_sha256"] == geometry_sha
        and crop["transport_receipt_sha256"]
        == proof["combined_assembly_input_receipt_sha256"]
        == anonymous_proof["transport_receipt_sha256"]
        and set(crop["contexts"]) == set(mapping.values()) == set(scoring.CONTEXT_IDS)
        and set(mapping) == set(blind)
        and all(
            crop["contexts"][role]["png_sha256"] == blind[alias]["png_sha256"]
            and crop["contexts"][role]["rgb_dimensions_xy"]
            == blind[alias]["rgb_dimensions_xy"]
            for alias, role in mapping.items()
        ),
        "The original crop manifest and anonymous decisions differ",
    )
    crops = {
        "contexts": {
            role: row
            | {
                "native_context_png": row["file"],
                "native_context_sha256": row["png_sha256"],
            }
            for role, row in crop["contexts"].items()
        }
    }
    return 0, manifest_path, crops


def scored_outputs(args, lock, geometry, admitted, manifest_path):
    import onnxruntime as ort

    from scripts.ml import audit_e375_p13_focus_and_epithelial_channels as channels
    from scripts.ml import audit_e380_hoibo_m2_p13_spot_comparison as hoibo
    from scripts.ml import run_breast_epithelium_field_pilot as hoibo_assets

    centers, spots, hypotheses, display = scoring.validate_geometry(
        geometry,
        lock,
        experiment="E388",
        geometry_lock_sha256=lock["pins"]["e388_lock"],
    )
    scoring.check(
        ort.__version__ == "1.23.2"
        and hash_file(args.hoibo_model) == lock["hoibo"]["checkpoint_sha256"]
        and scoring.loaded_model_pin("beetle")["checkpoint_sha256"]
        == lock["beetle"]["checkpoint_sha256"]
        and display,
        "Unexpected frozen model or display disk",
    )
    beetle = channels.authentic_predictor(args.beetle_assets)
    native = {}
    for role, context in geometry["contexts"].items():
        maximum = np.asarray(context["maximum_bounds_xyxy"])
        native[role] = (
            maximum,
            scoring.local_rgb(
                manifest_path.parent, admitted["contexts"][role], maximum
            ),
        )
    by_scale = {}
    for scale in hypotheses:
        mpp = scale["mpp_nominal"]
        grids = {
            role: scoring.resampled_context(rgb, maximum, centers[role], mpp)
            for role, (maximum, rgb) in native.items()
        }
        disks = {
            "nominal_55um": lock["primary_diameter_um"] / 2,
            "author_native_px_disk": mpp * lock["secondary_diameter_native_px"] / 2,
        }
        scores, _, pixel_digest, error = channels.score_dose(
            beetle, grids, spots, mpp, disks, dose=0
        )
        by_scale[scale["id"]] = {
            "mpp_nominal": mpp,
            "channels": scores,
            "total_epithelium_sha256": pixel_digest,
            "maximum_channel_sum_error": error,
        }
    base = by_scale["base"]["channels"]["total_epithelium"]
    hoibo_reference = {"per_scale": {"base": base}}
    model = hoibo_assets._session(ort, args.hoibo_model, THREADS)
    hoibo_data = (
        geometry,
        manifest_path,
        admitted,
        centers,
        spots,
        hypotheses,
        lock,
        hoibo_reference,
    )
    return {
        "e393_protocol_sha256": protocol.LOCK_SHA,
        "beetle_forward_count": len(native) * len(hypotheses),
        "beetle_scales": by_scale,
        "hoibo": hoibo.evaluate(hoibo_data, model),
        "status": "scored_fixed_nominal_spots",
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assembly", "quality-review", "beetle-assets", "hoibo-model", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    for key in ("assembly", "quality-review", "mapping", "crop-manifest"):
        parser.add_argument(f"--{key}-sha256", required=True)
    args = parser.parse_args()
    lock = read(scoring.REPORT / protocol.LOCK_NAME, protocol.LOCK_SHA)
    for key, path in protocol.FILES.items():
        scoring.check(
            hash_file(path) == lock["pins"][key], f"Pinned source drift: {key}"
        )
    n_failed, manifest, contexts = admitted_contexts(args, lock)
    base = {
        "experiment": "E396",
        "worker_sha256": hash_file(Path(__file__)),
        "e388_geometry_sha256": lock["pins"]["e388_plan"],
        "e394_assembly_sha256": args.assembly_sha256,
        "e395_independent_review_sha256": args.quality_review_sha256,
        "failed_contexts": n_failed,
    }
    if n_failed:
        write(args.output, base | {"status": "abstained_before_rgb_or_model_access"})
        return
    geometry = read(protocol.FILES["e388_plan"], lock["pins"]["e388_plan"])
    write(args.output, base | scored_outputs(args, lock, geometry, contexts, manifest))


if __name__ == "__main__":
    main()
