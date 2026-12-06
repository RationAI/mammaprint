"""Plan an exact E499 native read and gate blind packets on tissue and registration."""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import secrets
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

import numpy as np
from PIL import Image

from scripts.ml import acquire_e420_project_native_he as transport
from scripts.ml import restore_e448_negative_beetle_context as prior
from scripts.ml.nominate_e499_pair1_fields import CONTEXT, CORE, WITNESS, field


NOMINATIONS_SHA = "9192c1bef58baa0eb78ad842c39548decf21401d9710919436b143b041736b5a"
TISSUE_SHA = "c2df87e8a8ac1151784c632347feaa1b0df0e7ce5e609bf1c33b870b22176bb4"
TISSUE_BYTES = 64_195
TISSUE_PROTOCOL_SHA = "77e07d3f7fe86ede77cff824e3c0e7155f39cf70246b763f3d28627417ed6184"
MASK_RECEIPT_SHA = "54f4e1096258545a55c650825ac47bab99b01968c99bb4cca34c972203081688"
VECTORS_RECEIPT_SHA = "88dae173c745455c1fb20c95cfd3806901a13630ae87757df1e797fa6f6f8408"
TISSUE_PROTOCOL = (
    Path(__file__).resolve().parents[2]
    / "outputs/mask-error-driven-loop-20261205/e499-pair1-native-tissue-support-protocol.json"
)
MAX_RESPONSES = 8
MAX_BODY = 10_330_880
MAX_RGB = 9_806_592
FACTOR = 2
MIN_TEXTURE = 5
require = transport.require


def write_json(path, data):
    transport.write_private(path, transport.encoded(data))


def read_proof(path, sha, cap=32_768):
    return json.loads(transport.read_private(path, sha, limit=cap))


def plan(nominations):
    require(
        nominations["experiment"] == "E499" and nominations["provisional_pair"] == 1,
        "wrong_provisional_pair",
    )
    fields = []
    for slot, member in enumerate(nominations["slots"], 1):
        require(
            member["slot"] == slot
            and member["nomination_status"] == "frozen_pending_support"
            and [f["rank_endpoint"] for f in member["fields"]] == ["low", "high"],
            "incomplete_frozen_pair",
        )
        bounds = [
            np.asarray(f["native_context"]["xyxy_in_level_coordinates"])
            for f in member["fields"]
        ]
        require(
            (np.abs(bounds[0][:2] - bounds[1][:2]) >= 2 * CONTEXT).any(),
            "frozen_contexts_overlap",
        )
        for selected in member["fields"]:
            core = selected["original_L1_tile_xyxy"]
            l0 = selected["native_context"]
            check = field(
                selected["rank_endpoint"],
                selected["ordinal_rank_zero_based"],
                core[:2],
                l0["xyxy_in_level_coordinates"][2:],
            )
            require(check == selected, "frozen_crop_geometry_changed")
            fields.append(
                {
                    "slot": slot,
                    "rank_endpoint": selected["rank_endpoint"],
                    "source_locator": member["source_locator"],
                    "source_metadata_sha256": member["native_source_metadata_sha256"],
                    "original_L1_tile_xyxy": core,
                    "regions": [l0, selected["L1_centered_registration_witness"]],
                }
            )
    regions = [r for f in fields for r in f["regions"]]
    require(
        len(fields) == 4
        and len(regions)
        == nominations["separately_reviewed_maximum_responses"]
        == MAX_RESPONSES
        and sum(r["maximum_body_bytes"] for r in regions)
        == nominations["separately_reviewed_maximum_body_bytes"]
        == MAX_BODY
        and sum(3 * w * h for w, h in (r["expected_png_xy"] for r in regions))
        == MAX_RGB,
        "frozen_response_budget_changed",
    )
    return {
        "experiment": "E499",
        "nominations_sha256": NOMINATIONS_SHA,
        "origin": "https://" + transport.HOST + transport.PREFIX,
        "fields": fields,
        "response_cap": MAX_RESPONSES,
        "compressed_png_cap_bytes": MAX_BODY,
        "decoded_rgb_cap_bytes": MAX_RGB,
        "registration": {
            "factor": FACTOR,
            "native_phase_radius": prior.RADIUS,
            "witness_stride": prior.STRIDE,
            "min_texture_sd_8bit": MIN_TEXTURE,
            "min_ncc": prior.MIN_L2_NCC,
            "min_unique_gap": prior.MIN_UNIQUE_GAP,
            "winning_orientation": "identity",
            "winning_native_phase_xy": [0, 0],
        },
    }


def gate_tissue(proof, scope):
    protocol = TISSUE_PROTOCOL.read_bytes()
    require(
        transport.digest(protocol) == TISSUE_PROTOCOL_SHA
        and json.loads(protocol)["frozen_inputs"]["nominations_sha256"]
        == scope["nominations_sha256"]
        == NOMINATIONS_SHA
        and proof["experiment"] == "E499"
        and proof["provisional_pair"] == 1
        and proof["protocol_sha256"] == TISSUE_PROTOCOL_SHA
        and proof["mask_receipt_sha256"] == MASK_RECEIPT_SHA
        and proof["vector_receipt_sha256"] == VECTORS_RECEIPT_SHA,
        "tissue_proof_scope_changed",
    )
    require(
        [s["slot"] for s in proof["slots"]] == [1, 2]
        and [(f["slot"], f["rank_endpoint"]) for f in scope["fields"]]
        == [(1, "low"), (1, "high"), (2, "low"), (2, "high")],
        "tissue_proof_coverage_incomplete",
    )
    context_shares = []
    for slot in proof["slots"]:
        archived = slot["archived_center_replay"]
        shifted = slot["fixed_score_shifts"]
        offsets = {tuple(row["offset_xy_native"]): row for row in shifted}
        nominal = offsets[0, 0]
        require(
            slot["status"] == "passed"
            and slot["nominal_mask_registration_supported"] is True
            and [r["field_ordinal"] for r in slot["fields"]] == [1, 2]
            and archived["pass"] is True
            and archived["windows"] == 3000
            and archived["arrow_numpy_all_projected_windows_exact"] is True
            and archived["projected_shape_xy"] == [28, 28]
            and archived["whole_window_pixel_matches"] == 3000
            and archived["decoder_exact_cached_scores"]
            == {"encoded": 3000, "library": 3000}
            and archived["max_cached_score_abs_difference"]
            == {"encoded": 0.0, "library": 0.0}
            and len(shifted) == 9
            and set(offsets) == set(product((-1, 0, 1), repeat=2))
            and nominal["complete_archived_centers"]
            == nominal["exact_complete_archived_centers"]
            == 3000
            and nominal["complete_mixed_archived_centers"] > 0
            and nominal["nonexact_complete_mixed_centers"] == 0
            and all(
                row["nonexact_complete_mixed_centers"] > 0
                for xy, row in offsets.items()
                if xy != (0, 0)
            ),
            "archived_centers_do_not_prove_unique_nominal_tissue_placement",
        )
        shares = []
        for row in slot["fields"]:
            require(
                row["native_h_and_e_registration_verified"] is False
                and row["eligible_to_view"] is None
                and 0 <= row["archived_center_tissue_share"] <= 1,
                "tissue_only_receipt_claims_h_and_e_or_invalid_center",
            )
            for label in ("L1_224", "L1_448"):
                for calibration in ("author_nominal", "tiff_rational_nominal"):
                    result = row[label][calibration]
                    require(
                        result["complete"] is True
                        and result["supported_um2"] == result["footprint_um2"] > 0
                        and math.isfinite(result["footprint_um2"])
                        and 0 <= result["tissue_share_of_full_footprint"] <= 1,
                        "frozen_field_not_supported_abstain_without_replacement",
                    )
            shares.append(
                row["L1_448"]["author_nominal"]["tissue_share_of_full_footprint"]
            )
        context_shares.append(shares)
    return {
        "restriction": "descriptive_only_context_tissue_fractions_differ",
        "nominal_context_tissue_share_range": [
            min(map(min, context_shares)),
            max(map(max, context_shares)),
        ],
        "nominal_within_slide_context_tissue_share_gaps": [
            abs(a - b) for a, b in context_shares
        ],
    }


def fetch(region, locator, connect=http.client.HTTPSConnection):
    level = region["level"]
    x, y = region["xyxy_in_level_coordinates"][:2]
    width, height = region["expected_png_xy"]
    cap = region["maximum_body_bytes"]
    if level == 0:
        return transport.fetch(
            {"start_xy": [x, y], "size_xy": [width, height], "body_cap_bytes": cap},
            locator,
            connect=connect,
        )
    require(level == 1, "unexpected_witness_pyramid_level")
    path = (
        f"{transport.PREFIX}/slides/region/level/1/start/{x}/{y}/size/{width}/{height}"
    )
    query = urlencode({"slide_id": locator, "image_format": "png"})
    connection = connect(transport.HOST, 443, timeout=24)
    try:
        connection.request(
            "GET",
            f"{path}?{query}",
            headers={
                "Accept": "image/png",
                "Accept-Encoding": "identity",
                "Connection": "close",
            },
        )
        response = connection.getresponse()
        size = transport.gate_headers(response, cap)
        data = response.read(size)
        require(len(data) == size, "truncated_l1_witness")
        return data
    except (OSError, http.client.HTTPException):
        raise transport.GateError("exact_l1_witness_response_failed") from None
    finally:
        connection.close()


def register(rgb, native_box, witness, l1_box):
    require(
        rgb.dtype == witness.dtype == np.uint8
        and rgb.shape == (896, 896, 3)
        and witness.shape == (120, 120, 3),
        "registration_raster_shape_changed",
    )
    origin = FACTOR * np.asarray(l1_box[:2]) - np.asarray(native_box[:2])
    require(
        (origin == (2 * CONTEXT - FACTOR * WITNESS) // 2).all(),
        "witness_l1_to_native_center_changed",
    )
    sub = np.arange(0, WITNESS, prior.STRIDE)
    orientations = []
    gray_ref = witness.mean(axis=2)
    for reflected in (False, True):
        view = np.fliplr(gray_ref) if reflected else gray_ref
        for turn in range(4):
            orientations.append(np.rot90(view, turn)[np.ix_(sub, sub)].ravel())
    refs = np.vstack(orientations)
    valid = refs.std(axis=1) >= MIN_TEXTURE
    require(valid.all(), "insufficient_witness_texture")
    refs -= refs.mean(axis=1, keepdims=True)
    refs /= np.linalg.norm(refs, axis=1, keepdims=True)
    gray = rgb.sum(axis=2, dtype=np.uint16)
    integral = (
        np.pad(gray, ((1, 0), (1, 0))).cumsum(axis=0, dtype=np.int64).cumsum(axis=1)
    )
    scores = []
    for dy in range(-prior.RADIUS, prior.RADIUS + 1):
        ys = origin[1] + FACTOR * sub + dy
        cols = integral[ys + FACTOR] - integral[ys]
        for dx in range(-prior.RADIUS, prior.RADIUS + 1):
            xs = origin[0] + FACTOR * sub + dx
            pixels = (cols[:, xs + FACTOR] - cols[:, xs]).ravel().astype(np.float64) / (
                3 * FACTOR**2
            )
            if pixels.std() < MIN_TEXTURE:
                continue
            pixels -= pixels.mean()
            correlations = refs @ (pixels / np.linalg.norm(pixels))
            scores.extend(
                (float(correlation), orientation, dx, dy)
                for orientation, correlation in enumerate(correlations)
            )
    best = sorted(scores, reverse=True)[:2]
    require(
        len(best) == 2
        and best[0][1:] == (0, 0, 0)
        and best[0][0] >= prior.MIN_L2_NCC
        and best[0][0] - best[1][0] >= prior.MIN_UNIQUE_GAP,
        "weak_ambiguous_reflected_or_displaced_native_registration",
    )
    return {
        "ncc": best[0][0],
        "unique_gap": best[0][0] - best[1][0],
        "orientation": "identity",
        "native_phase_xy": [0, 0],
        "witness_samples": len(sub) ** 2,
    }


def png(array):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()


def packets(stage, rgbs, scope, rng):
    require(len(rgbs) == 4, "partial_packets_prohibited")
    margin = (CONTEXT * FACTOR - CORE * FACTOR) // 2
    rendered = [(png(rgb[margin:-margin, margin:-margin]), png(rgb)) for rgb in rgbs]
    orders = [rng.sample(range(4), 4)]
    other = rng.sample(range(4), 4)
    while other == orders[0]:
        other = rng.sample(range(4), 4)
    orders.append(other)
    custody = []
    aliases = set()
    readers = stage / "readers"
    readers.mkdir(mode=0o700)
    for packet, order in enumerate(orders, 1):
        folder = readers / f"reader-{packet}"
        folder.mkdir(mode=0o700)
        geometry = []
        for i in order:
            alias = "field-" + secrets.token_hex(8)
            require(alias not in aliases, "review_alias_collision")
            aliases.add(alias)
            core_png, context_png = rendered[i]
            core_name, context_name = alias + "-core.png", alias + "-context.png"
            transport.write_private(folder / core_name, core_png)
            transport.write_private(folder / context_name, context_png)
            geometry.append(
                {
                    "alias": alias,
                    "core": core_name,
                    "context": context_name,
                    "core_pixels_xy": [448, 448],
                    "context_pixels_xy": [896, 896],
                }
            )
            custody.append(
                {
                    "reader": packet,
                    "alias": alias,
                    "slot": scope["fields"][i]["slot"],
                    "rank_endpoint": scope["fields"][i]["rank_endpoint"],
                    "core_sha256": transport.digest(core_png),
                    "context_sha256": transport.digest(context_png),
                }
            )
        write_json(folder / "review-order.json", geometry)
        transport.write_private(
            folder / "review.md",
            b"Assess the central core using its wider context. Record gradability, focus or artifact burden, epithelial cohesion, gland formation, stromal appearance, and uncertainty. Describe only what is visible.\n",
        )
    write_json(stage / "reader-routing.private.json", custody)


def execute(scope, tissue, tissue_sha, scope_sha, output, *, requester=fetch):
    tissue_limitation = gate_tissue(tissue, scope)
    transport.private_directory(output.parent)
    require(not output.exists() and not output.is_symlink(), "output_already_exists")
    with TemporaryDirectory(prefix=".e499-native-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        bodies = stage / "sources.private"
        bodies.mkdir(mode=0o700)
        views, proof = [], []
        used = responses = rgb_bytes = 0
        for i, subject in enumerate(scope["fields"], 1):
            arrays, digests = [], []
            for region in subject["regions"]:
                require(
                    responses < MAX_RESPONSES
                    and used + region["maximum_body_bytes"] <= MAX_BODY,
                    "response_budget_exhausted",
                )
                responses += 1
                data = requester(region, subject["source_locator"])
                require(
                    0 < len(data) <= region["maximum_body_bytes"],
                    "response_size_exceeded",
                )
                used += len(data)
                rgb = transport.decode_png(data, region["expected_png_xy"])
                rgb_bytes += rgb.nbytes
                require(rgb_bytes <= MAX_RGB, "decoded_rgb_budget_exhausted")
                arrays.append(rgb)
                digests.append(transport.digest(data))
                transport.write_private(
                    bodies / f"field-{i}-level-{region['level']}.png", data
                )
            l0, l1 = (
                region["xyxy_in_level_coordinates"] for region in subject["regions"]
            )
            result = register(arrays[0], l0, arrays[1], l1)
            proof.append({"field": i, "png_sha256": digests, "registration": result})
            views.append(arrays[0])
        require(
            responses == MAX_RESPONSES and rgb_bytes == MAX_RGB and len(proof) == 4,
            "incomplete_registration",
        )
        packets(stage, views, scope, secrets.SystemRandom())
        write_json(
            stage / "registration.private.json",
            {
                "scope_sha256": scope_sha,
                "tissue_proof_sha256": tissue_sha,
                "fields": proof,
            },
        )
        receipt = {
            "experiment": "E499",
            "registered_fields": len(proof),
            "responses": responses,
            "compressed_body_bytes": used,
            "decoded_rgb_bytes": rgb_bytes,
            "neutral_reader_packets": 2,
            "nominations_sha256": NOMINATIONS_SHA,
            "scope_sha256": scope_sha,
            "tissue_proof_sha256": tissue_sha,
            "tissue_limitation": tissue_limitation,
        }
        write_json(stage / "receipt.json", receipt)
        require(
            not output.exists() and not output.is_symlink(),
            "output_appeared_during_staging",
        )
        stage.rename(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    verbs = parser.add_subparsers(dest="verb", required=True)
    local = verbs.add_parser("plan")
    actual = verbs.add_parser("execute")
    for verb in (local, actual):
        verb.add_argument("--nominations", required=True, type=Path)
    local.add_argument("--scope-output", required=True, type=Path)
    actual.add_argument("--scope", required=True, type=Path)
    actual.add_argument("--scope-sha256", required=True)
    actual.add_argument("--tissue-proof", required=True, type=Path)
    actual.add_argument("--tissue-proof-sha256", required=True)
    actual.add_argument("--descriptive-only", required=True, action="store_true")
    actual.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        scope = plan(read_proof(args.nominations, NOMINATIONS_SHA))
        if args.verb == "plan":
            transport.private_directory(args.scope_output.parent)
            write_json(args.scope_output, scope)
            report = {
                "experiment": "E499",
                "scope_sha256": transport.digest(transport.encoded(scope)),
                "frozen_fields": len(scope["fields"]),
                "responses_attempted": 0,
                "maximum_responses": MAX_RESPONSES,
                "maximum_body_bytes": MAX_BODY,
                "tissue_gate_pending": True,
            }
        else:
            require(
                read_proof(args.scope, args.scope_sha256) == scope,
                "execution_scope_differs_from_frozen_plan",
            )
            require(
                args.tissue_proof_sha256 == TISSUE_SHA,
                "expected_the_exact_tissue_receipt",
            )
            raw = transport.read_private(
                args.tissue_proof, TISSUE_SHA, limit=TISSUE_BYTES
            )
            require(len(raw) == TISSUE_BYTES, "tissue_receipt_length_changed")
            report = execute(
                scope,
                json.loads(raw),
                args.tissue_proof_sha256,
                args.scope_sha256,
                args.output,
            )
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        parser.exit(
            2,
            "E499 native stage stopped at a scope, support, response, registration, or custody gate.\n",
        )
    print(transport.encoded(report).decode(), end="")


if __name__ == "__main__":
    main()
