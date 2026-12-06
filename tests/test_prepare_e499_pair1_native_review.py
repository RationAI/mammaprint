import json
from itertools import product

import numpy as np
import pytest
from PIL import Image

from scripts.ml import prepare_e499_pair1_native_review as review


def rasters():
    source = np.random.default_rng(128).integers(0, 256, (896, 896, 3), dtype=np.uint8)

    def l1(dx, dy):
        patch = source[328 + dy : 568 + dy, 328 + dx : 568 + dx]
        return patch.reshape(120, 2, 120, 2, 3).mean(axis=(1, 3)).astype(np.uint8)

    return source, l1


def test_registration_rejects_transform_phase_and_flat_witness():
    source, recorded = rasters()
    box = [0, 0, 896, 896]
    wbox = [164, 164, 284, 284]
    result = review.register(source, box, recorded(0, 0), wbox)
    assert result["ncc"] > 0.999
    assert result["native_phase_xy"] == [0, 0]
    for wrong in (
        recorded(1, 0),
        recorded(0, -1),
        recorded(0, 0)[:, ::-1],
        recorded(0, 0).transpose(1, 0, 2),
    ):
        with pytest.raises(review.transport.GateError, match="weak_ambiguous"):
            review.register(source, box, wrong, wbox)
    with pytest.raises(
        review.transport.GateError, match="insufficient_witness_texture"
    ):
        review.register(source, box, np.zeros((120, 120, 3), dtype=np.uint8), wbox)


def fixture_scope():
    return review.plan(
        {
            "experiment": "E499",
            "provisional_pair": 1,
            "separately_reviewed_maximum_responses": review.MAX_RESPONSES,
            "separately_reviewed_maximum_body_bytes": review.MAX_BODY,
            "slots": [
                {
                    "slot": slot,
                    "source_locator": f"fixture-source-{slot}",
                    "native_source_metadata_sha256": "0" * 64,
                    "nomination_status": "frozen_pending_support",
                    "fields": [
                        review.field("low", 0, [112, 112], [4096, 4096]),
                        review.field("high", 519, [112, 560], [4096, 4096]),
                    ],
                }
                for slot in (1, 2)
            ],
        }
    )


def test_synthetic_exact_packets_and_gate_before_requests(tmp_path):
    tmp_path.chmod(0o700)
    scope = fixture_scope()
    support = {
        "experiment": "E499",
        "provisional_pair": 1,
        "protocol_sha256": review.TISSUE_PROTOCOL_SHA,
        "mask_receipt_sha256": review.MASK_RECEIPT_SHA,
        "vector_receipt_sha256": review.VECTORS_RECEIPT_SHA,
        "slots": [
            {
                "slot": slot,
                "status": "passed",
                "nominal_mask_registration_supported": True,
                "archived_center_replay": {
                    "pass": True,
                    "windows": 3000,
                    "arrow_numpy_all_projected_windows_exact": True,
                    "projected_shape_xy": [28, 28],
                    "whole_window_pixel_matches": 3000,
                    "decoder_exact_cached_scores": {"encoded": 3000, "library": 3000},
                    "max_cached_score_abs_difference": {"encoded": 0.0, "library": 0.0},
                },
                "fixed_score_shifts": [
                    {
                        "offset_xy_native": [x, y],
                        "complete_archived_centers": 3000,
                        "complete_mixed_archived_centers": 1200,
                        "exact_complete_archived_centers": 3000
                        if (x, y) == (0, 0)
                        else 1800,
                        "nonexact_complete_mixed_centers": 0
                        if (x, y) == (0, 0)
                        else 1200,
                    }
                    for x, y in product((-1, 0, 1), repeat=2)
                ],
                "fields": [
                    {
                        "field_ordinal": ordinal,
                        "archived_center_tissue_share": 1.0,
                        "native_h_and_e_registration_verified": False,
                        "eligible_to_view": None,
                        **{
                            label: {
                                calibration: {
                                    "complete": True,
                                    "supported_um2": 100.0,
                                    "footprint_um2": 100.0,
                                    "tissue_share_of_full_footprint": share,
                                }
                                for calibration in (
                                    "author_nominal",
                                    "tiff_rational_nominal",
                                )
                            }
                            for label in ("L1_224", "L1_448")
                        },
                    }
                    for ordinal, share in ((1, 0.72), (2, 0.91))
                ],
            }
            for slot in (1, 2)
        ],
    }
    rgb, l1 = rasters()
    bodies = {0: review.png(rgb), 1: review.png(l1(0, 0))}
    calls = []

    def requester(region, locator):
        calls.append((region, locator))
        return bodies[region["level"]]

    support["slots"][0]["fields"][0]["L1_448"]["author_nominal"]["complete"] = False
    failure = tmp_path / "not-created"
    with pytest.raises(review.transport.GateError, match="abstain_without_replacement"):
        review.execute(scope, support, "support", "scope", failure, requester=requester)
    assert not calls and not failure.exists()
    support["slots"][0]["fields"][0]["L1_448"]["author_nominal"]["complete"] = True
    support["slots"][0]["fixed_score_shifts"][0]["nonexact_complete_mixed_centers"] = 0
    with pytest.raises(review.transport.GateError, match="unique_nominal"):
        review.execute(scope, support, "support", "scope", failure, requester=requester)
    assert not calls and not failure.exists()
    support["slots"][0]["fixed_score_shifts"][0]["nonexact_complete_mixed_centers"] = (
        1200
    )

    target = tmp_path / "closed"
    receipt = review.execute(
        scope, support, "support", "scope", target, requester=requester
    )
    assert receipt["neutral_reader_packets"] == 2 and receipt["registered_fields"] == 4
    assert receipt["tissue_limitation"]["nominal_context_tissue_share_range"] == [
        0.72,
        0.91,
    ]
    assert receipt["tissue_limitation"][
        "nominal_within_slide_context_tissue_share_gaps"
    ] == pytest.approx([0.19, 0.19])
    assert receipt["responses"] == len(calls) == 8
    assert all(
        region["maximum_body_bytes"] >= len(bodies[region["level"]])
        for region, _ in calls
    )
    routes = json.loads((target / "reader-routing.private.json").read_bytes())
    order = []
    for packet in (1, 2):
        reader = target / "readers" / f"reader-{packet}"
        neutral = json.loads((reader / "review-order.json").read_bytes())
        assert len(neutral) == 4
        assert all(
            set(row)
            == {"alias", "core", "context", "core_pixels_xy", "context_pixels_xy"}
            for row in neutral
        )
        with Image.open(reader / neutral[0]["core"]) as core:
            np.testing.assert_array_equal(np.asarray(core), rgb[224:-224, 224:-224])
            assert not core.info
        order.append(
            [(r["slot"], r["rank_endpoint"]) for r in routes if r["reader"] == packet]
        )
    assert order[0] != order[1]
    assert len({r["alias"] for r in routes}) == 8


def test_exact_l1_route_reuses_strict_png_header_and_body_gates():
    region = fixture_scope()["fields"][0]["regions"][1]
    messages = []

    class Response:
        status = 200
        content = b"mock"
        headers = (("Content-Type", "image/png"), ("Content-Length", "4"))

        def getheaders(self):
            return self.headers

        def read(self, size):
            assert size == 4
            return self.content

    response = Response()

    class Connection:
        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == (review.transport.HOST, 443, 24)

        def request(self, method, url, headers):
            messages.append((method, url, headers))

        def getresponse(self):
            return response

        def close(self):
            pass

    assert review.fetch(region, "synthetic/a b.tiff", connect=Connection) == b"mock"
    assert messages[0][0:2] == (
        "GET",
        "/wsi-service/v3/slides/region/level/1/start/164/164/size/120/120?slide_id=synthetic%2Fa+b.tiff&image_format=png",
    )
    response.content = b"bad"
    with pytest.raises(review.transport.GateError, match="truncated_l1_witness"):
        review.fetch(region, "synthetic/a b.tiff", connect=Connection)
    response.headers = [*response.headers, ("Location", "https://synthetic.invalid/")]
    with pytest.raises(
        review.transport.GateError, match="transport framing or redirect"
    ):
        review.fetch(region, "synthetic/a b.tiff", connect=Connection)
