"""Inventory exact original CM5 footprint matches in eight registered negative fields."""

import argparse
import math
import os
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import audit_e429_localized_cm5_pair_feasibility as e429
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import acquire_e334_negative_miss_registered_fields as registration
from scripts.ml import audit_e355_negative_disagreement_replay as e355


LOCK_SHA = "e60c336a87728cc058a25c27f567f1150126b64c05f27589cbb1ab1ec08320f6"
PAIR_WORKER_SHA = "ac6e95f3dfa1ee27129e3b9d18e2e45538b7bae4d8179a71f4fca06152540a96"
e324, e335, e340, e345 = e355.e324, e355.e335, e355.e340, e355.e345
PIN, READ, VERIFY = e355.PIN, e355.READ, e355.VERIFY
SIDE, ANCHOR_SIDE, FACTOR = 896, 512, 4
SERIES = {
    "E339": ("e339-negative-pair-registered-blind-results.json", "E339/E340"),
    "E344": ("e344-negative-reserve-blinded-results.json", "E344/E345"),
}


def load_registration(directory, request_path, verified):
    metadata = READ(
        PIN(
            directory / "metadata/receipt.json",
            verified["metadata_receipt_sha256"],
            "metadata receipt",
        )
    )
    pixels = READ(
        PIN(
            directory / "pixels/receipt.json",
            verified["pixel_receipt_sha256"],
            "pixel receipt",
        )
    )
    request_sha = e324.sha(request_path)
    plan_sha = pixels["metadata_plan_sha256"]
    fields = READ(
        PIN(
            directory / "metadata/crop-plan.private.json",
            plan_sha,
            "native crop plan",
            True,
        )
    )
    roles = READ(
        PIN(
            directory / "pixels/role-join.private.json",
            pixels["role_join_sha256"],
            "registered role join",
            True,
        )
    )
    VERIFY(
        metadata["source_identity_l2_pitch_both_extents_and_exact_routes_verified"]
        and metadata["exact_archive_l2_extent_and_factor_match"]
        and metadata["metadata_plan_sha256"]
        == roles["metadata_plan_sha256"]
        == plan_sha
        and all(
            doc["request_sha256"] == request_sha
            for doc in (metadata, pixels, fields, roles)
        )
        and pixels["registered_fields"]
        == pixels["registered_anchors"]
        == len(roles["fields"])
        == 4
        and pixels["minimum_anchor_correlation"] >= 0.90
        and pixels["maximum_anchor_shift_level2_px"] == 0,
        "Original registration did not prove the exact case, factor and routes",
    )
    checked = {}
    for pos, (row, entry) in enumerate(
        zip(READ(request_path)["slides"], fields["slides"], strict=True), 1
    ):
        raw = PIN(
            directory / f"metadata/metadata-{pos}.private.json",
            entry["verified_source_metadata_sha256"],
            "raw native metadata",
            True,
        )
        geom = row["original_geometry"]
        rebuilt = registration.qualified_metadata(row, geom, raw.read_bytes())
        VERIFY(
            all(rebuilt[key] == value for key, value in entry.items())
            and entry["factor"] == FACTOR
            and entry["native_l2_extent_xy"] == geom["stored_l2_extent_xy"],
            "Native source extent or registered integer field route changed",
        )
        panel_role = geom["panel_role"]
        for field in entry["fixed_fields"]:
            role = field["role"]
            (join,) = [
                item
                for item in roles["fields"]
                if item["panel_role"] == panel_role and item["role"] == role
            ]
            VERIFY(
                join["frozen_ordinal"] == field["ordinal"],
                "Exact field order changed after registration",
            )
            checked[panel_role, role] = (entry, field, join)
    return checked


def contains(outer, inner):
    return np.all(outer[0] <= inner[0]) and np.all(inner[1] <= outer[1])


def member_geometry(top_left, pitch, source, projected_crop, anchor):
    footprint = np.stack((top_left, top_left + SIDE))
    center = top_left + SIDE // 2
    radius = [Fraction(224, 1) / mpp for mpp in pitch]
    centers = [int(value) for value in center]
    context = np.array(
        [
            [
                math.floor(point - half)
                for point, half in zip(centers, radius, strict=True)
            ],
            [
                math.ceil(point + half)
                for point, half in zip(centers, radius, strict=True)
            ],
        ]
    )
    VERIFY(
        contains(context, footprint),
        "The authored 448 µm context must contain the original footprint",
    )
    public = {
        "footprint_inside_native_extent": bool(contains(source, footprint)),
        "footprint_inside_projected_registered_l2": bool(
            contains(projected_crop, footprint)
        ),
        "footprint_inside_cached_l0_anchor": bool(contains(anchor, footprint)),
        "context_inside_native_extent": bool(contains(source, context)),
        "context_inside_projected_registered_l2": bool(
            contains(projected_crop, context)
        ),
        "context_inside_cached_l0_anchor": bool(contains(anchor, context)),
    }
    private = {
        "original_footprint_native_xyxy": footprint.ravel().tolist(),
        "native_center_xy": center.tolist(),
        "author_448_um_native_outward_xyxy": context.ravel().tolist(),
        "nominal_native_pitch_um_xy": [str(value) for value in pitch],
    }
    return public, private


def signed_closure(field_role, region, low, centered, original, prior, replay):
    n = len(centered)
    inside = region & low
    k = int(inside.sum())
    VERIFY(
        int(region.sum())
        == original["full_window_tiles"]
        == prior["tiles_removed_per_field"]
        and k == original["joint_state_tiles"],
        "Original fixed field or state dose changed",
    )
    historical = prior[
        "target_signed_shift"
        if field_role == e340.fields.ROLES[0]
        else "comparator_signed_shift"
    ]
    whole = replay(region)
    VERIFY(
        abs(whole[e340.SHIFT] - historical) <= e324.TOL,
        "Original E349 full-window shift changed",
    )
    if not k:
        VERIFY(
            original["status"] == "abstained_empty", "The original empty state changed"
        )
        return
    observed = replay(inside)[e340.SHIFT]
    mass = math.fsum(centered[inside])
    singleton = math.fsum(float(value) / (n - 1) for value in centered[inside])
    expected = original["signed_affine_shift_toward_recorded_negative"]
    VERIFY(
        original["removed"] == k
        and original["retained"] == n - k
        and abs(mass / (n - k) - expected) <= e324.TOL
        and abs(singleton * (n - 1) / (n - k) - expected) <= e324.TOL
        and abs(observed - original["signed_shift_toward_recorded_negative"])
        <= e324.TOL,
        "Recorded-negative whole-state effect did not reconstruct",
    )


def summarize_field(field, cfg):
    summary, selected = e429.record(field, cfg)
    primary, sensitivity = (
        e429.exact_pairs(field, cfg, phase) for phase in e429.PHASES
    )
    geometries = field["geometry"]
    evidence = -field["signed"]
    for label, pairs in (("primary_0", primary), ("sensitivity_250", sensitivity)):
        summary[label]["adverse_pairs"] = sum(int(evidence[a] > 0) for a, _ in pairs)
        summary[label]["adverse_pairs_with_source_valid_author_context"] = sum(
            int(
                evidence[a] > 0
                and geometries[a][0]["context_inside_native_extent"]
                and geometries[b][0]["context_inside_native_extent"]
            )
            for a, b in pairs
        )
        summary[label]["adverse_pairs_with_author_context_inside_l2_projection"] = sum(
            int(
                evidence[a] > 0
                and geometries[a][0]["context_inside_projected_registered_l2"]
                and geometries[b][0]["context_inside_projected_registered_l2"]
            )
            for a, b in pairs
        )
    if selected is None:
        return summary, selected
    t, c = selected["field_row_indices_private"]
    prior = summary.pop("selected_historical_evidence")
    target_shift = prior.pop("target_singleton_affine_shift")
    comparator_shift = prior.pop("comparator_singleton_affine_shift")
    VERIFY(
        target_shift > 0
        and math.isclose(target_shift, evidence[t] / (field["bag"] - 1))
        and math.isclose(comparator_shift, evidence[c] / (field["bag"] - 1)),
        "Pair selection failed the recorded-negative sign conversion",
    )
    summary["selected_historical_evidence"] = prior | {
        "target_singleton_toward_recorded_negative": target_shift,
        "comparator_singleton_toward_recorded_negative": comparator_shift,
        "target_minus_comparator_toward_negative": target_shift - comparator_shift,
    }
    summary["selected_historical_evidence"]["target_centered_evidence"] = float(
        evidence[t]
    )
    summary["selected_historical_evidence"]["comparator_centered_evidence"] = float(
        evidence[c]
    )
    target_geometry, comparator_geometry = geometries[t][0], geometries[c][0]
    summary["native_geometry"] = {
        key: int(value) + int(comparator_geometry[key])
        for key, value in target_geometry.items()
    }
    for label, i in (("target", t), ("comparator", c)):
        VERIFY(
            selected[f"{label}_native_xyxy_private"]
            == geometries[i][1]["original_footprint_native_xyxy"],
            "Original L0 coordinate mapping differs between routes",
        )
        selected[label] = geometries[i][1]
    return summary, selected


def score_case(
    args,
    pair,
    role,
    bound,
    family_rows,
    assets,
    receipts,
    ready,
    archive,
    heads,
    frozen,
    previous,
    prior,
    verified,
    cfg,
):
    alias, slide = bound
    row, body = family_rows[alias], receipts[alias]
    xy, regions, _ = e340.sealed_slide(archive, ready, alias, slide, assets[alias])
    xy = xy.astype(np.int64)
    pitch, tissue, masks = (
        archive[f"{alias}_{name}"] for name in ("mpp", "tissue", "masks")
    )
    epi, cancer = masks.T
    high = cancer > 0.90
    low = high & (epi <= 0.50)
    ordinal, fold = row["ordinal"], row["fold"]
    VERIFY(
        row["role"] == role
        and row["slide"] == heads["slides"][ordinal]
        and row["family"] == heads["families"][ordinal]
        and fold == int(heads["folds"][ordinal])
        and len(xy) == row["count"] == int(heads["counts"][ordinal])
        and heads["target"][ordinal] <= -0.30
        and bool(frozen[ordinal] >= 0) == (role == "miss"),
        "Recorded-negative training-family/score lineage changed",
    )
    bag = e324.historical.original_bag(
        args.transport.parent / body["basename"],
        body["bytes_read"],
        xy,
        heads["means"][ordinal],
    )
    VERIFY(bag.source_sha256 == body["sha256"], "Original E325 Parquet body changed")
    raw = bag.raw[bag.order]
    w, b = heads["weights"][fold - 1], heads["intercepts"][fold - 1]
    intact, affine = e340.apply_direct(np.zeros(len(xy), dtype=bool), raw, w, b)
    centered = raw @ w + b - affine
    bound_rounding = e324.historical.float32_projection_bound(raw, w, b)
    VERIFY(
        abs(intact - frozen[ordinal]) <= e324.TOL
        and abs(intact - affine) <= bound_rounding
        and abs(math.fsum(centered) / len(raw)) <= e324.TOL,
        "Original held-fold ridge score was not reproduced",
    )

    def replay(removed):
        return e335.removal(
            raw, w, b, intact, affine, centered, removed, bound_rounding
        )

    result, private = [], []
    for window in slide["fields"]:
        field_role = window["role"]
        region = regions[field_role]
        original = previous["fields"][field_role]
        VERIFY(
            int((region & high).sum()) == original["eligible_high_cancer_tiles"],
            "Original high-cancer support changed",
        )
        signed_closure(field_role, region, low, centered, original, prior, replay)
        entry, field, join = verified[role, field_role]
        start = np.asarray(field["crop_start_xy"])
        projected_crop = FACTOR * np.stack((start, start + field["crop_size_xy"]))
        anchor_start = np.asarray(field["anchor_l0_start_xy"])
        anchor = np.stack((anchor_start, anchor_start + ANCHOR_SIDE))
        source = np.stack((np.zeros(2, dtype=int), entry["native_l0_extent_xy"]))
        window_xy = xy[region]
        coords = FACTOR * window_xy
        native_pitch = [Fraction(str(value)) / FACTOR for value in pitch]
        geometry = [
            member_geometry(point, native_pitch, source, projected_crop, anchor)
            for point in coords
        ]
        VERIFY(
            all(
                meta["footprint_inside_native_extent"]
                and meta["footprint_inside_projected_registered_l2"]
                for meta, _ in geometry
            )
            and len({tuple(point) for point in coords}) == len(coords),
            "At least one original registered footprint is incomplete at the mapped native extent",
        )
        origin = (
            np.asarray(window["protected_native_l2_continuous_bounds_xyxy"][:2]) * pitch
        )
        independent_origin = (
            np.asarray(window["protected_native_l2_center_xy"]) * pitch - 1000
        )
        VERIFY(
            np.allclose(origin, independent_origin, rtol=0, atol=e340.GEOMETRY_TOL),
            "Original E392 spatial origin drifted",
        )
        context = {
            "coords": coords,
            "center_um": (window_xy + 112) * pitch,
            "origin": origin,
            "tissue": tissue[region],
            "cancer": cancer[region],
            "bag": len(xy),
            "signed": -centered[region],
            "flags": np.column_stack((high, low, high & ~low))[region],
            "geometry": geometry,
        }
        stats, chosen = summarize_field(context, cfg)
        identity = {
            "anonymous_case": f"{pair}-{role}",
            "case_pair": pair,
            "outcome_role": role,
            "field_role": field_role,
        }
        result.append(identity | stats)
        if chosen is not None:
            chosen["original_bag_row_indices_private"] = np.flatnonzero(region)[
                chosen["field_row_indices_private"]
            ].tolist()
            private.append(
                identity
                | chosen
                | {
                    "private_original_wsi_locator": slide[
                        "private_original_wsi_locator"
                    ],
                    "registered_field_alias": join["alias"],
                    "registered_field_l2_projected_native_xyxy": projected_crop.ravel().tolist(),
                    "registered_native_anchor_xyxy": anchor.ravel().tolist(),
                    "source_native_extent_xy": source[1].tolist(),
                }
            )
    return result, private


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e337",
        "e344",
        "e339-registered",
        "e344-registered",
        "sealed",
        "selection",
        "assets",
        "transport",
        "head-dir",
        "e14",
        "roster",
        "e130-scores",
        "output",
        "owner-output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    lock = READ(PIN(args.lock, LOCK_SHA, "E445 scope"))
    pins = lock["pins"]
    e392_lock = READ(
        PIN(
            e324.ROOT / "e392-negative-spatial-disagreement-lock.json",
            pins["e392_lock"],
            "E392 lock",
        )
    )
    e392 = READ(
        PIN(
            e324.ROOT / "e392-negative-spatial-disagreement.json",
            pins["e392_result"],
            "E392 result",
        )
    )
    PIN(Path(e429.__file__), PAIR_WORKER_SHA, "E429 matched footprint routine")
    PIN(
        e324.ROOT / "e439-distilled-beetle-project-footprint-feasibility.md",
        pins["e439_context_geometry"],
        "E439 context",
    )
    cfg = READ(
        PIN(
            e324.ROOT / "e429-localized-cm5-pair-feasibility-lock.json",
            pins["e429_lock"],
            "E429 scope",
        )
    )["phase_and_strata"]
    VERIFY(
        e392["lock_sha256"] == pins["e392_lock"]
        and cfg["native_footprint_side"] == SIDE
        and tuple(cfg["tissue_upper_inclusive"]) == e340.fields.TISSUE_END
        and tuple(cfg["cancer_upper_inclusive"]) == e340.fields.CANCER_END
        and "500 micrometer" in e392_lock["spatial_conditioning"]
        and "phase" in e392_lock["spatial_conditioning"],
        "Precedent locks disagree on physical matching or score bands",
    )
    e355_lock = READ(
        PIN(
            e324.ROOT / "e355-negative-disagreement-replay-lock.json",
            e392_lock["pins"]["e355_prior_lock"],
            "E355 scope",
        )
    )
    scopes = e355_lock["inputs_sha256"]
    docs = {
        key: READ(PIN(e324.ROOT / e355.SOURCES[key], scopes[key], key))
        for key in ("e340_lock", "e345_lock", "e349_synthesis")
    }
    PIN(Path(e345.__file__), scopes["e345_worker"], "E345 scope reader")
    source, ready, geometry = e345.verify_original_scope(
        args, docs["e345_lock"]["inputs_sha256"]
    )
    rows, assets = e324.bind(source, args)
    receipts = e324.transport_files(
        PIN(
            args.transport,
            docs["e345_lock"]["inputs_sha256"]["E325_transport"],
            "E325 transport",
            True,
        ),
        assets,
        source["inputs"]["e322_assets"],
    )
    requests = {
        key: SimpleNamespace(
            request=path / "conditional-request.private.json",
            field_selection=path / "selection.json",
            field_result=path / "result.json",
        )
        for key, path in (("E339", args.e337), ("E344", args.e344))
    }
    cases = {
        "E339": e340.bound_slides(
            requests["E339"], docs["e340_lock"]["inputs_sha256"], rows, assets
        ),
        "E344": e345.bound_slides(requests["E344"], docs["e345_lock"], rows, assets),
    }
    VERIFY(
        len(
            {
                rows[alias]["family"]
                for case in cases.values()
                for alias, _ in case.values()
            }
        )
        == 4,
        "Original two pairs do not cover four distinct families",
    )
    public_rows, owner_rows = [], []
    with (
        np.load(geometry, allow_pickle=False) as archive,
        threadpool_limits(2, user_api="blas"),
    ):
        heads, frozen, parity = e324.load_heads(source, args)
        for pair, directory in (
            ("E339", args.e339_registered),
            ("E344", args.e344_registered),
        ):
            path, analysis = SERIES[pair]
            registration_doc = READ(
                PIN(
                    e324.ROOT / path,
                    pins[f"{pair.lower()}_registration"],
                    "registered field receipt",
                )
            )
            verified = load_registration(
                directory, requests[pair].request, registration_doc
            )
            for role, bound in cases[pair].items():
                (previous,) = [
                    row
                    for row in e392["rows"]
                    if row["analysis"] == analysis and row["role"] == role
                ]
                (prior,) = [
                    row
                    for row in docs["e349_synthesis"]["rows"]
                    if row["analysis"] == analysis and row["role"] == role
                ]
                results, private = score_case(
                    args,
                    pair,
                    role,
                    bound,
                    rows,
                    assets,
                    receipts,
                    ready,
                    archive,
                    heads,
                    frozen,
                    previous,
                    prior,
                    verified,
                    cfg,
                )
                public_rows.extend(results)
                owner_rows.extend(private)
    VERIFY(len(public_rows) == 8, "The locked eight fields were not all evaluated")
    e324.write(
        args.owner_output,
        {
            "experiment": "E445",
            "protocol_sha256": LOCK_SHA,
            "primary_pairs": owner_rows,
        },
    )
    e324.write(
        args.output,
        {
            "experiment": "E445",
            "protocol_sha256": LOCK_SHA,
            "worker_sha256": e324.sha(Path(__file__)),
            "owner_primary_pair_plan_sha256": e324.sha(args.owner_output),
            "maximum_held_head_vs_E130_abs_error": parity,
            "verified_distinct_original_families": 4,
            "fields": public_rows,
            "overall_support": e429.distinct_support(public_rows),
            "support_by_role": {
                role: e429.distinct_support(
                    [row for row in public_rows if row["outcome_role"] == role]
                )
                for role in e324.ROLES
            },
            "images_opened": 0,
            "network_requests": 0,
            "archived_or_held_test_rows": 0,
        },
    )


if __name__ == "__main__":
    main()
