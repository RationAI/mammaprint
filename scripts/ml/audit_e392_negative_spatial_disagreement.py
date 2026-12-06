"""Replay E355 negative-index fields with the E378 fixed 500 µm spatial dose."""

import argparse
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e355_negative_disagreement_replay as e355
from scripts.ml import audit_e378_positive_spatial_disagreement as spatial


LOCK_SHA = "61c317ec8bfe895e968822fd41406aa518a02b0da029d1633819c098d8093e5f"
e324, e335, e340, e345 = e355.e324, e355.e335, e355.e340, e355.e345
PIN, READ, VERIFY = e355.PIN, e355.READ, e355.VERIFY
fields = e355.fields


def exact_witness(eligible, chosen, codes, centered):
    VERIFY(not np.any(chosen & ~eligible), "Observed deletion leaves allowed support")
    removes = np.zeros(len(eligible), dtype=bool)
    for group in np.unique(codes[chosen]):
        available = np.flatnonzero(eligible & (codes == group))
        dose = np.count_nonzero(chosen & (codes == group))
        rank = np.lexsort((available, centered[available]))
        removes[available[rank[:dose]]] = True
    VERIFY(
        np.array_equal(
            np.bincount(codes[removes], minlength=codes.max() + 1),
            np.bincount(codes[chosen], minlength=codes.max() + 1),
        ),
        "Maximizing witness changed spatial or tissue/cancer dose",
    )
    return removes


def field_phases(original, role, slot, field_order, geometry, masks, score):
    region, centers, origin, bins = geometry
    target, high = masks
    raw, w, b, intact, affine, centered, bound = score
    signed_centered = -centered
    eligible, chosen = region & high, region & target
    VERIFY(
        int(eligible.sum()) == original["eligible_high_cancer_tiles"]
        and int(chosen.sum()) == original["joint_state_tiles"],
        "E355 original eligibility or dose changed",
    )
    if not chosen.any():
        return original | {"local_spatial_references": {}}
    phases = {}
    effect = {
        "retained_tiles": original["retained"],
        "affine_index_shift": original["signed_affine_shift_toward_recorded_negative"],
    }
    for phase_ordinal, phase in enumerate((0, 250)):
        seed = 3922026120600 + 10 * phase_ordinal + 2 * slot + field_order
        codes = spatial.spatial_codes(centers, origin + phase, bins)
        sample = spatial.e364.sample_mass(
            signed_centered, eligible, chosen, codes, np.random.default_rng(seed)
        )
        best, movable = spatial.exact_matching_ceiling(
            signed_centered, eligible, chosen, codes
        )
        result = spatial.restrict_location(
            [(sample, best, movable)], effect, -affine, bound
        )
        witness = exact_witness(eligible, chosen, codes, signed_centered)
        replay = e335.removal(raw, w, b, intact, affine, centered, witness, bound)
        maximum = result["exact_maximum_affine_shift_over_matching_subsets"]
        VERIFY(
            abs(maximum + replay["affine_raw_index_shift"]) <= e324.TOL,
            "Direct original-head extremizing subset disagrees with exact ceiling",
        )
        phases[str(phase)] = result | {
            "exact_maximum_witness_signed_float32_shift": replay[e340.SHIFT],
            "exact_maximum_witness_sign_transition_at_zero": e340.sign_transition(
                intact, replay["direct_score_corrected_original_sign"]
            ),
            "all_exact_matching_subsets_preserve_wrong_sign_certified": result[
                "all_exact_matching_subsets_preserve_wrong_sign_certified"
            ]
            if role == "miss"
            else None,
            "all_draws_preserve_wrong_sign_certified": result[
                "all_draws_preserve_wrong_sign_certified"
            ]
            if role == "miss"
            else None,
        }
    return original | {"local_spatial_references": phases}


def evaluate(
    args, indexed, prior, slot, archive, ready, rows, assets, received, heads, frozen
):
    original = e355.evaluate(
        args,
        indexed,
        prior,
        slot,
        archive,
        ready,
        rows,
        assets,
        received,
        heads,
        frozen,
    )
    reference = prior["prior_e355_result"]
    VERIFY(
        original == reference,
        "Exact E355 result must replay before new spatial controls",
    )
    alias, slide = indexed
    xy, regions, _ = e340.sealed_slide(archive, ready, alias, slide, assets[alias])
    pitch, tissue, masks = (archive[f"{alias}_{n}"] for n in ("mpp", "tissue", "masks"))
    epi, cancer = masks.T
    high = cancer > 0.90
    target = high & (epi <= 0.50)
    bins = 4 * fields.band_index(tissue, fields.TISSUE_END) + fields.band_index(
        cancer, fields.CANCER_END
    )
    centers = (xy.astype(float) + e340.FOOTPRINT / 2) * pitch
    ordinal, fold = rows[alias]["ordinal"], rows[alias]["fold"]
    body = received[alias]
    bag = e324.historical.original_bag(
        args.transport.parent / body["basename"],
        body["bytes_read"],
        xy,
        heads["means"][ordinal],
    )
    VERIFY(bag.source_sha256 == body["sha256"], "Original E355 source hash changed")
    raw = bag.raw[bag.order]
    w, b = heads["weights"][fold - 1], heads["intercepts"][fold - 1]
    intact, affine = e340.apply_direct(np.zeros(len(raw), dtype=bool), raw, w, b)
    centered = raw @ w + b - affine
    bound = e324.historical.float32_projection_bound(raw, w, b)
    results = {}
    for field_order, window in enumerate(slide["fields"]):
        name = window["role"]
        VERIFY(
            name == fields.ROLES[field_order],
            "Original outcome-blind field role changed",
        )
        lo = (
            np.asarray(window["protected_native_l2_continuous_bounds_xyxy"][:2]) * pitch
        )
        independent_lo = (
            np.asarray(window["protected_native_l2_center_xy"]) * pitch - 1000
        )
        VERIFY(
            np.allclose(lo, independent_lo, atol=e340.GEOMETRY_TOL, rtol=0),
            "The original physical lower edge is inconsistent",
        )
        results[name] = field_phases(
            original["fields"][name],
            original["role"],
            slot,
            field_order,
            (regions[name], centers, lo, bins),
            (target, high),
            (raw, w, b, intact, affine, centered, bound),
        )
    return original | {"fields": results}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e337",
        "e344",
        "e334-registration",
        "geometry-request",
        "selection",
        "assets",
        "transport",
        "sealed",
        "head-dir",
        "e14",
        "roster",
        "e130-scores",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    lock = READ(PIN(args.lock, LOCK_SHA, "E392 scope"))
    pins = lock["pins"]
    for name, module in (
        ("e355_prior_worker", e355),
        ("e364_sampling_worker", spatial.e364),
        ("e378_spatial_worker", spatial),
    ):
        PIN(Path(module.__file__), pins[name], name)
    docs = {
        key: READ(PIN(e324.ROOT / filename, pins[key], key))
        for key, filename in (
            ("e355_prior_lock", "e355-negative-disagreement-replay-lock.json"),
            ("e355_prior_result", "e355-negative-disagreement-replay.json"),
            ("e378_spatial_lock", "e378-positive-spatial-disagreement-lock.json"),
            ("e378_spatial_result", "e378-positive-spatial-disagreement.json"),
            ("e349_synthesis", "e349-negative-morphology-synthesis.json"),
        )
    }
    VERIFY(
        docs["e355_prior_result"]["worker_sha256"] == pins["e355_prior_worker"]
        and docs["e355_prior_result"]["lock_sha256"] == pins["e355_prior_lock"]
        and docs["e378_spatial_result"]["worker_sha256"] == pins["e378_spatial_worker"]
        and docs["e378_spatial_result"]["lock_sha256"] == pins["e378_spatial_lock"],
        "Mirrored protocol lineage changed",
    )
    old_pins = docs["e355_prior_lock"]["inputs_sha256"]
    inputs = {
        key: READ(PIN(e324.ROOT / filename, old_pins[key], key))
        for key, filename in e355.SOURCES.items()
    }
    for key, module in (("e340_worker", e340), ("e345_worker", e345)):
        PIN(Path(module.__file__), old_pins[key], key)
    source, ready, geometry = e345.verify_original_scope(
        args, inputs["e345_lock"]["inputs_sha256"]
    )
    rows, assets = e324.bind(source, args)
    windows = e355.bind_windows(args, inputs, rows, assets)
    received = e324.transport_files(
        PIN(
            args.transport,
            inputs["e345_lock"]["inputs_sha256"]["E325_transport"],
            "E325 exact transport",
            True,
        ),
        assets,
        source["inputs"]["e322_assets"],
    )
    with (
        np.load(geometry, allow_pickle=False) as archive,
        threadpool_limits(2, user_api="blas"),
    ):
        heads, frozen, parity = e324.load_heads(source, args)
        results = [
            evaluate(
                args,
                window,
                prior | {"prior_e355_result": reference},
                slot,
                archive,
                ready,
                rows,
                assets,
                received,
                heads,
                frozen,
            )
            for slot, (window, prior, reference) in enumerate(
                zip(
                    windows,
                    docs["e349_synthesis"]["rows"],
                    docs["e355_prior_result"]["rows"],
                    strict=True,
                )
            )
        ]
    e324.write(
        args.output,
        {
            "experiment": "E392",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": e324.sha(Path(__file__)),
            "prior_E355_sha256": pins["e355_prior_result"],
            "mirrored_E378_sha256": pins["e378_spatial_result"],
            "maximum_held_head_vs_E130_abs_error": parity,
            "verified_distinct_original_families": len(results),
            "rows": results,
        },
    )


if __name__ == "__main__":
    main()
