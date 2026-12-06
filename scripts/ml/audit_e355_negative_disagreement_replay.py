"""Replay the fixed cancer-high, epithelial-low state in all E349 windows."""

import argparse
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e340_e337_fixed_field_replay as e340
from scripts.ml import audit_e345_e344_fixed_field_replay as e345


LOCK_SHA = "db62d72733ef8994e2ec929dc1d4ef7c7f9edc722c5b40ebfff43741e28a2ad1"
e324, e335, fields = e340.e324, e340.e335, e340.fields
PIN, READ, VERIFY = e340.PIN, e340.READ, e340.VERIFY
SOURCES = {
    "e335_lock": "e335-e331-frozen-field-replay-lock.json",
    "e340_lock": "e340-e337-fixed-field-replay-lock.json",
    "e345_lock": "e345-e344-fixed-field-replay-lock.json",
    "e349_synthesis": "e349-negative-morphology-synthesis.json",
    "e305_reference": "e305-registered-control-field-effects-results.json",
}


def bind_windows(args, docs, rows, assets):
    pins = docs["e335_lock"]["inputs_sha256"]
    args.binder = args.sealed.parent / "geometry-only-crossing-pair.private.json"
    binder = READ(
        PIN(
            args.binder,
            pins["E324_geometry_only_crossing_pair_binder"],
            "E324 binder",
            True,
        )
    )
    args.metadata_plan = args.e334_registration / "metadata/crop-plan.private.json"
    args.pixel_receipt = args.e334_registration / "pixels/receipt.json"
    args.role_join = args.e334_registration / "pixels/role-join.private.json"
    first = e335.bound_fields(args, pins, binder)
    first_alias = e324.alias(binder["source_nomination_ordinal"], "miss")
    original = e340.bound_slides(
        SimpleNamespace(
            request=args.e337 / "conditional-request.private.json",
            field_selection=args.e337 / "selection.json",
        ),
        docs["e340_lock"]["inputs_sha256"],
        rows,
        assets,
    )
    reserve = e345.bound_slides(
        SimpleNamespace(
            request=args.e344 / "conditional-request.private.json",
            field_selection=args.e344 / "selection.json",
            field_result=args.e344 / "result.json",
        ),
        docs["e345_lock"],
        rows,
        assets,
    )
    windows = [(first_alias, first), *original.values(), *reserve.values()]
    VERIFY(
        len(windows) == len({rows[key]["family"] for key, _ in windows}) == 5,
        "Original five-window-family design changed",
    )
    return windows


def replay_window(prior, slot, regions, tissue, masks, score):
    epi, cancer = masks.T
    high = cancer > 0.90
    target = high & (epi <= 0.50)
    strata = 4 * fields.band_index(tissue, fields.TISSUE_END) + fields.band_index(
        cancer, fields.CANCER_END
    )
    raw, w, b, intact, affine, centered, bound = score
    result = {}
    for j, (role, region) in enumerate(regions.items()):
        full = e335.removal(raw, w, b, intact, affine, centered, region, bound)
        previous = prior["target_signed_shift" if j == 0 else "comparator_signed_shift"]
        VERIFY(
            full["removed_original_tiles"] == prior["tiles_removed_per_field"]
            and abs(full[e340.SHIFT] - previous) <= e324.TOL,
            "Original E349 whole-field result did not reproduce",
        )
        subset = region & target
        record = {
            "full_window_tiles": int(region.sum()),
            "eligible_high_cancer_tiles": int((region & high).sum()),
            "joint_state_tiles": int(subset.sum()),
        }
        if not record["joint_state_tiles"]:
            result[role] = record | {
                "status": "abstained_empty",
                "retains_original_call": True,
            }
            continue
        effect = e335.removal(raw, w, b, intact, affine, centered, subset, bound)
        after_negative = effect.pop("direct_score_corrected_original_sign")
        controls = fields.location_control(
            -centered, region & high, subset, strata, 2 * slot + j
        )
        result[role] = record | {
            "status": "scored",
            "removed": effect["removed_original_tiles"],
            "retained": effect["retained_original_tiles"],
            "signed_shift_toward_recorded_negative": effect[e340.SHIFT],
            "signed_affine_shift_toward_recorded_negative": -effect[
                "affine_raw_index_shift"
            ],
            "sign_transition_at_zero": e340.sign_transition(intact, after_negative),
            "abs_full_precision_affine_parity_error": effect[
                "abs_full_precision_affine_parity_error"
            ],
            "conditional_toward_negative_location_control": controls,
        }
    return result


def evaluate(
    args, indexed, prior, slot, archive, ready, rows, assets, received, heads, frozen
):
    alias, slide = indexed
    row, body = rows[alias], received[alias]
    xy, regions, _ = e340.sealed_slide(archive, ready, alias, slide, assets[alias])
    ordinal, fold = row["ordinal"], row["fold"]
    VERIFY(
        row["slide"] == heads["slides"][ordinal]
        and row["family"] == heads["families"][ordinal]
        and fold == int(heads["folds"][ordinal])
        and len(xy) == row["count"] == int(heads["counts"][ordinal])
        and heads["target"][ordinal] <= -0.30
        and bool(frozen[ordinal] >= 0) == (row["role"] == prior["role"] == "miss")
        and row["role"] == prior["role"],
        "Original held-fold role or strong-negative lineage changed",
    )
    bag = e324.historical.original_bag(
        args.transport.parent / body["basename"],
        body["bytes_read"],
        xy,
        heads["means"][ordinal],
    )
    VERIFY(bag.source_sha256 == body["sha256"], "Sealed body changed")
    raw = bag.raw[bag.order]
    w, b = heads["weights"][fold - 1], heads["intercepts"][fold - 1]
    intact, affine = e340.apply_direct(np.zeros(len(raw), dtype=bool), raw, w, b)
    bound = e324.historical.float32_projection_bound(raw, w, b)
    evidence = raw @ w + b
    parity = abs(intact - frozen[ordinal])
    VERIFY(
        parity <= e324.TOL
        and abs(math.fsum(evidence) / len(raw) - affine) <= e324.TOL
        and abs(intact - affine) <= bound,
        "Original held-head intact parity failed",
    )
    result = replay_window(
        prior,
        slot,
        regions,
        archive[f"{alias}_tissue"],
        archive[f"{alias}_masks"],
        (raw, w, b, intact, affine, evidence - affine, bound),
    )
    return {
        "analysis": prior["analysis"],
        "role": prior["role"],
        "intact_bag_E130_abs_error": parity,
        "fields": result,
    }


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
    lock = READ(PIN(args.lock, LOCK_SHA, "E355 scope"))
    pins = lock["inputs_sha256"]
    docs = {
        key: READ(PIN(e324.ROOT / name, pins[key], key))
        for key, name in SOURCES.items()
    }
    for worker, key in ((e340, "e340_worker"), (e345, "e345_worker")):
        PIN(Path(worker.__file__), pins[key], key)
    source, ready, geometry = e345.verify_original_scope(
        args, docs["e345_lock"]["inputs_sha256"]
    )
    rows, assets = e324.bind(source, args)
    windows = bind_windows(args, docs, rows, assets)
    received = e324.transport_files(
        PIN(
            args.transport,
            docs["e345_lock"]["inputs_sha256"]["E325_transport"],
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
            for slot, (window, prior) in enumerate(
                zip(windows, docs["e349_synthesis"]["rows"], strict=True)
            )
        ]
    e324.write(
        args.output,
        {
            "experiment": "E355",
            "lock_sha256": LOCK_SHA,
            "worker_sha256": e324.sha(Path(__file__)),
            "maximum_held_head_vs_E130_abs_error": parity,
            "verified_distinct_original_families": len(results),
            "rows": results,
            "positive_control_context_E305": [
                item["within_low_epithelial_field"]
                for item in docs["e305_reference"]["controls"]
            ],
        },
    )


if __name__ == "__main__":
    main()
