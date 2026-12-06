"""Reproduce the exact E441 patch frame using its retained registered L2 pyramid."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

import numpy as np

from scripts.ml import acquire_e420_project_native_he as e420
from scripts.ml import audit_e435_distilled_beetle_native_readout as e435
from scripts.ml import audit_e441_project_beetle_footprints as e441
from scripts.ml import restore_e440_project_beetle_context as e440


REPORT = e441.REPORT
NATIVE_PITCH = e441.PITCH
L2_PITCH = 4 * NATIVE_PITCH
AUTH = "exact-E449-18-archived-L2-patches"
ROLES = e441.ROLES
BASE_PROOF_SHA = "5ee70dc59a7fad58abd5aa13995f9575efa935eb76fcb1a2728830e51f2d6d60"
BASE_RESULT_SHA = "7f86a2b745c2feba07ea735d765c71d1dd3c8e4ebdd4578a1e3844243728b9a9"
BASE_RECEIPT_SHA = "fe143219e15d4e61b6a3c04da3afd779e79dc1c1087681f735b44b5dd46b398f"
BASE_REDUCTION_SHA = "11b3e459ea89881df11386988eb389d31d2be8137e43fe71ade43fe1da321ba5"
BASE_WORKER_SHA = "27626a5101048ed975a92792d865f0ca0d81f0b28d14f82a74fd90746b302c26"
E420_PROOF_SHA = "3f1c5c6f2beb0f0b1a72ca60245991319d007c19e8f76361e3fb97116c599ad2"
require = e440.require


def private(path, digest):
    return json.loads(e420.read_private(path, digest, limit=500_000))


def native_l2_bounds(lower):
    return [
        *(math.floor(value / L2_PITCH) for value in lower),
        *(math.ceil((value + e435.PATCH) / L2_PITCH) for value in lower),
    ]


def in_bounds(box, reference):
    return all(
        reference[i] <= box[i] < box[i + 2] <= reference[i + 2] for i in range(2)
    )


def l2_geometry(lower, archived):
    need = native_l2_bounds(lower)
    fit = in_bounds(need, archived)
    require(
        fit
        == all(
            archived[i] * L2_PITCH <= lower[i]
            and lower[i] + e435.PATCH <= archived[i + 2] * L2_PITCH
            for i in range(2)
        ),
        "Exact L2 pixel-edge rounding changed patch eligibility",
    )
    return need, fit


def reference_receipts(args):
    verify = e435.read(
        REPORT / "e441-project-beetle-footprints-verification.json", BASE_PROOF_SHA
    )
    e435.exact(REPORT / "e441-project-beetle-footprints-result.json", BASE_RESULT_SHA)
    require(
        verify["raw_and_reduced_byte_identical"]
        and verify["result_sha256"] == BASE_RESULT_SHA
        and verify["worker_sha256"] == BASE_WORKER_SHA
        and verify["independent_exact_owner_raw_receipt_sha256_both_passes"]
        == BASE_RECEIPT_SHA
        and verify["owner_reduction_sha256_both_passes"] == BASE_REDUCTION_SHA,
        "Independent E441 two-pyramid baseline witness changed",
    )
    require(
        args.baseline_first.resolve() != args.baseline_repeat.resolve(),
        "Use two original E441 processes",
    )
    expected = {f"P{i:02d}-{role}" for i in range(1, 13) for role in ROLES}
    receipts = []
    for path in (args.baseline_first, args.baseline_repeat):
        e435.owner(path, directory=True)
        e435.owner(path / "raw", directory=True)
        rec = private(path / "score-receipt.private.json", BASE_RECEIPT_SHA)
        e435.owner(path / "reduction.private.json")
        require(
            rec["experiment"] == "E441"
            and rec["worker_sha256"] == BASE_WORKER_SHA
            and rec["threads"] == [4, 1]
            and rec["reduction_sha256"] == BASE_REDUCTION_SHA
            and rec["original_e420_handoff_sha256"] == e440.E420_HANDOFF_SHA
            and rec["original_e439_plan_sha256"] == e440.E439_SHA
            and rec["original_e430_paired_readout_sha256"] == e441.E430_SHA
            and rec["original_e434_plan_sha256"] == e441.E434_SHA
            and rec["raw_probability_axis_order"] == "y,x,channel"
            and rec["channel_order"] == list(e435.CHANNELS)
            and set(rec["slots"]) == expected
            and {p.name for p in (path / "raw").iterdir()}
            == {f"{s}.npy" for s in expected},
            "Original exact L0 reference source or raw grid scope changed",
        )
        receipts.append(rec)
    require(receipts[0] == receipts[1], "Original E441 receipts do not match")
    return receipts[0]


def check_geometry(args, lock_sha):
    require(
        e440.sha_file(e441.__file__) == BASE_WORKER_SHA,
        "Original E441 area or role adapter changed",
    )
    bindings, _, weights, pins, model_lock = e441.metadata(args)
    base = reference_receipts(args)
    require(
        base["strict_e432_assigned_tensor_digest"]
        == pins["e432_strict_assigned_tensor_digest"],
        "L2 and L0 are not using the same verified learned state",
    )
    old = private(args.e420_request_plan, e440.E420_REQUEST_SHA)
    history = e435.read(REPORT / "e420-project-native-he-complete.json", E420_PROOF_SHA)
    require(
        history["hashes"]["handoff"] == e440.E420_HANDOFF_SHA
        and history["hashes"]["plan"] == e440.E420_REQUEST_SHA
        and history["registration"]["max_abs_shift_l2_pixels"] == {"min": 0, "max": 0}
        and history["receipt_totals"]["fields"] == 12,
        "Original full field registration did not use the exact zero-shift source",
    )
    archived = {r["field_id"]: r for r in old["fields"]}
    plan = []
    for pair in bindings:
        edge = pair["source"]
        source = archived[edge["field_id"]]
        (provenance,) = private(
            Path(source["source_metadata_path"]), source["source_metadata_sha256"]
        )
        limit = source["historical_outward_rounded_l2_xyxy"]
        panel_wh = [limit[i + 2] - limit[i] for i in range(2)]
        source_extent = [provenance["levels"][2]["extent"][axis] for axis in "xy"]
        crop_path = Path(source["l2_crop_path"])
        e435.owner(crop_path)
        require(
            source["source_metadata_sha256"] == edge["source_metadata_sha256"]
            and source["source_locator"]
            == edge["source_locator"]
            == provenance["id"].removeprefix("/mnt/")
            and source["original_mask_geometry_sha256"]
            == edge["original_mask_geometry_sha256"]
            and source["required_grid_aligned_l0_xyxy"] == edge["canonical_l0_xyxy"]
            and edge["registration"]["max_abs_shift_l2_pixels"] == 0
            and edge["registration"]["correlation"] >= 0.90
            and tuple(Fraction(str(v)) for v in source["native_pitch_um_xy"])
            == (NATIVE_PITCH, NATIVE_PITCH)
            and tuple(
                Fraction(str(provenance["pixel_size_nm"][a])) / 1000 for a in "xy"
            )
            == (NATIVE_PITCH, NATIVE_PITCH)
            and provenance["levels"][0]["downsample_factor"] == 1
            and provenance["levels"][2]["downsample_factor"] == 4
            and in_bounds(limit, [0, 0, *source_extent])
            and in_bounds([4 * v for v in limit], edge["canonical_l0_xyxy"])
            and len(panel_wh) == 2
            and 0 < crop_path.stat().st_size <= 15_000_000,
            "An archived L2 crop has missing origin, source, pitch, extent or registration evidence",
        )
        record = {k: pair[k] for k in ("pair_id", "anonymous_case", "field_role")}
        record["archived_l2_private"] = {
            "path": str(crop_path),
            "sha256": source["l2_crop_sha256"],
            "l2_global_bounds_xyxy": limit,
            "l2_shape_wh": panel_wh,
            "historical_zero_shift_registration_via_e420": True,
        }
        record["members"] = {}
        for role, item in pair["original_members"].items():
            slot = f"{pair['pair_id']}-{role}"
            original = base["slots"][slot]
            lower = item["lower"]
            required, fits = l2_geometry(lower, limit)
            member = item["member"]
            require(
                original["state"] == "scored"
                and original["raw_file"] == f"raw/{slot}.npy"
                and original["original_private_alias"] == member["alias_private"]
                and original["original_896_footprint_l0_xyxy"]
                == member["footprint_l0_xyxy"]
                and original["source_outward_l0_xyxy"]
                == member["input_outward_l0_xyxy"]
                and tuple(map(Fraction, original["patch_lower_xy_um_fraction"]))
                == lower
                and Fraction(original["source_native_pitch_um_fraction"])
                == NATIVE_PITCH,
                "Same true original E441 footprint or authored output-cell origin cannot be proved",
            )
            record["members"][role] = {
                "slot_id": slot,
                "eligible": fits,
                "ineligibility_reason": None
                if fits
                else "entire_448_um_context_exceeds_original_L2_crop",
                "input_lower_xy_um_fraction": list(map(str, lower)),
                "outward_l2_xyxy": required,
                "original_896_footprint_l0_xyxy": member["footprint_l0_xyxy"],
                "baseline_raw_sha256": original["raw_file_sha256"],
            }
        record["eligible_slot_count"] = sum(
            m["eligible"] for m in record["members"].values()
        )
        plan.append(record)
    counts = Counter(pair["eligible_slot_count"] for pair in plan)
    require(counts == {2: 7, 1: 4, 0: 1}, "Unexpected exact fixed geometry inventory")
    return (
        {
            "experiment": "E449",
            "public_lock_sha256": lock_sha,
            "worker_sha256": e440.sha_file(__file__),
            "nominal_pitch_um_fraction": str(L2_PITCH),
            "e441_two_original_score_receipts_sha256": BASE_RECEIPT_SHA,
            "e420_registered_source_proof_sha256": E420_PROOF_SHA,
            "physical_frame_verified_before_source_body_reads": True,
            "pairs": plan,
        },
        weights,
        pins,
        model_lock,
    )


def stats(raw, weights):
    full = e441.footprint_stats(raw, weights)
    return {
        "soft_sum": full["area_weighted_mean_p_nie_plus_ie"],
        "soft_channels": full["area_weighted_mean_by_channel"],
        "hard_share": full["raw_top_epithelial_share"],
        "hard_exact_fraction": full["raw_top_epithelial_share_exact_fraction"],
    }


def reference_raw(args, base, slot):
    name = f"raw/{slot}.npy"
    for path in (args.baseline_first, args.baseline_repeat):
        e435.exact(path / name, base["raw_file_sha256"], private=True)
    pixels = np.load(args.baseline_first / name, allow_pickle=False)
    require(
        e435.valid_probability(pixels)
        and e435.tensor_sha(pixels) == base["raw_probability_sha256"],
        "Both verified original L0 outputs must match the pinned scores",
    )
    return pixels


def hard_transition(first, second, weights):
    sl = np.s_[115:333, 115:333]
    was = np.isin(first[sl].argmax(axis=-1), (2, 3))
    now = np.isin(second[sl].argmax(axis=-1), (2, 3))
    categories = 2 * was + now
    edge = weights[115]
    core = np.bincount(categories[1:-1, 1:-1].ravel(), minlength=4)
    side = np.bincount(
        np.concatenate(
            (categories[[0, -1], 1:-1].ravel(), categories[1:-1, [0, -1]].ravel())
        ),
        minlength=4,
    )
    corners = np.bincount(categories[np.ix_([0, -1], [0, -1])].ravel(), minlength=4)
    exact = [
        int(a) + int(b) * edge + int(c) * edge**2
        for a, b, c in zip(core, side, corners, strict=True)
    ]
    total = sum(weights) ** 2
    require(sum(exact) == total, "Paired original footprint area did not close")
    return {
        "l2_gains_epithelial_share": float(exact[1] / total),
        "l2_loses_epithelial_share": float(exact[2] / total),
        "all_top_epithelial_disagreement_share": float((exact[1] + exact[2]) / total),
    }


def delta(before, after):
    hard = Fraction(after["hard_exact_fraction"]) - Fraction(
        before["hard_exact_fraction"]
    )
    return {
        "soft_sum": after["soft_sum"] - before["soft_sum"],
        "hard_share": float(hard),
        "hard_exact_fraction": str(hard),
        "soft_channels": {
            c: after["soft_channels"][c] - before["soft_channels"][c]
            for c in e435.CHANNELS
        },
    }


def comparison(members, source):
    return delta(members["comparator"][source], members["target"][source])


def pair_change(members):
    prior, now = [comparison(members, key) for key in ("l0", "l2")]
    pd = {}
    for kind in ("soft_sum", "hard_share"):
        a, b = [m[kind] for m in (prior, now)]
        if kind == "hard_share":
            a, b = [Fraction(m["hard_exact_fraction"]) for m in (prior, now)]
        pd[kind] = {
            "l0_target_minus_comparator": float(a),
            "l2_target_minus_comparator": float(b),
            "l2_minus_l0_pair_difference": float(b - a),
            "l0_direction": e441.direction(a),
            "l2_direction": e441.direction(b),
            "direction_changed": e441.direction(a) != e441.direction(b),
        }
    return pd


def summary(pairs):
    groups = {"members_in_complete_pairs": 2, "members_in_singleton_pairs": 1}
    out = {}
    for label, count in groups.items():
        rows = [
            m
            for pair in pairs
            if pair["eligible_slot_count"] == count
            for m in pair["members"].values()
            if m["eligible"]
        ]
        keys = (
            ("soft_sum", lambda row: row["l2_minus_l0"]["soft_sum"]),
            ("hard_share", lambda row: row["l2_minus_l0"]["hard_share"]),
            (
                "hard_spatial_disagreement",
                lambda row: row["hard_top_aligned_transition"][
                    "all_top_epithelial_disagreement_share"
                ],
            ),
        )
        out[label] = {"members": len(rows)}
        for name, read in keys:
            values = [read(row) for row in rows]
            out[label][name] = {
                "mean_delta_or_disagreement": math.fsum(values) / len(values),
                "median_absolute_change": median(map(abs, values)),
                "range": [min(values), max(values)],
            }
    out["complete_pair_deltas"] = {}
    for name in ("soft_sum", "hard_share"):
        rows = [
            r["complete_pair_contrast"][name]
            for r in pairs
            if r["eligible_slot_count"] == 2
        ]
        changes = [r["l2_minus_l0_pair_difference"] for r in rows]
        out["complete_pair_deltas"][name] = {
            "pairs": len(rows),
            "median_absolute_change": median(map(abs, changes)),
            "mean_signed_change": math.fsum(changes) / len(changes),
            "direction_change_count": sum(r["direction_changed"] for r in rows),
            "direction_transition_counts": dict(
                sorted(
                    Counter(
                        f"{r['l0_direction']} -> {r['l2_direction']}" for r in rows
                    ).items()
                )
            ),
        }
    return out


def evaluate(args, scope, weights, pins, model_lock, route_sha):
    e435.owner(args.out.parent, directory=True)
    require(
        not args.out.exists() and not args.out.is_symlink(),
        "Use a fresh private E449 score run",
    )
    base = reference_receipts(args)
    original_result = e435.read(
        REPORT / "e441-project-beetle-footprints-result.json", BASE_RESULT_SHA
    )
    original_pairs = {r["pair_id"]: r for r in original_result["pairs"]}
    model, torch = e435.load_model(args, pins, model_lock)
    args.out.mkdir(mode=0o700)
    (args.out / "raw").mkdir(mode=0o700)
    run = {"out": args.out, "model": model, "torch": torch, "slots": {}}
    pairs = []
    for pair in scope["pairs"]:
        archived = pair["archived_l2_private"]
        history = None
        if pair["eligible_slot_count"]:
            source = e420.read_private(
                Path(archived["path"]), archived["sha256"], limit=15_000_000
            )
            history = e420.decode_png(source, archived["l2_shape_wh"])
        record = {
            k: pair[k]
            for k in ("pair_id", "anonymous_case", "field_role", "eligible_slot_count")
        }
        record["members"] = {}
        for role, member in pair["members"].items():
            slot = member["slot_id"]
            if not member["eligible"]:
                record["members"][role] = {
                    "eligible": False,
                    "reason": member["ineligibility_reason"],
                }
                continue
            stage_lower = tuple(map(Fraction, member["input_lower_xy_um_fraction"]))
            origin = tuple(archived["l2_global_bounds_xyxy"][:2])
            raw = e435.score(
                run,
                slot,
                history,
                L2_PITCH,
                stage_lower,
                origin,
                {
                    "source_l2_crop_sha256": archived["sha256"],
                    "same_frame_l0_reference_raw_sha256": member["baseline_raw_sha256"],
                    "archived_global_l2_outward_xyxy": member["outward_l2_xyxy"],
                },
            )
            require(
                raw is not None,
                "A frozen exact L2 input did not yield an authored score",
            )
            old = reference_raw(args, base["slots"][slot], slot)
            before, after = stats(old, weights), stats(raw, weights)
            original_stats = original_pairs[pair["pair_id"]]["members"][role]
            require(
                before["hard_exact_fraction"]
                == original_stats["raw_top_epithelial_share_exact_fraction"]
                and all(
                    math.isclose(
                        before["soft_channels"][name],
                        original_stats["area_weighted_mean_by_channel"][name],
                        rel_tol=0,
                        abs_tol=1e-14,
                    )
                    for name in e435.CHANNELS
                ),
                "Original E441 raw probabilities no longer reproduce its verified footprint scores",
            )
            record["members"][role] = {
                "eligible": True,
                "l0": before,
                "l2": after,
                "l2_minus_l0": delta(before, after),
                "hard_top_aligned_transition": hard_transition(old, raw, weights),
            }
        if pair["eligible_slot_count"] == 2:
            record["complete_pair_contrast"] = pair_change(record["members"])
        pairs.append(record)
    require(len(run["slots"]) == 18, "Fixed 18-member L2 replay incomplete")
    reduced = {
        "experiment": "E449",
        "L2_source_micrometers_per_px_exact": str(L2_PITCH),
        "eligible_members": 18,
        "complete_pairs": 7,
        "singleton_pairs": 4,
        "unavailable_pairs": 1,
        "holds_original_E441_area_and_frames": True,
        "pairs": pairs,
        "summary": summary(pairs),
        "threshold_or_assay_change": False,
    }
    reduced_sha = e435.write(args.out / "reduction.private.json", reduced)
    e435.write(
        args.out / "score-receipt.private.json",
        {
            "experiment": "E449",
            "lock_sha256": scope["public_lock_sha256"],
            "frozen_private_route_sha256": route_sha,
            "worker_sha256": e440.sha_file(__file__),
            "baseline_two_E441_receipts_sha256": BASE_RECEIPT_SHA,
            "strict_e432_tensor_digest_sha256": pins[
                "e432_strict_assigned_tensor_digest"
            ],
            "threads": [4, 1],
            "slots": run["slots"],
            "reduction_sha256": reduced_sha,
        },
    )


def parity(args, route, lock):
    expected = {
        m["slot_id"]
        for pair in route["pairs"]
        for m in pair["members"].values()
        if m["eligible"]
    }
    require(
        len(expected) == 18 and args.first.resolve() != args.repeat.resolve(),
        "Expected distinct E449 passes",
    )
    replays = []
    for path in (args.first, args.repeat):
        e435.owner(path, directory=True)
        e435.owner(path / "raw", directory=True)
        receipt_path = path / "score-receipt.private.json"
        e435.owner(receipt_path)
        receipt = receipt_path.read_bytes()
        doc = json.loads(receipt)
        require(
            doc["experiment"] == "E449"
            and doc["lock_sha256"] == lock
            and doc["frozen_private_route_sha256"] == args.route_sha256
            and doc["worker_sha256"] == e440.sha_file(__file__)
            and doc["baseline_two_E441_receipts_sha256"] == BASE_RECEIPT_SHA
            and set(doc["slots"]) == expected
            and {p.name for p in (path / "raw").iterdir()}
            == {f"{n}.npy" for n in expected},
            "A rerun differs in exact original scale, scope or raw array inventory",
        )
        result = e435.read(
            path / "reduction.private.json", doc["reduction_sha256"], private=True
        )
        for slot, row in doc["slots"].items():
            file = f"raw/{slot}.npy"
            require(
                row["state"] == "scored" and row["raw_file"] == file,
                "A frozen score was replaced",
            )
            raw = np.load(
                e435.exact(path / file, row["raw_file_sha256"], private=True),
                allow_pickle=False,
            )
            require(
                e435.valid_probability(raw)
                and row["raw_probability_sha256"] == e435.tensor_sha(raw),
                "Both reproducible passes must retain the exact raw probability values",
            )
        replays.append((receipt, result))
    require(
        replays[0] == replays[1],
        "Independent E449 raw outputs or matched reductions differ",
    )
    receipt, result = replays[0]
    e435.write(
        args.out,
        {
            **result,
            "two_exact_raw_and_reduced_replays": True,
            "identical_raw_receipts_sha256": hashlib.sha256(receipt).hexdigest(),
            "frozen_plan_sha256": args.route_sha256,
            "original_E441_two_verified_score_receipts_sha256": BASE_RECEIPT_SHA,
        },
    )


def fixture():
    # An odd native center on one axis avoids a coincident 4-pixel phase.
    lower = tuple((c * NATIVE_PITCH) - 224 for c in (2607, 3190))
    need = native_l2_bounds(lower)
    field = [need[0] - 5, need[1] - 9, need[2] + 3, need[3] + 7]
    dims = e440.image_shape(field)
    yy, xx = np.indices(dims, dtype=np.int32)
    rgb = np.stack(
        ((7 * xx + 13 * yy) % 251, (3 * xx + 5 * yy) % 233, (11 * xx + 17 * yy) % 253),
        axis=-1,
    ).astype(np.uint8)
    cropped, origin = e435.clip_source(rgb, L2_PITCH, lower, tuple(field[:2]))
    require(
        origin == tuple(need[:2]) and l2_geometry(lower, field) == (need, True),
        "Wrong source origin",
    )
    actual = e435.exact_rgb(cropped, L2_PITCH, lower, source_native_xy=origin)
    for x, y in ((0, 0), (0, 447), (447, 0), (447, 447), (153, 318)):
        left, top = lower[0] + x, lower[1] + y
        expected = [Fraction() for _ in range(3)]
        for py in range(math.floor(top / L2_PITCH), math.ceil((top + 1) / L2_PITCH)):
            for px in range(
                math.floor(left / L2_PITCH), math.ceil((left + 1) / L2_PITCH)
            ):
                h = min(top + 1, (py + 1) * L2_PITCH) - max(top, py * L2_PITCH)
                w = min(left + 1, (px + 1) * L2_PITCH) - max(left, px * L2_PITCH)
                for c, z in enumerate(rgb[py - field[1], px - field[0]]):
                    expected[c] += h * w * int(z)
        require(
            actual[y, x].tolist() == [math.floor(m + Fraction(1, 2)) for m in expected],
            "Wrong independent exact center, axes or RGB integration",
        )
    require(
        not l2_geometry(lower, [need[0] + 1, *need[1:]])[1],
        "Clipped old L2 support would have been accepted",
    )
    edge = Fraction(12081784386619, 15625000000000)
    weights = (
        [Fraction()] * 115 + [edge] + [Fraction(1)] * 216 + [edge] + [Fraction()] * 115
    )
    before = np.zeros((448, 448, 5), np.float32)
    before[..., 0] = 1
    after = before.copy()
    before[116, 116] = (0, 0, 1, 0, 0)
    after[115, 115] = (0, 0, 0, 1, 0)
    cross = hard_transition(before, after, weights)
    denom = (896 * NATIVE_PITCH) ** 2
    require(
        math.isclose(
            cross["l2_gains_epithelial_share"],
            float(edge**2 / denom),
            rel_tol=0,
            abs_tol=1e-15,
        )
        and math.isclose(
            cross["l2_loses_epithelial_share"],
            float(1 / denom),
            rel_tol=0,
            abs_tol=1e-15,
        ),
        "Exact paired hard-area transition did not reproduce",
    )
    return {
        "half_up_nominal_L2_to_1um_area_resampling_matches_independent_fractional_fixture": True,
        "nonzero_source_origin_axis_order_and_true_fractional_center_verified": True,
        "one_source_pixel_clipped_support_rejected": True,
        "synthetic_exact_common_footprint_hard_gain_and_loss_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    sub = parser.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("prepare")
    b = sub.add_parser("authorized-local")
    c = sub.add_parser("compare")
    for mode in (a, b):
        mode.add_argument("--e440-plan", type=Path, dest="plan", required=True)
        for k in (
            "e439-plan",
            "e420-handoff",
            "e420-request-plan",
            "e434-plan",
            "e430-pair-readout",
            "baseline-first",
            "baseline-repeat",
        ):
            mode.add_argument(f"--{k}", type=Path, required=True)
    for k in ("e432-stage", "e431-runtime"):
        b.add_argument(f"--{k}", type=Path, required=True)
    b.add_argument("--authorization", choices=[AUTH], required=True)
    c.add_argument("--first", type=Path, required=True)
    c.add_argument("--repeat", type=Path, required=True)
    for mode in (b, c):
        mode.add_argument("--route-sha256", required=True)
        mode.add_argument("--out", type=Path, required=True)
    for mode in (a, b, c):
        mode.add_argument("--route", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    rule = e435.read(args.lock, args.lock_sha256)
    require(
        rule["experiment"] == "E449"
        and rule["worker_sha256"] == e440.sha_file(__file__),
        "Frozen E449 worker or analysis plan changed",
    )
    if args.mode == "compare":
        route = private(args.route, args.route_sha256)
        parity(args, route, args.lock_sha256)
        return
    scope, weights, pins, model = check_geometry(args, args.lock_sha256)
    qa = fixture()
    if args.mode == "prepare":
        e435.owner(args.route.parent, directory=True)
        route_sha = e435.write(args.route, scope)
        print(
            json.dumps(
                {
                    "experiment": "E449",
                    "lock_sha256": args.lock_sha256,
                    "worker_sha256": e440.sha_file(__file__),
                    "owner_only_fixed_route_sha256": route_sha,
                    "eligible_members": 18,
                    "complete_pairs": 7,
                    "singleton_pairs": 4,
                    "unavailable_pairs": 1,
                    "fixed_actual_archive_origins_verified": True,
                    "synthetic_checks": qa,
                    "real_images_model_and_score_arrays_opened": False,
                },
                sort_keys=True,
                indent=2,
            )
        )
    else:
        require(
            scope == private(args.route, args.route_sha256),
            "Exact scanned frame and eligibility plan changed after freeze",
        )
        evaluate(args, scope, weights, pins, model, args.route_sha256)


if __name__ == "__main__":
    main()
