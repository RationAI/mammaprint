"""Join five sealed H&E observations to their exact whole-window index shifts."""

import argparse
import math
from pathlib import Path

from scripts.ml import audit_e331_negative_pair_mask_fields as fields


REPORT = Path(__file__).resolve().parents[2] / "outputs/mask-error-driven-loop-20261205"
PUBLIC = {
    "e334-e331-blind-he-join": "dd95f2484095c2a072ea60a7fcd5945102b573b78cda4ed14c5d5792e85d0f93",
    "e335-e331-frozen-field-replay": "3c6b0f7ade8b14a312b65dd462234bdd89644f76576456aff7e80f3e64a3354f",
    "e339-negative-pair-registered-blind-results": "91f000e4c810a3ca8b12451e4f6fa1dba64399c98c89ef10ed3fa8ec728520df",
    "e340-e337-fixed-field-replay": "73fe4df1921b7aac1aea0e0094a041ab1bd498d0f07659a2b47ec108279694c1",
    "e344-negative-reserve-blinded-results": "77a174a30e332f0ba53f798cc153599562414babd6731df83995d7f0e420f7cc",
    "e345-e344-fixed-field-replay": "057e73e004f174fef9625e3dd7dc137bf94c4fdf326446b67b4fbdff5efb1d34",
}
PRIVATE = {
    "e322": "6dc44906faecf771333f0b0d7f51b54dd8ac7865c21fc376e564ffe198436e44",
    "e331": "921c27ad480c6184737f4a7d1976ae46d626282fe116f7180988cd0d22bc4ea9",
    "e334": "f46e50905d3846cf1716e3137d1c030eca31f211d12421cd784a8338b8a200e0",
    "e337": "d8bb1fcc0abcd19205e34f48f40a7d97f59f7e5a0e604ab0d7f18f9646b101d5",
    "e344": "e4dd52427c3bdb957f8176ee2f47a94e150d1e9078dca92b8b2cd8d56da72485",
}
TARGET, COMPARATOR = "low_epithelial_target", "high_epithelial_comparator"
BINS = tuple(bin_.replace("-", "\u2013") for bin_ in ("0-10%", "10-30%", "30-60%", ">60%"))
check = fields.historic.check


def ordinal(target, comparator):
    t, _, tq = target.partition(",")
    c, _, cq = comparator.partition(",")
    check(t in BINS and c in BINS, "Unexpected blinded bin")
    if tq or cq:
        order = "unresolved_reader_qualifier"
    elif t == c:
        order = "unresolved_same_bin"
    else:
        order = "target_higher" if BINS.index(t) > BINS.index(c) else "target_lower"
    return {"target": target, "comparator": comparator, "order": order}


def row(key, role, morphology, numerical):
    t, c = (morphology[k] for k in (TARGET, COMPARATOR))
    a, b = (numerical["whole_exact_field_arms"][k] for k in (TARGET, COMPARATOR))
    n = a["removed_original_tiles"]
    check(
        t["evaluable"] is True
        and c["evaluable"] is True
        and n == b["removed_original_tiles"]
        and a["retained_original_tiles"] == b["retained_original_tiles"]
        and numerical["original_slide_rows"] == n + a["retained_original_tiles"],
        "Expected two evaluable fields with exact equal dose",
    )
    expected = f"unchanged_{'wrong' if role == 'miss' else 'correct'}"
    check(
        a.get("sign_transition_at_zero", expected) == expected
        and b.get("sign_transition_at_zero", expected) == expected
        and not a.get("direct_score_corrected_original_sign", False)
        and not b.get("direct_score_corrected_original_sign", False),
        "Original sign-status check failed",
    )
    x, y = (v["signed_shift_toward_recorded_negative"] for v in (a, b))
    diff = numerical["whole_field_signed_target_minus_comparator_deletion_shift"]
    check(
        math.isclose(x - y, diff, rel_tol=0, abs_tol=1e-14)
        and x == -a["raw_index_shift"]
        and y == -b["raw_index_shift"],
        "Signed contrasts did not reproduce",
    )
    return {
        "analysis": key,
        "role": role,
        "tiles_removed_per_field": n,
        "tiles_retained_per_field": a["retained_original_tiles"],
        "fibrous": ordinal(t["fibrous_matrix_bin"], c["fibrous_matrix_bin"]),
        "cohesive": ordinal(t["cohesive_group_bin"], c["cohesive_group_bin"]),
        "target_signed_shift": x,
        "comparator_signed_shift": y,
        "target_minus_comparator_signed_shift": diff,
        "original_call": expected,
    }


def run(args):
    b334, n335, b339, n340, b344, n345 = (
        fields.read(REPORT / f"{name}.json", sha) for name, sha in PUBLIC.items()
    )
    rows = [row("E334/E335", "miss", b334["joined_observations_by_mask_role"], n335)]
    for key, visual, effects in (("E339/E340", b339, n340), ("E344/E345", b344, n345)):
        rows.extend(
            row(
                key,
                role,
                visual["observations_joined_only_after_blinded_returns"][role],
                effects["slides"][role],
            )
            for role in ("miss", "control")
        )
    inputs = {k: fields.read(getattr(args, k), sha, True) for k, sha in PRIVATE.items()}
    check(
        inputs["e334"]["prior_geometry_request_sha256"] == PRIVATE["e331"],
        "E334 geometry changed",
    )
    for key, readout, tag in (
        ("e334", b334, "registered_pixel_receipt_sha256"),
        ("e339", b339, "pixel_receipt_sha256"),
        ("e344", b344, "pixel_receipt_sha256"),
    ):
        receipt = fields.read(getattr(args, f"{key}_receipt"), readout[tag], True)
        scope = PRIVATE["e337" if key == "e339" else key]
        n = 2 if key == "e334" else 4
        check(
            receipt["request_sha256"] == scope
            and receipt["registered_fields"] == receipt["registered_anchors"] == n
            and readout.get(
                "evaluable_fields", readout.get("complete_evaluable_fields")
            )
            == n,
            "Registration and blinded receipts do not bind the same fields",
        )
    requests = [
        *inputs["e331"]["matched_control_requests"],
        *(
            s["original_geometry"]
            for k in ("e337", "e344")
            for s in inputs[k]["slides"]
        ),
    ]
    nominations = inputs["e322"]["private_pairs"]["nominated"]
    locators, families, ordinals = set(), set(), []
    for result, geometry in zip(rows, requests, strict=True):
        path = Path(geometry["private_original_wsi_locator"])
        role = result["role"]
        check(geometry.get("panel_role", "miss") == role, "Requested role changed")
        (match,) = [p for p in nominations if p["rows"][role]["slide"] == path.stem]
        binding = match["rows"][role]
        check(
            path not in locators
            and binding["family"] not in families
            and binding["count"]
            == result["tiles_removed_per_field"] + result["tiles_retained_per_field"],
            "Distinct original nomination or original bag count changed",
        )
        locators.add(path)
        families.add(binding["family"])
        ordinals.append(nominations.index(match) + 1)
    check(ordinals == [1, 2, 2, 4, 4], "E322 declared pair linkage changed")
    c1, c2 = rows[2], rows[4]
    check(
        all(
            r["tiles_removed_per_field"] == 287 and r["fibrous"]["target"] == ">60%"
            for r in (c1, c2)
        )
        and c1["target_signed_shift"] < 0 < c2["target_signed_shift"]
        and c1["target_minus_comparator_signed_shift"]
        < 0
        < c2["target_minus_comparator_signed_shift"],
        "Expected exact same-dose discordance",
    )
    fields.write(
        args.output,
        {
            "experiment": "E349",
            "rows": rows,
            "verified_distinct_original_slides": len(locators),
            "verified_distinct_original_families": len(families),
            "target_removal_toward_count": sum(
                r["target_signed_shift"] > 0 for r in rows
            ),
            "target_minus_comparator_toward_count": sum(
                r["target_minus_comparator_signed_shift"] > 0 for r in rows
            ),
            "changed_calls": 0,
            "public_receipts_sha256": PUBLIC,
            "scope": "Selected descriptive fixed-head cases only",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*PRIVATE, "e334-receipt", "e339-receipt", "e344-receipt", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
